import copy
import math
import torch
from einops import rearrange, repeat
from torch import nn, einsum
from local_attention.rotary import SinusoidalEmbeddings, apply_rotary_pos_emb
import torch.nn.functional as F


def gelu(x): # gelu激活函数
    return (
            0.5
            * x
            * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))
    )


class PathLSTM(nn.Module):
    def __init__(self, vocab_size, n_embd):
        super(PathLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, n_embd)
        self.LSTM = nn.LSTM(n_embd, n_embd, batch_first=True)

    def forward(self, paths):
        embed = self.embedding(paths)  # bs, max_len, max_path_len, n_embd
        batch_size, bag_size, path_len, n_embd = embed.shape
        _, (h_n, _) = self.LSTM(embed.view(batch_size * bag_size, path_len, n_embd))
        return h_n.permute((1, 0, 2)).view((batch_size, bag_size, -1))


class Path2LSTM(nn.Module):#使用注意力机制对路径进行加权表示
    def __init__(self, vocab_size, n_embd):
        super(Path2LSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, n_embd)
        self.LSTM = nn.LSTM(n_embd, n_embd, batch_first=True)

    def forward(self, paths):
        embed = self.embedding(paths)  # bs, max_len, max_path_len, n_embd
        batch_size, bag_size, path_len, n_embd = embed.shape
        out, (h_n, _) = self.LSTM(embed.view(batch_size * bag_size, path_len, n_embd))
        h_n = h_n.permute((1, 0, 2))
        attn = einsum('b i d, b j d -> b i j', out, h_n)
        res = einsum('b i j, b i d -> b i d', attn, out)
        return torch.sum(res, dim=1).view((batch_size, bag_size, -1))


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, std_eps=1e-6):
        """Construct a layernorm module in the TF style."""
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.std_eps = std_eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).std(-1, keepdim=True)
        x = (x - u) / (s + self.std_eps)
        return self.weight * x + self.bias

class CausalConv1d(nn.Conv1d):
    """一维因果卷积，确保无法看到未来信息"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, relu=True, bn=True,
                 bias=False):
        padding = (kernel_size - 1) * dilation  # 只填充左侧，确保因果性
        super(CausalConv1d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                                           bias)

    def forward(self, x):
        x = super().forward(x)
        return x[:, :, :-self.padding[0]]  # 移除未来的信息

class ZPool1d(nn.Module):
    def forward(self, x):
        # x: (B, L, E)
        a = torch.max(x, 2, keepdim=True)[0]  # 最大池化: (B, L, 1)
        b = torch.mean(x, 2, keepdim=True)   # 平均池化: (B, L, 1)
        c = torch.cat((a, b), dim=2)         # 拼接: (B, L, 2)
        return c

class AttentionGate1d(nn.Module):
    def __init__(self):
        super(AttentionGate1d, self).__init__()
        kernel_size = 7
        self.compress = ZPool1d()
        self.conv = CausalConv1d(2, 1, kernel_size, stride=1, relu=False)
    def forward(self, x):
        # x: (B, L, E)
        x_compress = self.compress(x)       # (B, L, 2)
        x_compress = x_compress.permute(0, 2, 1)  # 转换为 (B, 2, L) 以适应 Conv1d
        x_out = self.conv(x_compress)       # (B, 1, L)
        scale = torch.sigmoid(x_out).permute(0, 2, 1)  # (B, L, 1)
        return x * scale                      # 广播乘法: (B, L, E) * (B, L, 1) = (B, L, E)

class TripletAttention1d(nn.Module):
    def __init__(self, no_spatial=False):
        super(TripletAttention1d, self).__init__()
        self.l_e = AttentionGate1d()  # 针对序列长度和嵌入维度的交互
        self.e_l = AttentionGate1d() # 针对嵌入维度和序列长度的交互
        self.no_spatial = no_spatial
        # 对于三维输入，不需要第三个注意力门

    def forward(self, x):
        # x: (B, L, E)
        # 交互序列长度和嵌入维度
        x_out1 = self.l_e(x)  # (B, L, E)
        #x_out2 = self.e_l(x.transpose(1,2))  # (B, E, L)
        x_out2 = self.e_l(x.transpose(1, 2)).transpose(1, 2)# (B, L, E)
        #x_out2 = self.e_l(x)  # (B, L, E)

        if not self.no_spatial:
           x_out = (x_out1 + x_out2) / 2
        else:
            x_out = (x_out1 + x_out2) / 2


        return x_out     # (B, L, E)

class Multihead_Attention(nn.Module):
    def __init__(self, nx, n_ctx, n_head, scale=False):#nx:输入维度，n_ctx:上下文长度，n_head:头数
        super(Multihead_Attention, self).__init__()
        self.n_head = n_head
        self.d = nx // n_head  # 每个头的维度
        self.scale = scale

        # 用于计算 Q、K、V 的线性层
        self.q_linear = nn.Linear(nx, nx)
        self.k_linear = nn.Linear(nx, nx)
        self.v_linear = nn.Linear(nx, nx)

        self.FC = nn.Linear(nx, nx)  # 输出层

        # 创建因果掩码
        self.register_buffer("causal_mask", torch.tril(torch.ones(n_ctx, n_ctx)))

    def forward(self, x):
        batch_size, seq_length, nx = x.shape  # x: (B, L, nx)

        # 计算 Q、K、V
        q = self.q_linear(x)  # (B, L, nx)
        k = self.k_linear(x)
        v = self.v_linear(x)

        # 将 Q、K、V 分成多个头，并调整形状
        q = q.view(batch_size, seq_length, self.n_head, self.d).transpose(1, 2)  # (B, n_head, L, d)
        k = k.view(batch_size, seq_length, self.n_head, self.d).transpose(1, 2)  # (B, n_head, L, d)
        v = v.view(batch_size, seq_length, self.n_head, self.d).transpose(1, 2)  # (B, n_head, L, d)

        # 计算注意力分数
        # 转置 k 的最后两个维度以便于矩阵乘法
        k = k.transpose(-2, -1)  # (B, n_head, d, L)
        scores = torch.matmul(q, k)  # (B, n_head, L, L)

        # 可选缩放
        if self.scale:
            scores = scores / math.sqrt(self.d)

        # 应用因果掩码
        causal_mask = self.causal_mask[:seq_length, :seq_length].to(x.device)  # (L, L)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))

        # 计算注意力权重
        attn_weights = torch.softmax(scores, dim=-1)  # (B, n_head, L, L)

        # 计算注意力输出
        attn_output = torch.matmul(attn_weights, v)  # (B, n_head, L, d)

        # 将多头的输出拼接
        attn_output = attn_output.transpose(1, 2).contiguous()  # (B, L, n_head, d)
        attn_output = attn_output.view(batch_size, seq_length, nx)  # (B, L, nx)

        # 通过输出层
        output = self.FC(attn_output)  # (B, L, nx)

        return output

class Attention(nn.Module):
    def __init__(self, nx, n_ctx, n_head, scale=False, no_spatial=False):
        super(Attention, self).__init__()
        self.triplet_attention = TripletAttention1d(no_spatial=no_spatial)
        self.multihead_attention = Multihead_Attention(nx, n_ctx, n_head, scale)

    def forward(self, x):
        x = self.triplet_attention(x)  # (B, L, E)
        x = self.multihead_attention(x)  # (B, L, nx)
        return x

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class SpatialGatingUnit(nn.Module):
    def __init__(self, dim, len_sen):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.proj = nn.Conv1d(len_sen, len_sen, 1)

        nn.init.zeros_(self.proj.weight)
        nn.init.ones_(self.proj.bias)

    def forward(self, x):
        res, gate = torch.chunk(x, 2, -1)  # bs, n, d_ff
        # Norm
        gate = self.ln(gate)  # bs, n, d_ff
        # Spatial Projection
        gate = self.proj(gate)  # bs, n, d_ff

        return res * gate


class MLP(nn.Module):
    def __init__(self, n_state, n_embd):
        super(MLP, self).__init__()
        self.c_fc = nn.Linear(n_embd, n_state)
        self.c_proj = nn.Linear(n_state, n_embd)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        h = self.act(self.c_fc(x))
        h = self.dropout(h)
        h2 = self.c_proj(h)
        h2 = self.dropout(h2)
        return h2


class Block(nn.Module):
    def __init__(
            self,
            n_ctx,
            n_head,
            n_embd,
            layer_norm_epsilon,
            scale=False,
    ):
        super(Block, self).__init__()
        self.ln_1 = nn.LayerNorm(n_embd, eps=layer_norm_epsilon)
        self.attn = Attention(
            n_embd, n_ctx, n_head, scale
        )
        self.ln_2 = nn.LayerNorm(n_embd, eps=layer_norm_epsilon)
        self.mlp = MLP(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        a = self.attn(self.ln_1(x))
        x = x + self.dropout(a)
        m = self.mlp(self.ln_2(x))
        x = x + self.dropout(m)
        return x


class GPT2Model(nn.Module):
    def __init__(
            self,
            vocab_size,
            n_layer,
            n_embd,
            n_ctx,
            n_head,
            layer_norm_epsilon,
            root_paths,
    ):
        super(GPT2Model, self).__init__()
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.n_vocab = vocab_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.drop = nn.Dropout(p=0.1)

        if root_paths:
            self.path_lstm = PathLSTM(vocab_size, n_embd)
        block = Block(
            n_ctx,
            n_head,
            n_embd,
            layer_norm_epsilon,
            scale=True,
        )
        self.h = nn.ModuleList([copy.deepcopy(block) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, eps=layer_norm_epsilon)

    def forward(self, input_ids, paths=None):
        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_ids.size(-1))
        inputs_embeds = self.wte(input_ids)
        inputs_embeds = self.drop(inputs_embeds)

        if paths is not None:
            path_embeds = self.path_lstm(paths)
        else:
            path_embeds = torch.zeros_like(inputs_embeds)
        hidden_states = inputs_embeds + path_embeds

        for block in self.h:
            hidden_states = block(hidden_states)
        hidden_states = self.ln_f(hidden_states)
        output_shape = input_shape + (hidden_states.size(-1),)
        return hidden_states.view(*output_shape)



class GPT2LMHead(nn.Module):
    def __init__(self, model_embeddings_weights, n_embd):
        super(GPT2LMHead, self).__init__()
        self.n_embd = n_embd
        self.set_embeddings_weights(model_embeddings_weights)#权重共享，解码器的权重与嵌入层权重共享

    def set_embeddings_weights(self, model_embeddings_weights):
        embed_shape = model_embeddings_weights.shape
        self.decoder = nn.Linear(embed_shape[1], embed_shape[0], bias=False)
        self.decoder.weight = model_embeddings_weights  # Tied weights

    def forward(self, hidden_state):
        lm_logits = self.decoder(hidden_state)
        return lm_logits


class TransformerModel(nn.Module):
    def __init__(
            self,
            config
    ):
        super(TransformerModel, self).__init__()
        self.transformer = GPT2Model(
            config.common.num_tokens,
            config.model.transform.n_layer,
            config.model.transform.n_embd,
            config.model.transform.n_ctx,
            config.model.transform.n_head,
            config.model.transform.layer_norm_epsilon,
            config.model.transform.root_paths,
        )
        self.lm_head = GPT2LMHead(self.transformer.wte.weight, config.model.transform.n_embd)
        self.loss_fn = torch.nn.CrossEntropyLoss()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
            self, x, y, ext=None, paths=None, return_loss=False
    ):
        hidden_states = self.transformer(x, paths)
        y_pred = self.lm_head(hidden_states)  # (bs, n_ctx, num_tokens)
        if not return_loss:
            return y_pred

        # ext contains a list of idx of where to take the loss from
        # we linearize it first
        ids = []#将ext中的索引转换为线性索引
        max_len = y.size(-1)
        for i, ext_i in enumerate(ext):
            ids += [i * max_len + j for j in range(ext_i, max_len)]
        loss = self.loss_fn(y_pred.view(-1, y_pred.size(-1))[ids], y.view(-1)[ids])
        return loss


# Base RNN model
class LSTMModel(torch.nn.Module):
    def __init__(self, vocab_size, n_embd, loss_fn, n_ctx):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, n_embd)
        self.lstm = nn.LSTM(n_embd, n_embd, num_layers=1, dropout=0.5, batch_first=True)
        self.decoder = nn.Linear(n_embd, vocab_size)

        self.loss_fn = loss_fn
        self.half_ctx = int(n_ctx / 2)

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
            self, x, y, ext=None, paths=None
    ):
        embed = self.embedding(x)  # bs, max_len, n_embd
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(embed)  # bs, max_len, n_embd
        y_pred = self.decoder(lstm_out)  # bs, max_len, vocab_size

        # ext contains a list of idx of where to take the loss from
        # we linearize it first
        ids = []
        max_len = y.size(-1)
        for i, ext_i in enumerate(ext):
            ids += [i * max_len + j for j in range(ext_i, max_len)]
        loss = self.loss_fn(y_pred.view(-1, y_pred.size(-1))[ids], y.view(-1)[ids])
        return y_pred, loss