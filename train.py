#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import time
from functools import partial
from typing import Set

import torch

from torch import nn

from TopK_MRR import TopK_MRR
from AveLoss import AveLoss
from EpochTime import EpochTime

torch.manual_seed(0)
logging.getLogger().setLevel(logging.INFO)


def prepare_data(batch, device):  # 准备数据，将数据转移到设备上
    x = batch["input_seq"].to(device)
    y = batch["target_seq"].to(device)
    ext = batch["extended"]
    rel = batch["rel_mask"].to(device) if "rel_mask" in batch else None  # 如果batch中有rel_mask，则将rel_mask转移到device上
    child = batch["child_mask"].to(device) if "child_mask" in batch else None
    paths = batch["root_paths"].to(device) if "root_paths" in batch else None

    return x, y, ext, rel, child, paths


def build_dataloader(dataset, batch_size, collate_fn, train_split=0.90):  # 分为训练集和验证集
    train_len = int(train_split * len(dataset))  # 90% of the dataset is used for training
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, lengths=([train_len, len(dataset) - train_len])
    )
    logging.info("Batch size: {}".format(batch_size))
    logging.info(
        "Train / val split ({}%): {} / {}".format(
            100 * train_split, len(train_dataset), len(val_dataset)
        )
    )
    train_dataloader = torch.utils.data.DataLoader(  # 训练集的dataloader
        train_dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,  # 使用多少个子进程来加载数据
        shuffle=True,
        drop_last=True,  # 如果数据集大小不能被batch_size整除，那么最后剩下的数据将被丢弃
        pin_memory=False,  # 如果为True，数据加载器将在返回之前将张量复制到CUDA中的固定内存中
    )
    logging.info("len(train_dataloader) = {}".format(len(train_dataloader)))
    val_dataloader = torch.utils.data.DataLoader(  # 验证集的dataloader
        val_dataset,
        batch_size=int(batch_size / 4),  # 指定每个批次的样本数量
        collate_fn=collate_fn,
        num_workers=0,
        shuffle=True,
        drop_last=True,
        pin_memory=False,
    )
    logging.info("len(val_dataloader) = {}".format(len(val_dataloader)))
    return train_dataloader, val_dataloader


def build_test_dataloader(test_dataset, batch_size, collate_fn):
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,
        shuffle=False,
        drop_last=True,
        pin_memory=True,
    )
    logging.info("len(test_dataloader) = {}".format(len(test_dataloader)))
    return test_dataloader


def build_metrics(unk_idx_set: Set[int], pad_idx, ids_str, device,
                  num_tokens):  # ids_str = ["attr_ids", "leaf_ids"] + ["all"]
    from ignite.metrics import Loss, TopKCategoricalAccuracy  # TopKCategoricalAccuracy：计算topk准确率

    def strip(out, id_str="all"):  # 提取出某个id的预测值和真实值
        if id_str != "all":
            ids = out[id_str]  # 提取出id_str对应的id列表
            y_pred = out["y_pred"][ids]  # 提取出与标识符信息相对应的预测值（y_pred）
            y = out["y"][ids]  # 提取出与标识符信息相对应的真实值（y）

        # if id_str != "all":
        #     ids = out[id_str]
        #     # print(ids)
        #     for i, id in enumerate(ids):
        #         if (id >= out["y_pred"].size()[0]):
        #             ids = ids[:i]
        #             break
        #     y_pred = torch.zeros([len(ids), num_tokens], dtype=torch.float32).to(device)
        #     y = torch.zeros([len(ids)], dtype=torch.int64).to(device)
        #     for i, item in enumerate(ids):
        #         y_pred[i] = out["y_pred"][item]
        #         y[i] = out["y"][item]

        else:
            y_pred = out["y_pred"]  # 预测值
            y = out["y"]
        idx = y != pad_idx  # 返回不等于pad_idx的索引
        return y_pred[idx], y[idx]  # 返回某个id的预测值和真实值

    def topk_trans(id_str):  # topk for attr and leaf
        def wrapped(out):
            y_pred, y = strip(out, id_str)
            # softmax_func = nn.Softmax(dim=1)
            # y_pred = softmax_func(y_pred)
            for idx in unk_idx_set:  # non-existing tokens
                y[y == idx] = -2  #
            return y_pred, y

        return wrapped

    metrics = {}
    # for id_str in ["attr_ids", "leaf_ids"] + ["all"]:
    for id_str in ids_str:
        # reporting metrics for attr and leaf only
        metrics["{}_acc".format(id_str)] = TopKCategoricalAccuracy(
            1, topk_trans(id_str))  # 计算精确度
        metrics["{}_top1".format(id_str)] = TopKCategoricalAccuracy(1, topk_trans(id_str))
        metrics["{}_top3".format(id_str)] = TopKCategoricalAccuracy(3, topk_trans(id_str))
        metrics["{}_top5".format(id_str)] = TopKCategoricalAccuracy(5, topk_trans(id_str))
        metrics["{}_top10".format(id_str)] = TopKCategoricalAccuracy(10, topk_trans(id_str))
        metrics["{}_MRR".format(id_str)] = TopK_MRR(
            10, topk_trans(id_str))
    return metrics


def build_evaluator(model, metrics, metrics_fp, device, pad_idx):  # 构建评估器
    from ignite.contrib.handlers import ProgressBar
    from ignite.engine import Engine, Events

    @Engine  # 引擎，用于评估模型
    @torch.no_grad()  # 装饰器，表示该函数不会进行梯度计算
    def evaluator(engine, batch):  # 评估器
        model.eval()
        model.to(device)
        x, y, ext, rel, child, paths = prepare_data(batch, device)
        # x是输入序列，y是输出序列，ext是输入序列的长度，rel是关系，child是子节点，paths是路径
        y_pred = model(x, y, ext, paths)
        for i, ext_i in enumerate(ext):
            y[i][:ext_i] = pad_idx  # 将y中小于ext_i的部分(即重复部分)置为pad_idx
        res = {"y_pred": y_pred.view(-1, y_pred.size(-1)), "y": y.view(-1)}  # 将y_pred和y展平
        res.update(batch["ids"])  # 将batch["ids"]中的内容添加到res中
        torch.cuda.empty_cache()  # 在每次验证批次后释放显存
        return res

    for name, metric in metrics.items():
        metric.attach(evaluator, name)  # 将metric添加到evaluator中
    ProgressBar(bar_format="").attach(evaluator, metric_names=[])  # 进度条

    @evaluator.on(Events.COMPLETED)  # 评估器完成后
    def log_val_metrics(engine):
        metrics = engine.state.metrics  # 获取评估器的metrics
        metrics = {name: "{:.4f}".format(num) for name, num in metrics.items()}  # 将metrics中的数值保留四位小数
        # mrr
        metrics_str = json.dumps(metrics, indent=2, sort_keys=True)  # 将metrics转换为json格式
        logging.info("val metrics: {}".format(metrics_str))
        with open(metrics_fp, "a") as fout:  # 将metrics写入文件
            fout.write(metrics_str)
            fout.write("\n")
        torch.cuda.empty_cache()  # 清理未使用的显存

    return evaluator


def build_trainer(
        model,
        optimizer,
        val_dataloader,
        run_dir,
        validator,
        device,
        log_dir,
        train_metrics_fp,
        score_fn=lambda engine: engine.state.metrics["api_ids_MRR"],
):
    from ignite.contrib.handlers import ProgressBar
    from ignite.engine import Engine, Events
    from ignite.handlers import EarlyStopping, ModelCheckpoint, TerminateOnNan
    from ignite.metrics import RunningAverage
    # 可视化
    from tensorboardX import SummaryWriter
    writer = SummaryWriter(log_dir=log_dir)

    @Engine  # 引擎，用于训练模型，继承自ignite.engine.Engine
    def trainer(engine, batch):
        start_time = time.time()
        model.train()
        model.to(device)
        x, y, ext, rel, child, paths = prepare_data(batch, device)
        loss = model(x, y, ext, paths, return_loss=True)
        loss = loss.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        end_time = time.time()  # 记录时间
        return {"batchloss": loss.item(), "time": end_time - start_time}
        # 可视化，loss.item()是将loss转换为标量

    @trainer.on(Events.ITERATION_COMPLETED)  # 每次迭代完成后
    def log_tensorboard(engine):  # 记录tensorboard
        writer.add_scalar('loss', engine.state.output["batchloss"], engine.state.iteration)

    RunningAverage(output_transform=lambda out: out["batchloss"]).attach(
        trainer, "batchloss"  # 计算平均损失
    )
    ProgressBar(bar_format="").attach(trainer, metric_names=["batchloss"])
    EpochTime(output_transform=lambda out: out["time"]).attach(
        trainer, "time"
    )
    AveLoss(output_transform=lambda out: out["batchloss"]).attach(
        trainer, "aveloss"
    )

    # metrics = {"time": EpochTime(), "loss": AveLoss()}

    @trainer.on(Events.EPOCH_COMPLETED)  # 每次epoch完成后
    def log_val_metrics(engine):  #
        metrics = engine.state.metrics
        metrics = {name: "{:.4f}".format(num) for name, num in metrics.items()}
        metrics["epoch"] = engine.state.epoch
        # mrr
        metrics_str = json.dumps(metrics, indent=2, sort_keys=True)  #
        logging.info("train metrics: {}".format(metrics_str))
        with open(train_metrics_fp, "a") as fout:  #
            fout.write(metrics_str)
            fout.write("\n")

    # store the model before validation
    # pre_model_handler = ModelCheckpoint(
    #    dirname=run_dir,#dirname：表示保存模型参数的目录路径。
    #    filename_prefix="pre",#filename_prefix：表示保存模型参数时文件名的前缀。
    #    n_saved=100,  # save all bests  n_saved：表示保留最近的多少个模型参数文件。
    #    save_interval=None,#save_interval：表示保存模型参数的间隔周期。可以使用 (n, 'iteration') 或 (n, 'epoch') 的形式来指定间隔周期
    #    require_empty=False,
    # )
    # trainer.add_event_handler(
    #    Events.EPOCH_COMPLETED, pre_model_handler, {"model": model}
    # )

    # validation
    @trainer.on(Events.EPOCH_COMPLETED)  # 每次epoch完成后
    def validate(engine):
        validator.run(val_dataloader)  # 运行验证器

    # terminate on NaN
    trainer.add_event_handler(Events.ITERATION_COMPLETED, TerminateOnNan())  # 如果出现Nan，停止训练

    # store the best model
    best_model_handler = ModelCheckpoint(  # 保存最好的模型
        dirname=run_dir,
        filename_prefix="best",
        n_saved=100,  # save all bests
        score_name="api_ids_MRR",
        score_function=score_fn,
        require_empty=False,  # 是否要求目录为空
    )
    validator.add_event_handler(Events.COMPLETED, best_model_handler, {"model": model})  # 验证器完成后，保存最好的模型
    # 实现早期停止的功能。在Ignite中，EarlyStopping回调函数是一个用于监控训练过程中某个指标的值，并在该指标停止改善一定次数之后停止训练的回调函数。
    # Early stopping
    es_handler = EarlyStopping(patience=5, score_function=score_fn, trainer=trainer)  # 早期停止
    validator.add_event_handler(Events.COMPLETED, es_handler)  # 验证器完成后，早期停止

    return trainer


def train(
        model,  # 模型
        vocab,
        dataset,
        metrics_fp,  # 保存训练过程中的指标
        lr,  # 学习率
        run_dir,  # 保存模型参数的目录路径
        batch_size,
        max_epochs,
        device,
        ids_str,  # 词典，用于将id转换为字符串
        log_dir,  # 可视化
        train_metrics_fp,  # 保存模型ModelCheckpoint参数的目录路径
        num_tokens  # 词典大小
):
    # collate_fn：用于将多个样本拼接成一个batch，这里使用了dataset.collate函数。
    collate_fn = partial(dataset.collate, pad_idx=vocab.pad_idx)  # collate_fu=collate(seqs),返回模型的输入、目标序列、扩展序列和各种类型的编号
    """collate_fn返回"input_seq"分解后的AST的前n-1个: torch.tensor(input_seqs),"target_seq"分解后的AST的后n-1个: torch.tensor(target_seqs),
    "extended"每棵AST的起始位置: torch.tensor(extended)和"ids"各种类型节点的全局编号列表: ids,
    """
    train_dataloader, val_dataloader = build_dataloader(
        dataset, batch_size=batch_size, collate_fn=collate_fn
    )
    metrics = build_metrics({vocab.unk_idx}, vocab.pad_idx, ids_str, device,
                            num_tokens)  # 创建评估指标，ids_str是词典，用于将id转换为字符串
    # 返回字典metrics，包含topK精度和MRR两个键
    # run the trainer and validator
    validator = build_evaluator(  # 创建验证器
        model=model,
        metrics=metrics,  # 评估指标
        metrics_fp=metrics_fp,  # 保存模型参数的目录路径
        device=device,
        pad_idx=vocab.pad_idx,
    )
    #
    trainer = build_trainer(  # 创建训练器
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=lr),
        val_dataloader=val_dataloader,
        run_dir=run_dir,  # 保存模型参数的目录路径
        validator=validator,
        device=device,
        log_dir=log_dir,  # 可视化
        train_metrics_fp=train_metrics_fp  # 保存模型记录训练过程中的性能指标
    )
    trainer.run(train_dataloader, max_epochs=max_epochs)  # 训练模型
    # run()：这是 ignite.engine.Engine 类的一个方法，启动训练过程


def eval_model(
        model, vocab, test_dataset, metrics_fp, batch_size, device, ids_str, num_tokens
):
    collate_fn = partial(test_dataset.collate, pad_idx=vocab.pad_idx)
    test_dataloader = build_test_dataloader(
        test_dataset, batch_size=batch_size, collate_fn=collate_fn
    )
    metrics = build_metrics({vocab.unk_idx}, vocab.pad_idx, ids_str, device, num_tokens)  #

    # run the evaluator
    evaluator = build_evaluator(
        model=model,
        metrics=metrics,
        metrics_fp=metrics_fp,
        device=device,
        pad_idx=vocab.pad_idx,
    )
    evaluator.run(test_dataloader)