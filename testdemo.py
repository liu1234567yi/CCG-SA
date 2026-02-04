import argparse
import torch
import yaml
from train import eval_model

from utils import creat_model_data, DotDict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Training model.')
    parser.add_argument('--config', default='config.yml',
                        help='path to config file')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        config = DotDict(yaml.safe_load(f))
    model, vocab, dataset = creat_model_data(config)
    model.load_state_dict(torch.load(config.test.model_fp,map_location=torch.device(config.common.device)))#加载模型
    print(model)
    eval_model(model=model, vocab=vocab, test_dataset=dataset, metrics_fp=config.test.save.metrics_fp,
                batch_size=config.common.batch_size, device=config.common.device, ids_str=config.data.ids_str,num_tokens=config.common.num_tokens)
