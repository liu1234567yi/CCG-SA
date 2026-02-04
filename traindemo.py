import argparse
import torch
import torch.nn as nn
import yaml
from train import train
import os
from utils import DotDict, creat_model_data
def main(config):
    torch.manual_seed(config.common.seed)  
    torch.cuda.manual_seed(config.common.seed)
    model, vocab, dataset = creat_model_data(config)
    # device_ids = [0,1]
    # device = torch.device('cuda:{}'.format(device_ids[0]))
    # model=Rotary_Self(config)
    # model = model.to(device)
    # model = nn.DataParallel(model, device_ids=device_ids, output_device=device)
    print(model)
    train(model, vocab, dataset, metrics_fp=config.train.save.metrics, lr=config.common.lr,
          run_dir=config.train.save.model, batch_size=config.common.batch_size,max_epochs=config.common.max_epochs,
          device=config.common.device, ids_str=config.data.ids_str,log_dir=config.train.save.log_dir,train_metrics_fp=config.train.save.train_metrics,num_tokens=config.common.num_tokens)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Training model.')
    parser.add_argument('--config', default='config.yml',
                        help='path to config file')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        config = DotDict(yaml.safe_load(f))
    main(config)
