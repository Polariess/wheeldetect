"""选择 single/fusion/patent 训练，其他设置读取 configs/对应模型.json。"""
import argparse
from pathlib import Path
from core.annotations import read_json
from core.engine import train
from models import MODEL_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_NAMES, required=True)
    parser.add_argument('--data', default='data', help='prepare.py生成的目录')
    parser.add_argument('--output', help='默认runs/模型名')
    parser.add_argument('--config', help='默认configs/模型名.json')
    parser.add_argument('--device', default='auto', help='auto、cpu或cuda')
    parser.add_argument('--resume', help='last.pt路径，用于断点续训')
    args = parser.parse_args()
    config_path = Path(args.config) if args.config else Path(__file__).parent/'configs'/f'{args.model}.json'
    config = read_json(config_path)
    if config['model']['architecture'] != args.model:
        parser.error('配置中的architecture与--model不一致')
    data = Path(args.data)
    train(config, read_json(data/'train.json'), read_json(data/'val.json'),
          args.output or f'runs/{args.model}', args.device, args.resume)


if __name__ == '__main__':
    main()
