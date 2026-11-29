"""以相同组级真值评估任一种网络：旋转IoU、召回率、误报和像素尺寸误差。"""
import argparse
import json
from core.annotations import read_json, write_json
from core.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='prepare.py生成的test.json或val.json')
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', default='metrics.json')
    parser.add_argument('--score', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5)
    args = parser.parse_args()
    manifest, exported = read_json(args.data), read_json(args.predictions)
    if exported['labels'] != manifest['labels']:
        parser.error('预测与数据的类别顺序不一致')
    floor = exported['settings']['score_threshold']
    if args.score < floor:
        parser.error(f'评估阈值不能低于已导出的候选阈值 {floor}')
    result = evaluate(manifest['groups'], exported['groups'], args.score, args.iou)
    result['prediction_export_floor'] = floor
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_class'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
