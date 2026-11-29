"""读取checkpoint自动选择网络，输出每组缺陷在原图坐标中的旋转框。"""
import argparse
from core import LABELS
from core.annotations import read_json, write_json
from core.geometry import corners
from core.inference import load_model, discover_images, predict_manifest, render_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', help='prepare.py生成的test.json或val.json')
    source.add_argument('--images', help='仅BMP的轮毂文件夹或其父目录，无需标注')
    parser.add_argument('--output', default='predictions.json')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--score', type=float, help='导出最低置信度，默认读取训练配置')
    parser.add_argument('--visualize', help='可选：绘制预测框并保存到此目录')
    args = parser.parse_args()
    model, checkpoint = load_model(args.checkpoint, args.device)
    manifest = read_json(args.data) if args.data else discover_images(args.images)
    config = checkpoint['config']
    settings = dict(config['inference'], **{k: config['tiling'][k] for k in ('tile_size', 'overlap')})
    if args.score is not None:
        settings['score_threshold'] = args.score
    if not 0 <= settings['score_threshold'] <= 1:
        parser.error('score须在[0,1]内')
    predictions, timing = predict_manifest(model, manifest, settings, progress=True)
    for rows in predictions.values():
        for prediction in rows:
            prediction['label_name'] = LABELS[prediction['label']]
            prediction['bbox'] = dict(zip(('center_x', 'center_y', 'width', 'height', 'angle'), prediction['box']))
            prediction['polygon'] = corners(prediction['box'])
    result = {'architecture': model.architecture, 'labels': LABELS, 'settings': settings,
              'coordinate_system': {'unit': 'px', 'origin': 'top-left', 'angle_direction': 'clockwise',
                                    'angle_unit': 'degrees', 'angle_range': '[-90,90)', 'width_ge_height': True},
              'capture_complete': True, 'groups': predictions, 'timing': timing}
    write_json(args.output, result)
    if args.visualize:
        render_predictions(manifest, predictions, args.visualize, settings.get('operating_threshold', .25))
    print(f'预测已保存到 {args.output}')


if __name__ == '__main__':
    main()
