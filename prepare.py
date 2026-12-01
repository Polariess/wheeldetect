"""读取gray8处理数据、合并四光源标签，按实物轮毂划分 train/val/test。"""
import argparse
from pathlib import Path
from core.annotations import build_manifest, split_manifest, write_json


def draw_preview(manifest, output, count):
    from PIL import Image, ImageDraw
    from core.geometry import corners
    for group in manifest['groups'][:count]:
        for image in group['images']:
            with Image.open(Path(manifest['data_root'])/image['path']) as source:
                canvas = source.convert('RGB')
            draw = ImageDraw.Draw(canvas)
            for original in group['per_light'][str(image['light'])]:
                points = corners(original['box'])
                draw.line(points+[points[0]], fill='cyan', width=2)
            for index, target in enumerate(group['targets']):
                points = corners(target['box'])
                draw.line(points+[points[0]], fill='red', width=1)
                draw.text(points[0], f"T{index} C{target['label']}", fill='red')
            path = Path(output)/'preview'/group['id']/f"light-{image['light']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parent.parent/'datasets'/'gray8'
    parser.add_argument('--data-root', default=str(default_root),
                        help='处理后的实物父目录，默认项目同级的datasets/gray8')
    parser.add_argument('--output', default='data')
    parser.add_argument('--metadata-only', action='store_true', help='只有JSON时仅检查标注，不划分训练数据')
    parser.add_argument('--preview', type=int, default=0, help='生成前N组标签复核图，需要BMP')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.preview < 0 or (args.metadata_only and args.preview):
        parser.error('preview须为非负数，且不能与metadata-only同时使用')
    output = Path(args.output)
    if any((output/name).exists() for name in ('all.json', 'train.json', 'val.json', 'test.json')):
        parser.error('输出目录已有数据索引，请使用新目录，避免覆盖固定的数据划分')
    manifest, report = build_manifest(args.data_root, require_images=not args.metadata_only)
    write_json(output/'report.json', report)
    if report['errors']:
        parser.error(f"数据检查失败，详见 {output/'report.json'}")
    write_json(output/'all.json', manifest)
    print(f"{len(report['wheels'])}个轮毂，{report['group_count']}组，{report['merged_target_count']}个组级候选")
    if args.metadata_only:
        print('仅完成JSON检查；未生成训练划分。')
        return
    splits, summary = split_manifest(manifest, seed=args.seed)
    for name, split in splits.items():
        write_json(output/f'{name}.json', split)
    report['split'] = summary
    write_json(output/'report.json', report)
    if args.preview:
        draw_preview(manifest, output, args.preview)
    print(f'已生成 {output}/train.json、val.json、test.json；训练前请查看report.json及标签复核图。')


if __name__ == '__main__':
    main()
