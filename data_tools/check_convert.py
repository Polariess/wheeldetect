"""检查每组四光源的格式、尺寸和通道；无损灰度转换到全新数据集。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.annotations import NAME, read_json
from core.images import read_bmp


def pixel_hash(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def inspect_image(path):
    pixels = read_bmp(path)  # Full decode, including strict R=G=B verification.
    with path.open('rb') as stream:
        header = stream.read(64)
    dib_size = struct.unpack_from('<I', header, 14)[0]
    bits_offset = 24 if dib_size == 12 else 28
    bits = struct.unpack_from('<H', header, bits_offset)[0]
    with Image.open(path) as image:
        mode, channels = image.mode, len(image.getbands())
    return {'width': pixels.shape[1], 'height': pixels.shape[0], 'file_bytes': path.stat().st_size,
            'storage_bits_per_pixel': bits, 'decoded_mode': mode, 'decoded_channels': channels,
            'rgb_channels_identical': True if mode in ('RGB', 'RGBA') else None,
            'lossless_grayscale': True, 'pixel_sha256': pixel_hash(pixels)}


def scan_dataset(source):
    source = Path(source).resolve()
    if not source.is_dir():
        raise ValueError(f'输入目录不存在：{source}')
    if (source/'annotations.json').is_file() or any(p.is_file() and p.suffix.lower() == '.bmp' for p in source.iterdir()):
        folders = [source]
    else:
        folders = sorted(p for p in source.iterdir() if p.is_dir()
                         and ((p/'annotations.json').is_file() or any(q.suffix.lower() == '.bmp' for q in p.iterdir())))
    if not folders:
        raise ValueError('未发现轮毂文件夹或生产BMP文件')
    report = {'source': str(source), 'errors': [], 'warnings': [], 'groups': [], 'images': [],
              'point_resolution_summary': {}, 'point_format_summary': {}, 'conversion': {'performed': False}}
    plans, annotations, resolutions, formats = [], {}, defaultdict(Counter), defaultdict(Counter)
    found_count, missing_count = 0, 0
    for folder in folders:
        wheel = folder.name
        annotation_path = folder/'annotations.json'
        annotation = read_json(annotation_path) if annotation_path.is_file() else None
        annotations[wheel] = annotation
        if annotation is None:
            report['warnings'].append(f'{wheel}: 无annotations.json，仅处理图片')
        indexed = {}
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() != '.bmp':
                continue
            match = NAME.fullmatch(path.name)
            if not match:
                report['errors'].append(f'{wheel}/{path.name}: 不符合点位-光源-旋转位置命名')
                continue
            camera, light, position = map(int, match.groups())
            if light not in (range(1, 5) if camera == 1 else range(5, 9)):
                report['errors'].append(f'{wheel}/{path.name}: 光源编号与点位不符')
                continue
            key = (camera, light, position)
            if key in indexed:
                report['errors'].append(f'{wheel}/{path.name}: 与其他文件重复表示同一采集位置')
                continue
            indexed[key] = path
        for camera in (1, 2):
            lights = range(1, 5) if camera == 1 else range(5, 9)
            for position in range(1, 11):
                group = {'id': f'{wheel}/{camera}-{position}', 'camera': camera, 'position': position,
                         'images': [], 'missing_images': []}
                for light in lights:
                    key = (camera, light, position)
                    expected = f'{camera}-{light}-{position}.bmp'
                    if key not in indexed:
                        group['missing_images'].append(f'{wheel}/{expected}')
                        missing_count += 1
                        continue
                    path = indexed[key]
                    found_count += 1
                    try:
                        info = inspect_image(path)
                    except ValueError as exc:
                        report['errors'].append(str(exc))
                        continue
                    relative = f'{wheel}/{path.name}'
                    info.update(path=relative, source_light=light, light_condition=light if camera == 1 else light-4)
                    if annotation is not None:
                        meta = annotation.get('images', {}).get(path.name)
                        if meta is None:
                            report['errors'].append(f'{relative}: 标注JSON中没有同名图像元数据')
                        elif [meta.get('width'), meta.get('height')] != [info['width'], info['height']]:
                            report['errors'].append(f'{relative}: 实际像素尺寸与标注不一致，不能自动缩放或修改坐标')
                    report['images'].append(info)
                    group['images'].append(info)
                    plans.append((path, relative, info))
                    resolutions[camera][f"{info['width']}x{info['height']}"] += 1
                    formats[camera][f"{info['decoded_mode']}:{info['decoded_channels']}ch:{info['storage_bits_per_pixel']}bpp"] += 1
                sizes = {(i['width'], i['height']) for i in group['images']}
                channels = {i['decoded_channels'] for i in group['images']}
                storage = {(i['decoded_mode'], i['storage_bits_per_pixel']) for i in group['images']}
                group.update(complete=len(group['images']) == 4,
                             comparison_scope='complete_four_lights' if len(group['images']) == 4 else 'available_images_only',
                             pixel_dimensions_consistent=len(sizes) == 1 if sizes else None,
                             decoded_channels_consistent=len(channels) == 1 if channels else None,
                             storage_format_consistent=len(storage) == 1 if storage else None)
                if len(sizes) > 1:
                    report['errors'].append(f"{group['id']}: 同组四光源像素尺寸冲突 {sorted(sizes)}")
                if len(channels) > 1 or len(storage) > 1:
                    report['warnings'].append(f"{group['id']}: 原始存储模式/通道不统一；灰度内容可无损规范为8位单通道")
                report['groups'].append(group)
    for camera, counts in resolutions.items():
        report['point_resolution_summary'][str(camera)] = dict(counts)
        report['point_format_summary'][str(camera)] = dict(formats[camera])
        if len(counts) > 1:
            report['warnings'].append(f'点位{camera}: 不同组/实物存在多种像素尺寸，请核实采集设置；不强制缩放')
    report['summary'] = {'wheels': len(folders), 'groups': len(report['groups']),
                         'groups_with_images': sum(bool(g['images']) for g in report['groups']),
                         'complete_groups': sum(g['complete'] for g in report['groups']),
                         'images_found': found_count, 'images_decoded': len(plans), 'missing_images': missing_count,
                         'dataset_complete': missing_count == 0 and not report['errors'],
                         'source_modes': dict(Counter(i['decoded_mode'] for i in report['images'])),
                         'all_source_channel_counts_equal': len({i['decoded_channels'] for i in report['images']}) == 1 if plans else None,
                         'errors': len(report['errors']), 'warnings': len(report['warnings'])}
    return report, plans, annotations


def convert_dataset(source, output, allow_incomplete=False, report_path=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f'输出目录已存在，拒绝覆盖：{output}')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('输入与输出目录必须独立，不能互相嵌套')
    if report_path and Path(report_path).exists():
        raise ValueError(f'报告已存在，拒绝覆盖：{report_path}')
    if report_path and (Path(report_path).resolve().is_relative_to(source) or Path(report_path).resolve().is_relative_to(output)):
        raise ValueError('额外报告须放在输入和输出目录之外；输出目录会自动保存_format_report.json')
    report, plans, annotations = scan_dataset(source)
    blocked = bool(report['errors']) or (report['summary']['missing_images'] > 0 and not allow_incomplete)
    if blocked:
        if report_path:
            save_json_new(report_path, report)
        reason = report['errors'][:5] or ['缺图；只有确认处理不完整示例时才能使用 --allow-incomplete']
        raise ValueError('检查未通过，未创建输出数据集：'+'；'.join(reason))
    # Exclusive creation; never open an existing image or annotation for writing.
    output.mkdir(parents=True, exist_ok=False)
    try:
        for path, relative, info in plans:
            pixels = read_bmp(path)
            if pixels.shape != (info['height'], info['width']) or pixel_hash(pixels) != info['pixel_sha256']:
                raise ValueError(f'{path}: 扫描后内容已变化，停止转换')
            target = output/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                Image.fromarray(pixels).save(stream, format='BMP')
            if not np.array_equal(read_bmp(target), pixels):
                raise ValueError(f'{target}: 输出像素校验失败')
            info['output_sha256'] = file_hash(target)
            info['output_file_bytes'] = target.stat().st_size
            info['output_bits_per_pixel'] = inspect_image(target)['storage_bits_per_pixel']
            if info['output_bits_per_pixel'] != 8:
                raise ValueError(f'{target}: 输出不是8位BMP')
            wheel = Path(relative).parts[0]
            annotation = annotations[wheel]
            if annotation is not None:
                annotation['images'][path.name]['sha256'] = info['output_sha256']
        for wheel, annotation in annotations.items():
            if annotation is not None:
                save_json_new(output/wheel/'annotations.json', annotation)
        report['conversion'] = {'performed': True, 'verified': True, 'output': str(output),
            'converted_images': len(plans), 'output_mode': 'L', 'output_bits_per_pixel': 8,
            'pixel_values_unchanged': True, 'annotation_coordinates_unchanged': True,
            'dataset_complete': report['summary']['dataset_complete'],
            'note': '仅更新已转换图像的文件SHA256。缺图未补造，原始数据未写入；所有输出像素逐项校验。'}
    except Exception as exc:
        report['conversion'] = {'performed': False, 'verified': False, 'output': str(output),
                                'error': str(exc), 'note': '输出目录可能含部分文件，不能作为有效转换结果。原始数据未修改。'}
        save_json_new(output/'_format_report.json', report)
        raise
    save_json_new(output/'_format_report.json', report)
    if report_path:
        save_json_new(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='轮毂父目录，或一个轮毂目录')
    parser.add_argument('--output', help='指定则转换；必须是尚不存在的新目录')
    parser.add_argument('--report', help='额外保存JSON检查报告，不覆盖已有文件')
    parser.add_argument('--allow-incomplete', action='store_true', help='只处理现有示例图片，缺图如实报告')
    args = parser.parse_args()
    try:
        if args.output:
            report = convert_dataset(args.source, args.output, args.allow_incomplete, args.report)
        else:
            report, _, _ = scan_dataset(args.source)
            if args.report:
                if Path(args.report).resolve().is_relative_to(Path(args.source).resolve()):
                    raise ValueError('检查报告不能写入原始数据目录')
                save_json_new(args.report, report)
        print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
        for error in report['errors']:
            print('ERROR:', error)
        if args.output:
            print(f"转换了{report['conversion']['converted_images']}张，已逐像素验证；报告在 {args.output}/_format_report.json")
        if report['summary']['missing_images']:
            print('数据集不完整：缺图不会被伪造，不能直接作为完整训练数据。')
        if report['errors'] or (report['summary']['missing_images'] and not args.allow_incomplete):
            raise SystemExit(2)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
