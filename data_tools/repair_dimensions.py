"""按BMP实际宽高修正raw各实物目录中的标注JSON，保留备份和统一日志。"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from PIL import Image


def atomic_json(path, data):
    path = Path(path)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.'+path.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def repair_json(path, source, backup_root):
    original = path.read_bytes()
    data = json.loads(original.decode('utf-8-sig'))
    result = {'json': path.relative_to(source).as_posix(), 'result': 'unchanged',
              'images_checked': 0, 'states': {}, 'changes': [], 'errors': []}
    if (not isinstance(data, dict) or not isinstance(data.get('images'), dict)
            or not isinstance(data.get('annotations_by_image'), dict)):
        result['result'] = 'skipped'
        result['reason'] = '非标注JSON，缺少images或annotations_by_image字典'
        return result
    annotations = data.get('annotations_by_image', {})
    states = Counter()
    for name, meta in data['images'].items():
        if Path(name).suffix.lower() != '.bmp':
            continue
        if not isinstance(meta, dict):
            result['errors'].append({'image': name, 'error': '图片元数据不是字典'})
            continue
        status = meta.get('status')
        states[str(status) if status is not None else '<missing>'] += 1
        try:
            image_path = (path.parent/name).resolve()
            if not image_path.is_relative_to(path.parent.resolve()):
                raise ValueError('图片路径超出当前实物目录')
            # Header only: leave BMP bytes and pixel data untouched.
            with Image.open(image_path) as image:
                if image.format != 'BMP':
                    raise ValueError('实际文件格式为'+str(image.format))
                width, height = image.size
            if min(width, height) <= 0:
                raise ValueError('BMP实际宽高无效')
            result['images_checked'] += 1
        except (OSError, ValueError) as exc:
            result['errors'].append({'image': name, 'status': status, 'error': str(exc)})
            continue
        old_width, old_height = meta.get('width'), meta.get('height')
        if type(old_width) is int and type(old_height) is int and (old_width, old_height) == (width, height):
            continue
        rows = annotations.get(name) if isinstance(annotations, dict) else None
        reason = ('invalid_or_missing' if type(old_width) is not int or type(old_height) is not int
                  else 'zero_or_negative' if min(old_width, old_height) <= 0 else 'nonzero_mismatch')
        result['changes'].append({'image': name, 'status': status,
                                  'annotation_count': len(rows) if isinstance(rows, list) else None,
                                  'reason': reason,
                                  'before': {k: meta[k] for k in ('width', 'height') if k in meta},
                                  'after': {'width': width, 'height': height}})
        meta['width'], meta['height'] = width, height
    result['states'] = dict(states)
    if result['changes']:
        if path.read_bytes() != original:
            raise RuntimeError('读取期间JSON已变化，已跳过写入：'+str(path))
        backup = backup_root/path.relative_to(source)
        backup.parent.mkdir(parents=True, exist_ok=True)
        with backup.open('xb') as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(path, data)
        result['result'] = 'repaired'
        result['backup'] = str(backup)
        result['sha256_before'] = hashlib.sha256(original).hexdigest()
        result['sha256_after'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def repair_dataset(source):
    source = Path(source).resolve()
    if not source.is_dir():
        raise ValueError('raw目录不存在：'+str(source))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    log_path = source.parent/f'dimension_repair_log_{stamp}.json'
    backup_root = source.parent/f'dimension_repair_backups_{stamp}'
    report = {'source': str(source), 'started_at': datetime.now(timezone.utc).isoformat(),
              'log': str(log_path), 'backup_root': str(backup_root), 'completed': False,
              'files': [], 'errors': []}
    with log_path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    try:
        for wheel in sorted(p for p in source.iterdir() if p.is_dir() and not p.is_symlink()):
            for path in sorted(p for p in wheel.iterdir() if p.is_file() and p.suffix.lower() == '.json'):
                try:
                    if path.is_symlink():
                        raise ValueError('请使用实物目录内的实体JSON文件')
                    result = repair_json(path, source, backup_root)
                    report['files'].append(result)
                    print(f"{result['json']}: {result['result']}, 检查{result['images_checked']}张，"
                          f"修正{len(result['changes'])}条，错误{len(result['errors'])}条", flush=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    report['errors'].append({'json': path.relative_to(source).as_posix(), 'error': str(exc)})
                    print(f'{path}: ERROR: {exc}', flush=True)
        report['completed'] = True
    finally:
        changes = [c for f in report['files'] if f['result'] == 'repaired' for c in f['changes']]
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        report['summary'] = {
            'json_files': len(report['files'])+len(report['errors']),
            'json_files_repaired': sum(f['result'] == 'repaired' for f in report['files']),
            'images_checked': sum(f['images_checked'] for f in report['files']),
            'dimensions_repaired': len(changes),
            'repaired_by_status': dict(Counter(str(c['status']) if c['status'] is not None else '<missing>' for c in changes)),
            'repaired_by_reason': dict(Counter(c['reason'] for c in changes)),
            'errors': len(report['errors'])+sum(len(f['errors']) for f in report['files'])}
        atomic_json(log_path, report)
        print('统一日志：'+str(log_path), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='raw父目录，内部为各实物目录')
    args = parser.parse_args()
    try:
        report = repair_dataset(args.source)
    except (OSError, ValueError) as exc:
        parser.exit(2, 'ERROR: '+str(exc)+'\n')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
    if report['summary']['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
