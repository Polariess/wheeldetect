"""标注检查、四光源标签合并，以及按实物轮毂划分数据集。"""
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from . import LABELS
from .geometry import canonical, rotated_iou, angle_distance
from .images import read_bmp


@dataclass
class MergeSettings:
    iou: float = 0.25
    center_px: float = 2.0
    center_fraction: float = 0.15
    size_ratio: float = 2.5
    elongated_angle_deg: float = 30.0

    def __post_init__(self):
        if not (0 < self.iou <= 1 and self.center_px >= 0 and self.center_fraction >= 0
                and self.size_ratio >= 1 and 0 <= self.elongated_angle_deg <= 90):
            raise ValueError('Invalid cross-light merge thresholds')


def affinity(a, b, settings):
    if a['label'] != b['label']:
        return None
    aa, bb = a['box'], b['box']
    if max(aa[2]/bb[2], bb[2]/aa[2], aa[3]/bb[3], bb[3]/aa[3]) > settings.size_ratio:
        return None
    if min(aa[2]/aa[3], bb[2]/bb[3]) > 2 and angle_distance(aa[4], bb[4]) > settings.elongated_angle_deg:
        return None
    dist = math.hypot(aa[0]-bb[0], aa[1]-bb[1])
    tolerance = settings.center_px + settings.center_fraction * min(aa[3], bb[3])
    iou = rotated_iou(aa, bb)
    if iou < settings.iou and dist > tolerance:
        return None
    return iou + 0.1 * max(0, 1-dist/max(tolerance, 1e-6))


def merge_annotations(per_light, settings=None):
    """No same-light collapse and no transitive chaining through incompatible boxes.

    Returns a medoid box, not an enlarged bounding envelope. Distinct, close defects
    can still be ambiguous without instance IDs; every such candidate is reported.
    """
    settings = settings or MergeSettings()
    nodes = [dict(a, light=int(light), box=canonical(a['box']))
             for light, rows in per_light.items() for a in rows]
    edges, scores, candidates = [], {}, {}
    for i, a in enumerate(nodes):
        for j in range(i+1, len(nodes)):
            b = nodes[j]
            if a['light'] == b['light']:
                continue
            score = affinity(a, b, settings)
            if score is not None:
                scores[i, j] = scores[j, i] = score
                edges.append((score, i, j))
                candidates.setdefault((i, b['light']), []).append(j)
                candidates.setdefault((j, a['light']), []).append(i)
    ambiguous = [{'annotation_index': i, 'other_light': light, 'candidates': js}
                 for (i, light), js in candidates.items() if len(js) > 1]
    clusters = [{i} for i in range(len(nodes))]
    owner = list(range(len(nodes)))
    for _, i, j in sorted(edges, reverse=True):
        ci, cj = owner[i], owner[j]
        if ci == cj:
            continue
        left, right = clusters[ci], clusters[cj]
        if {nodes[k]['light'] for k in left} & {nodes[k]['light'] for k in right}:
            continue
        if not all((a, b) in scores for a in left for b in right):
            continue
        left.update(right)
        for k in right:
            owner[k] = ci
        clusters[cj] = set()
    targets = []
    for cluster in clusters:
        if not cluster:
            continue
        ids = sorted(cluster)
        medoid = max(ids, key=lambda i: sum(scores.get((i, j), 0) for j in ids if i != j))
        members = [nodes[i] for i in ids]
        targets.append({'label': nodes[medoid]['label'], 'box': nodes[medoid]['box'],
                        'visible_lights': sorted(n['light'] for n in members),
                        'source_boxes': members})
    return targets, {'ambiguous': ambiguous, 'settings': asdict(settings)}


NAME = re.compile(r'^([12])-([1-8])-(10|[1-9])\.bmp$', re.I)
VALID_STATUS = {'annotated', 'no_defects'}
CAPTURE_GROUPS = tuple((camera, pos) for camera in (1, 2) for pos in range(1, 11))


def validate_capture(groups, data_root, wheel_ids=None):
    """Require the full 2 cameras x 10 positions x 4 lights for each known wheel.

    Missing whole groups must not be mistaken for inspected, defect-free regions.
    This checks both raw discovery and manifests (including actual file existence).
    """
    root = Path(data_root)
    wheels = set(wheel_ids or ()) | {g['wheel_id'] for g in groups}
    if not wheels:
        raise ValueError('采集清单为空：无法确认任何轮毂的20组/80张图片')
    indexed, ids, invalid = {}, set(), []
    for g in groups:
        key = (g['wheel_id'], g['camera'], g['position'])
        if key in indexed or g['id'] in ids or key[1:] not in CAPTURE_GROUPS:
            invalid.append(f"{g['id']}: duplicate group/id or invalid camera/position")
        indexed[key] = g
        ids.add(g['id'])
    missing, incomplete = [], []
    for wheel in sorted(wheels):
        for camera, pos in CAPTURE_GROUPS:
            gid = f'{wheel}/{camera}-{pos}'
            expected = [f'{wheel}/{camera}-{light if camera == 1 else light+4}-{pos}.bmp'
                        for light in range(1, 5)]
            g = indexed.get((wheel, camera, pos))
            if g is None:
                missing.append({'group': gid, 'reason': 'group_absent_from_input', 'expected_images': expected})
                continue
            records = {}
            for image in g['images']:
                light = image['light']
                match = NAME.fullmatch(Path(image['path']).name)
                source_light = light if camera == 1 else light+4
                if (light not in (1, 2, 3, 4) or light in records or match is None
                        or tuple(map(int, match.groups())) != (camera, source_light, pos)
                        or image.get('source_light', source_light) != source_light):
                    invalid.append(f"{g['id']}: invalid or duplicate light record {image}")
                    continue
                records[light] = image['path']
            absent = [records.get(light, expected[light-1]) for light in range(1, 5)
                      if light not in records or not (root/records[light]).is_file()]
            if absent:
                entry = {'group': gid, 'missing_images': absent}
                if len(absent) == 4:
                    missing.append(dict(entry, reason='all_four_images_missing'))
                else:
                    incomplete.append(entry)
    if missing or incomplete or invalid:
        raise ValueError('整轮采集不完整或格式错误：每个轮毂必须有20组、80张BMP；'
                         '缺失区域未检测，不能解释为无缺陷。\n'
                         +json.dumps({'missing_groups': missing, 'incomplete_groups': incomplete,
                                      'invalid_records': invalid}, ensure_ascii=False, indent=2))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def build_manifest(root, settings=None, require_images=False):
    root = Path(root).resolve()
    files = sorted(root.glob('*/annotations.json'))
    if not files:
        raise ValueError(f'No wheel folders with annotations.json under {root}')
    groups, report = [], {'wheels': [], 'ignored': [], 'errors': [], 'missing_images': [], 'ambiguous_groups': []}
    for path in files:
        wheel = path.parent.name
        d = read_json(path)
        if d.get('version') != 1:
            raise ValueError(f'{path}: unsupported annotation version')
        cs = d.get('coordinate_system', {})
        expected = {'unit': 'px', 'origin': 'top-left', 'x_direction': 'right',
                    'y_direction': 'down', 'angle_unit': 'degrees', 'angle_direction': 'clockwise'}
        if any(cs.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{path}: unsupported coordinate system {cs}')
        labels = {x['name'] for x in d.get('labels', []) if x.get('active', True)}
        if labels != set(LABELS):
            raise ValueError(f'{path}: active labels must be exactly {LABELS}')
        images, annotations = d['images'], d['annotations_by_image']
        parsed = {}
        for name, meta in images.items():
            match = NAME.fullmatch(name)
            if not match:
                report['ignored'].append({'wheel': wheel, 'image': name, 'reason': 'not a production BMP name'})
                continue
            camera, light, pos = map(int, match.groups())
            if light not in (range(1, 5) if camera == 1 else range(5, 9)):
                report['errors'].append(f'{wheel}/{name}: wrong light IDs for camera')
                continue
            parsed[camera, light, pos] = name
        for camera in (1, 2):
            for pos in range(1, 11):
                per_light, records, size = {}, [], None
                errors_before = len(report['errors'])
                for local in range(1, 5):
                    light = local if camera == 1 else local+4
                    name = parsed.get((camera, light, pos))
                    if name is None:
                        report['errors'].append(f'{wheel}/{camera}-{light}-{pos}.bmp: missing metadata')
                        continue
                    meta = images[name]
                    wh = [meta.get('width', 0), meta.get('height', 0)]
                    if min(wh) <= 0 or (size is not None and wh != size):
                        report['errors'].append(f'{wheel}/{name}: invalid/inconsistent dimensions')
                    size = wh
                    status = meta.get('status')
                    if status not in VALID_STATUS or name not in annotations:
                        report['errors'].append(f'{wheel}/{name}: unreviewed or missing annotation entry')
                    rows = annotations.get(name, [])
                    if status == 'no_defects' and rows:
                        report['errors'].append(f'{wheel}/{name}: no_defects status contains boxes')
                    per_light[local] = []
                    for index, row in enumerate(rows):
                        try:
                            b = row['bbox']
                            box = canonical([b[k] for k in ('center_x', 'center_y', 'width', 'height', 'angle')])
                            label = LABELS.index(row['label'])
                            if not (0 <= box[0] < wh[0] and 0 <= box[1] < wh[1]):
                                raise ValueError('box center outside image')
                            per_light[local].append({'label': label, 'box': box, 'annotation_index': index})
                        except (KeyError, ValueError, TypeError) as e:
                            report['errors'].append(f'{wheel}/{name} box {index}: {e}')
                    image_path = path.parent/name
                    if not image_path.is_file():
                        report['missing_images'].append(f'{wheel}/{name}')
                    elif require_images:
                        try:
                            pixels = read_bmp(image_path)
                            if [pixels.shape[1], pixels.shape[0]] != wh:
                                report['errors'].append(f'{wheel}/{name}: BMP size differs from metadata')
                        except ValueError as exc:
                            report['errors'].append(str(exc))
                    records.append({'light': local, 'source_light': light, 'path': f'{wheel}/{name}'})
                if len(report['errors']) != errors_before:
                    continue
                targets, merging = merge_annotations(per_light, settings)
                gid = f'{wheel}/{camera}-{pos}'
                group = {'id': gid, 'wheel_id': wheel, 'camera': camera, 'position': pos,
                         'width': size[0], 'height': size[1], 'images': records,
                         'per_light': {str(k): v for k, v in per_light.items()}, 'targets': targets}
                groups.append(group)
                if merging['ambiguous']:
                    report['ambiguous_groups'].append({'group': gid, **merging})
        report['wheels'].append(wheel)
    if require_images and report['missing_images']:
        report['errors'].append(f"{len(report['missing_images'])} BMP files missing")
    report['group_count'] = len(groups)
    report['per_image_box_count'] = sum(len(v) for g in groups for v in g['per_light'].values())
    report['merged_target_count'] = sum(len(g['targets']) for g in groups)
    report['class_counts'] = dict(Counter(LABELS[t['label']] for g in groups for t in g['targets']))
    report['light_support'] = dict(Counter(str(len(t['visible_lights'])) for g in groups for t in g['targets']))
    report['normal_groups'] = sum(not g['targets'] for g in groups)
    boxes = [t['box'] for g in groups for rows in g['per_light'].values() for t in rows]
    report['box_extent'] = {'min_short_side_px': min((b[3] for b in boxes), default=None),
                            'max_long_side_px': max((b[2] for b in boxes), default=None)}
    manifest = {'version': 1, 'data_root': str(root), 'labels': LABELS,
                'merge_settings': vars(settings or MergeSettings()), 'groups': groups,
                'audit_ok': not report['errors'], 'images_verified': require_images}
    return manifest, report


def split_manifest(manifest, val_ratio=0.2, test_ratio=0.2, seed=42):
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio+test_ratio < 1):
        raise ValueError('Need positive train/val/test fractions adding to 1')
    wheels = sorted({g['wheel_id'] for g in manifest['groups']})
    if len(wheels) < 3:
        raise ValueError('At least 3 physical wheels are required for disjoint train/val/test. The two examples are for audit only.')
    random.Random(seed).shuffle(wheels)
    nv, nt = max(1, round(len(wheels)*val_ratio)), max(1, round(len(wheels)*test_ratio))
    if nv+nt >= len(wheels):
        raise ValueError('Split ratios leave no training wheels')
    partitions = {'val': wheels[:nv], 'test': wheels[nv:nv+nt], 'train': wheels[nv+nt:]}
    result, summary = {}, {'seed': seed, 'partitions': partitions, 'warnings': []}
    for split, ids in partitions.items():
        groups = [dict(g, split=split) for g in manifest['groups'] if g['wheel_id'] in ids]
        result[split] = dict(manifest, groups=groups, split=split)
        counts = Counter(t['label'] for g in groups for t in g['targets'])
        summary[split] = {'groups': len(groups), 'classes': {LABELS[i]: counts[i] for i in range(len(LABELS))}}
        for i in range(len(LABELS)):
            if counts[i] == 0:
                summary['warnings'].append(f'{split}: no ground truth for {LABELS[i]}')
    return result, summary
