"""Group-level, class-aware, one-to-one matching using exact polygon rotated IoU."""
from collections import Counter
import math
from . import LABELS
from .geometry import rotated_iou


def evaluate(groups, predictions, score_threshold=.25, iou_threshold=.5):
    if not 0 <= score_threshold <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError('score threshold must be in [0,1], IoU in (0,1]')
    expected = {g['id'] for g in groups}
    if set(predictions) != expected:
        raise ValueError(f'Prediction coverage mismatch: missing={sorted(expected-set(predictions))[:5]}, extra={sorted(set(predictions)-expected)[:5]}')
    for gid, rows in predictions.items():
        for pred in rows:
            if (not isinstance(pred['label'], int) or not 0 <= pred['label'] < len(LABELS)
                    or not math.isfinite(pred['score']) or not 0 <= pred['score'] <= 1
                    or len(pred['box']) != 5 or not all(math.isfinite(v) for v in pred['box'])
                    or min(pred['box'][2:4]) <= 0):
                raise ValueError(f'{gid}: invalid prediction record')
    totals, rows = Counter(), []
    for label, name in enumerate(LABELS):
        ground = {g['id']: [t for t in g['targets'] if t['label'] == label] for g in groups}
        n_gt = sum(map(len, ground.values()))
        ranked = sorted([(p['score'], gid, p) for gid, ps in predictions.items()
                         for p in ps if p['label'] == label], key=lambda x: x[0], reverse=True)
        used = {gid: set() for gid in ground}
        tp, fp, ranked_tp = 0, 0, []
        length_errors, short_errors, center_errors = [], [], []
        for score, gid, pred in ranked:
            matches = [(rotated_iou(pred['box'], t['box']), j) for j, t in enumerate(ground[gid]) if j not in used[gid]]
            overlap, j = max(matches, default=(0, -1))
            match = overlap >= iou_threshold and j >= 0
            ranked_tp.append(int(match))
            if match:
                used[gid].add(j)
            if score < score_threshold:
                continue
            if match:
                tp += 1
                a, b = pred['box'], ground[gid][j]['box']
                length_errors.append(abs(a[2]-b[2]))
                short_errors.append(abs(a[3]-b[3]))
                center_errors.append(math.hypot(a[0]-b[0], a[1]-b[1]))
            else:
                fp += 1
        # All-points interpolated AP over ALL exported predictions, not just the operating threshold.
        ctp, recalls, precisions = 0, [0.0], [0.0]
        for k, matched in enumerate(ranked_tp, 1):
            ctp += matched
            recalls.append(ctp/max(n_gt, 1))
            precisions.append(ctp/k)
        recalls.append(1.0)
        precisions.append(0.0)
        for k in range(len(precisions)-2, -1, -1):
            precisions[k] = max(precisions[k], precisions[k+1])
        ap = sum((recalls[k]-recalls[k-1])*precisions[k] for k in range(1, len(recalls))) if n_gt else None
        mean = lambda xs: sum(xs)/len(xs) if xs else None
        row = {'label': name, 'gt': n_gt, 'tp': tp, 'fp': fp, 'fn': n_gt-tp,
               'precision': tp/(tp+fp) if tp+fp else 0.0, 'recall': tp/n_gt if n_gt else None,
               'ap': ap, 'long_side_mae_px': mean(length_errors), 'short_side_mae_px': mean(short_errors),
               'center_mae_px': mean(center_errors)}
        rows.append(row)
        totals.update({k: row[k] for k in ('gt', 'tp', 'fp', 'fn')})
    normal = [g['id'] for g in groups if not g['targets']]
    false_normal = sum(any(p['score'] >= score_threshold for p in predictions[gid]) for gid in normal)
    aps = [r['ap'] for r in rows if r['ap'] is not None]
    return {'score_threshold': score_threshold, 'rotated_iou_threshold': iou_threshold,
            'groups': len(groups), **dict(totals),
            'precision': totals['tp']/max(totals['tp']+totals['fp'], 1),
            'recall': totals['tp']/totals['gt'] if totals['gt'] else None,
            'map_at_iou': sum(aps)/len(aps) if aps else None,
            'fp_per_group': totals['fp']/max(len(groups), 1),
            'normal_groups': len(normal), 'normal_groups_with_fp': false_normal,
            'normal_group_false_alarm_rate': false_normal/len(normal) if normal else None,
            'per_class': rows}

