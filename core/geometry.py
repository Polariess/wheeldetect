"""Pixel coordinates, y down, clockwise degrees; canonical w >= h, -90 <= a < 90."""
import math


def canonical(box):
    x, y, w, h, a = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h, a)) or min(w, h) <= 0:
        raise ValueError(f"Invalid rotated box: {box}")
    if w < h:
        w, h, a = h, w, a + 90
    return [x, y, w, h, (a + 90) % 180 - 90]


def corners(box):
    x, y, w, h, a = box
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return [(x + c * u - s * v, y + s * u + c * v)
            for u, v in [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]]


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    return abs(sum(p[0]*q[1] - p[1]*q[0]
                   for p, q in zip(points, points[1:] + points[:1]))) / 2


def intersection(subject, clip):
    output = list(subject)
    for a, b in zip(clip, clip[1:] + clip[:1]):
        incoming, output = output, []
        if not incoming:
            break
        def side(p):
            return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
        prev = incoming[-1]
        dp = side(prev)
        for cur in incoming:
            dc = side(cur)
            if (dc >= -1e-9) != (dp >= -1e-9):
                t = dp / (dp-dc)
                output.append((prev[0]+t*(cur[0]-prev[0]), prev[1]+t*(cur[1]-prev[1])))
            if dc >= -1e-9:
                output.append(cur)
            prev, dp = cur, dc
    return output


def aabb(box):
    pts = corners(box)
    return [min(p[0] for p in pts), min(p[1] for p in pts),
            max(p[0] for p in pts), max(p[1] for p in pts)]


def rotated_iou(a, b):
    aa, bb = aabb(a), aabb(b)
    if aa[2] <= bb[0] or bb[2] <= aa[0] or aa[3] <= bb[1] or bb[3] <= aa[1]:
        return 0.0
    inter = polygon_area(intersection(corners(a), corners(b)))
    return min(1.0, max(0.0, inter / max(a[2]*a[3]+b[2]*b[3]-inter, 1e-12)))


def angle_distance(a, b):
    return abs((a-b+90) % 180-90)


def nms(detections, iou_threshold=0.3, max_detections=1000):
    """Exact class-aware rotated NMS. Never use a distance fallback for predictions."""
    pending = sorted(detections, key=lambda d: d['score'], reverse=True)
    kept = []
    while pending and len(kept) < max_detections:
        best, pending = pending[0], pending[1:]
        kept.append(best)
        pending = [d for d in pending if d['label'] != best['label']
                   or rotated_iou(d['box'], best['box']) < iou_threshold]
    return kept
