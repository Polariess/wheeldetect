import math
import torch
import torch.nn.functional as F


def probiou(a, b, eps=1e-7):
    """Paired Gaussian box similarity; input angles in radians, float32 under AMP."""
    def covariance(box):
        w2, h2 = box[..., 2].square()/12, box[..., 3].square()/12
        c, s = box[..., 4].cos(), box[..., 4].sin()
        return w2*c.square()+h2*s.square(), w2*s.square()+h2*c.square(), (w2-h2)*c*s
    a1, b1, c1 = covariance(a.float())
    a2, b2, c2 = covariance(b.float())
    dx, dy = a[..., 0]-b[..., 0], a[..., 1]-b[..., 1]
    den = ((a1+a2)*(b1+b2)-(c1+c2).square()).clamp_min(eps)
    location = .25*((a1+a2)*dy.square()+(b1+b2)*dx.square()-2*(c1+c2)*dx*dy)/den
    det = ((a1*b1-c1.square()).clamp_min(eps)*(a2*b2-c2.square()).clamp_min(eps)).sqrt()
    shape = .5*(den/(4*det+eps)+eps).clamp_min(eps).log()
    distance = (location+shape).clamp(eps, 100)
    return 1-(1-(-distance).exp()+eps).clamp_min(eps).sqrt()


def target_level(length, levels):
    # P2/P3/P4 in baselines; P2/P3/P4/P5 in the ResNet patent variant.
    preferred = 0 if length <= 64 else (1 if length <= 160 else (2 if length <= 320 else 3))
    return min(preferred, levels-1)


@torch.no_grad()
def assign(output, target):
    points, strides, levels = output['points'], output['strides'], output['levels']
    level_count = int(levels.max())+1
    n = len(points)
    owner = torch.full((n,), -1, dtype=torch.long, device=points.device)
    valid = target['valid_mask'].to(points.device)
    ix = points[:, 0].long().clamp(0, valid.shape[1]-1)
    iy = points[:, 1].long().clamp(0, valid.shape[0]-1)
    valid_points = valid[iy, ix]
    ignored = ~valid_points
    boxes = target['boxes'].to(points.device)
    for box in target['ignore_boxes'].to(points.device):
        dx, dy = points[:, 0]-box[0], points[:, 1]-box[1]
        a = box[4]*math.pi/180
        u, v = dx*a.cos()+dy*a.sin(), -dx*a.sin()+dy*a.cos()
        ignored |= (u.abs() <= box[2]/2+strides) & (v.abs() <= box[3]/2+strides)
    # Assign larger objects first; smaller ones can take priority in overlaps.
    for gi in (boxes[:, 2]*boxes[:, 3]).argsort(descending=True).tolist():
        box = boxes[gi]
        length = float(box[2:4].max())
        level = target_level(length, level_count)
        dx, dy = points[:, 0]-box[0], points[:, 1]-box[1]
        a = box[4]*math.pi/180
        u, v = dx*a.cos()+dy*a.sin(), -dx*a.sin()+dy*a.cos()
        ru = torch.maximum(torch.minimum(box[2]/2, strides*1.5), strides*.75)
        rv = torch.maximum(torch.minimum(box[3]/2, strides*1.5), strides*.75)
        eligible = (levels == level) & (u.abs() <= ru) & (v.abs() <= rv) & valid_points
        owner[eligible] = gi
    # Avoid dropping a tiny GT between grid centers or a GT displaced by overlap.
    unmatched = 0
    for gi in range(len(boxes)):
        if (owner == gi).any():
            continue
        box = boxes[gi]
        level = target_level(float(box[2:4].max()), level_count)
        distance = (points-box[:2]).square().sum(-1)
        candidates = (levels == level) & (owner < 0) & valid_points & (distance <= (strides*2).square())
        if candidates.any():
            index = distance.masked_fill(~candidates, float('inf')).argmin()
            owner[index] = gi
        else:
            unmatched += 1
    return owner, ignored, unmatched


def detection_loss(output, targets):
    cls_sum = output['logits'].float().sum()*0
    box_sum = output['boxes'].sum()*0
    aux_sum, angle_sum = box_sum, box_sum
    positives, unmatched = 0, 0
    for bi, target in enumerate(targets):
        owner, ignored, missed = assign(output, target)
        unmatched += missed
        positive = owner >= 0
        count = int(positive.sum())
        positives += count
        logits = output['logits'][bi].float()
        labels = target['labels'].to(logits.device)
        truth = torch.zeros_like(logits)
        if count:
            truth[positive, labels[owner[positive]]] = 1
        ce = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
        prob = logits.sigmoid()
        pt = truth*prob+(1-truth)*(1-prob)
        alpha = truth*.25+(1-truth)*.75
        cls_sum = cls_sum+(alpha*(1-pt).square()*ce)[~ignored | positive].sum()
        if count:
            gt = target['boxes'].to(logits.device)[owner[positive]].clone()
            gt[:, 4] *= math.pi/180
            pred = output['boxes'][bi, positive].float()
            box_sum = box_sum+(1-probiou(pred, gt)).sum()
            stride = output['strides'][positive, None]
            center_loss = F.smooth_l1_loss(pred[:, :2]/stride, gt[:, :2]/stride, reduction='none').sum(-1)
            size_loss = F.smooth_l1_loss(pred[:, 2:4].log(), gt[:, 2:4].log(), reduction='none').sum(-1)
            aux_sum = aux_sum+(center_loss+size_loss).sum()
            vector = F.normalize(output['raw'][bi, positive, 4:6], dim=-1, eps=1e-6)
            true_vector = torch.stack(((2*gt[:, 4]).cos(), (2*gt[:, 4]).sin()), -1)
            eccentricity = (1-gt[:, 3]/gt[:, 2]).clamp(0, 1)
            angle_sum = angle_sum+((1-(vector*true_vector).sum(-1))*eccentricity).sum()
    normalizer = max(positives, 1)
    cls, box, aux, angle = [v/normalizer for v in (cls_sum, box_sum, aux_sum, angle_sum)]
    total = cls+2*box+.25*aux+.2*angle
    return {'total': total, 'cls': cls, 'box': box, 'aux': aux, 'angle': angle,
            'positives': positives, 'unassigned_gt': unmatched}
