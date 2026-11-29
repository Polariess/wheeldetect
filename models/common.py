"""Shared building blocks and OBB decoding; each experiment owns its parameters."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Conv(nn.Sequential):
    def __init__(self, cin, cout, kernel=3, stride=1, groups=1):
        super().__init__(nn.Conv2d(cin, cout, kernel, stride, kernel//2, groups=groups, bias=False),
                         nn.GroupNorm(math.gcd(8, cout), cout), nn.SiLU(inplace=True))


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.net = nn.Sequential(Conv(cin, cin, 3, stride, groups=cin), Conv(cin, cout, 1))
        self.residual = cin == cout and stride == 1

    def forward(self, x):
        result = self.net(x)
        return x+result if self.residual else result


class OrientedDetector(nn.Module):
    """Identical head definition and decoding in all experiments, not shared weights."""
    def init_head(self, channels, classes):
        self.classes = classes
        self.cls_tower = nn.Sequential(Block(channels, channels), Block(channels, channels))
        self.box_tower = nn.Sequential(Block(channels, channels), Block(channels, channels))
        self.classifier = nn.Conv2d(channels, classes, 1)
        self.regressor = nn.Conv2d(channels, 6, 1)
        nn.init.constant_(self.classifier.bias, -math.log(99))
        nn.init.zeros_(self.regressor.weight)
        with torch.no_grad():
            self.regressor.bias.copy_(torch.tensor([0., 0., 1., 1., 1., 0.]))

    def validate_input(self, images, lights, divisor):
        if images.ndim != 5 or images.shape[1] != lights or images.shape[2] != 1:
            raise ValueError(f'Expected [B,{lights},1,H,W]')
        if images.shape[-2] % divisor or images.shape[-1] % divisor:
            raise ValueError(f'Input dimensions must be divisible by {divisor}')

    def predict_features(self, features):
        logits, raw, points, strides, levels = [], [], [], [], []
        for level, (feature, stride) in enumerate(zip(features, self.strides)):
            cls = self.classifier(self.cls_tower(feature))
            reg = self.regressor(self.box_tower(feature))
            h, w = feature.shape[-2:]
            yy, xx = torch.meshgrid(torch.arange(h, device=feature.device),
                                    torch.arange(w, device=feature.device), indexing='ij')
            points.append(torch.stack((xx+.5, yy+.5), -1).reshape(-1, 2)*stride)
            strides.append(torch.full((h*w,), stride, device=feature.device))
            levels.append(torch.full((h*w,), level, device=feature.device))
            logits.append(cls.flatten(2).transpose(1, 2))
            raw.append(reg.flatten(2).transpose(1, 2))
        raw = torch.cat(raw, 1).float()
        points, strides = torch.cat(points).float(), torch.cat(strides).float()
        center = points[None]+raw[..., :2]*strides[None, :, None]
        wh = raw[..., 2:4].clamp(-4, 8).exp()*strides[None, :, None]
        theta = .5*torch.atan2(raw[..., 5], raw[..., 4])
        return {'logits': torch.cat(logits, 1), 'boxes': torch.cat((center, wh, theta[..., None]), -1),
                'raw': raw, 'points': points, 'strides': strides, 'levels': torch.cat(levels)}


def tiny_pyramid(model, c2):
    """Same tiny backbone/FPN math in the two existing baselines."""
    c3 = model.stage3(c2)
    c4 = model.stage4(c3)
    p = [layer(c) for layer, c in zip(model.lateral, (c2, c3, c4))]
    p[1] = p[1]+F.interpolate(p[2], size=p[1].shape[-2:], mode='nearest')
    p[0] = p[0]+F.interpolate(p[1], size=p[0].shape[-2:], mode='nearest')
    return [layer(feature) for layer, feature in zip(model.output, p)]
