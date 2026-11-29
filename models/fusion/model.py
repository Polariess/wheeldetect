"""四光源轻量融合基线：先共享浅层编码，再融合，最后检测。"""
import torch
from torch import nn
import torch.nn.functional as F
from ..common import Conv, Block, OrientedDetector, tiny_pyramid


class LightFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.light_embedding = nn.Parameter(torch.randn(1, 4, channels, 1, 1)*.02)
        self.score = nn.Sequential(Conv(channels*3, channels, 1), nn.Conv2d(channels, 1, 1))
        self.directional = Conv(channels*4, channels, 1)
        self.mix = Conv(channels*4, channels, 1)

    def forward(self, features):
        b, lights, c, h, w = features.shape
        common = features.mean(1, keepdim=True).expand_as(features)
        smooth = F.avg_pool2d(features.reshape(b*lights, c, h, w), 3, 1, 1).reshape_as(features)
        difference = smooth-smooth.mean(1, keepdim=True)
        encoded = features+self.light_embedding
        scores = self.score(torch.cat((encoded, common, difference), 2).reshape(b*lights, 3*c, h, w))
        weights = scores.reshape(b, lights, 1, h, w).softmax(1)
        selected = (weights*encoded).sum(1)
        diff = (weights*difference).sum(1)
        directional = self.directional(difference.reshape(b, lights*c, h, w))
        return common[:, 0]+self.mix(torch.cat((common[:, 0], selected, diff, directional), 1)), weights


class FusionBaselineDetector(OrientedDetector):
    architecture = 'fusion'
    mode = 'fusion'
    strides = (4, 8, 16)

    def __init__(self, classes=6, width=32, fpn_channels=64):
        super().__init__()
        if width < 8 or fpn_channels < 8:
            raise ValueError('width and fpn_channels must be at least 8')
        self.settings = dict(architecture=self.architecture, classes=classes, width=width, fpn_channels=fpn_channels)
        self.stem = nn.Sequential(Conv(1, width//2, 3, 2), Block(width//2, width, 2), Block(width, width))
        self.fusion = LightFusion(width)
        self.stage3 = nn.Sequential(Block(width, width*2, 2), Block(width*2, width*2))
        self.stage4 = nn.Sequential(Block(width*2, width*4, 2), Block(width*4, width*4))
        self.lateral = nn.ModuleList([Conv(c, fpn_channels, 1) for c in (width, width*2, width*4)])
        self.output = nn.ModuleList([Block(fpn_channels, fpn_channels) for _ in self.strides])
        self.init_head(fpn_channels, classes)

    def forward(self, images):
        self.validate_input(images, 4, 16)
        b, lights, _, h, w = images.shape
        shallow = self.stem(images.reshape(b*lights, 1, h, w))
        c2, _ = self.fusion(shallow.reshape(b, lights, *shallow.shape[1:]))
        return self.predict_features(tiny_pyramid(self, c2))
