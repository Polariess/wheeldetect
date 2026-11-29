"""ResNet-18 + common/difference attention + guided DCNv2 + oriented detection."""
from torch import nn
import torch.nn.functional as F
from ..common import Conv, OrientedDetector
from .attention import CommonDifferenceAttention
from .deform import DifferenceGuidedEnhancement
from .resnet import ResNet18Encoder


class PatentGuidedDetector(OrientedDetector):
    architecture = 'patent'
    mode = 'fusion'
    strides = (4, 8, 16, 32)

    def __init__(self, classes=6, base_width=64, fpn_channels=64, attention_heads=4):
        super().__init__()
        if fpn_channels < 8 or attention_heads < 1:
            raise ValueError('Invalid FPN channels or attention heads')
        self.settings = dict(architecture=self.architecture, classes=classes, base_width=base_width,
                             fpn_channels=fpn_channels, attention_heads=attention_heads)
        self.encoder = ResNet18Encoder(base_width)
        self.fusion = CommonDifferenceAttention(base_width, attention_heads)
        self.lateral = nn.ModuleList([Conv(base_width*2**i, fpn_channels, 1) for i in range(4)])
        self.smoothing = nn.ModuleList([Conv(fpn_channels, fpn_channels, 3) for _ in range(4)])
        self.enhancement = nn.ModuleList([DifferenceGuidedEnhancement(fpn_channels, base_width) for _ in range(4)])
        self.init_head(fpn_channels, classes)

    def forward(self, images):
        self.validate_input(images, 4, 32)
        b, lights, _, h, w = images.shape
        shallow = self.encoder.shallow(images.reshape(b*lights, 1, h, w))
        grouped = shallow.reshape(b, lights, *shallow.shape[1:])
        c2, guide, _ = self.fusion(grouped)
        pyramid = [layer(c) for layer, c in zip(self.lateral, self.encoder.deep(c2))]
        for i in range(2, -1, -1):
            pyramid[i] = pyramid[i]+F.interpolate(pyramid[i+1], size=pyramid[i].shape[-2:], mode='nearest')
        pyramid = [smooth(p) for smooth, p in zip(self.smoothing, pyramid)]
        enhanced = [layer(p, guide) for layer, p in zip(self.enhancement, pyramid)]
        return self.predict_features(enhanced)
