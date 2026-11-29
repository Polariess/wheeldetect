"""Experiment A: single visible-light supervision; four passes and union at inference."""
from torch import nn
from ..common import Conv, Block, OrientedDetector, tiny_pyramid


class SingleLightDetector(OrientedDetector):
    architecture = 'single'
    mode = 'single'  # Data protocol, never a switch to another architecture.
    strides = (4, 8, 16)

    def __init__(self, classes=6, width=32, fpn_channels=64):
        super().__init__()
        if width < 8 or fpn_channels < 8:
            raise ValueError('width and fpn_channels must be at least 8')
        self.settings = dict(architecture=self.architecture, classes=classes, width=width, fpn_channels=fpn_channels)
        self.stem = nn.Sequential(Conv(1, width//2, 3, 2), Block(width//2, width, 2), Block(width, width))
        self.stage3 = nn.Sequential(Block(width, width*2, 2), Block(width*2, width*2))
        self.stage4 = nn.Sequential(Block(width*2, width*4, 2), Block(width*4, width*4))
        self.lateral = nn.ModuleList([Conv(c, fpn_channels, 1) for c in (width, width*2, width*4)])
        self.output = nn.ModuleList([Block(fpn_channels, fpn_channels) for _ in self.strides])
        self.init_head(fpn_channels, classes)

    def forward(self, images):
        self.validate_input(images, 1, 16)
        c2 = self.stem(images[:, 0])
        return self.predict_features(tiny_pyramid(self, c2))
