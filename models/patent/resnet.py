"""Grayscale ResNet-18 topology [2,2,2,2], GroupNorm for small detection batches."""
import math
from torch import nn


def norm(channels):
    return nn.GroupNorm(math.gcd(8, channels), channels)


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm1 = norm(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.norm2 = norm(cout)
        self.shortcut = (nn.Identity() if cin == cout and stride == 1 else
                         nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), norm(cout)))

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out+identity)


def stage(cin, cout, stride):
    return nn.Sequential(BasicBlock(cin, cout, stride), BasicBlock(cout, cout))


class ResNet18Encoder(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        if width < 8:
            raise ValueError('ResNet base_width must be at least 8')
        self.stem = nn.Sequential(nn.Conv2d(1, width, 7, 2, 3, bias=False), norm(width),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        self.layer1 = stage(width, width, 1)
        self.layer2 = stage(width, width*2, 2)
        self.layer3 = stage(width*2, width*4, 2)
        self.layer4 = stage(width*4, width*8, 2)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

    def shallow(self, images):
        return self.layer1(self.stem(images))

    def deep(self, c2):
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]
