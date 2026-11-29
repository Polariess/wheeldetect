"""Patent common/difference paths and same-pixel Q/K/V cross-light attention."""
import math
import torch
from torch import nn
from ..common import Conv


class CommonDifferenceAttention(nn.Module):
    def __init__(self, channels=64, heads=4):
        super().__init__()
        if channels % heads:
            raise ValueError('channels must be divisible by attention heads')
        self.channels, self.heads = channels, heads
        self.common = Conv(channels, channels, 1)
        self.difference = Conv(channels*2, channels, 3)
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels*2, channels, 1)
        self.value = nn.Conv2d(channels*2, channels, 1)
        self.output = Conv(channels, channels, 1)
        self.guide = Conv(channels, channels, 1)
        # Known illumination identity, not a geometric angle or learned camera pose.
        self.light_embedding = nn.Parameter(torch.randn(1, 4, channels*2, 1, 1)*.02)

    def forward(self, features):
        b, lights, c, h, w = features.shape
        if lights != 4:
            raise ValueError('Patent fusion requires four ordered light conditions')
        common = self.common(features.mean(1))
        repeated = common[:, None].expand_as(features)
        delta = torch.cat((features, features-repeated), 2)
        difference = self.difference(delta.reshape(b*lights, 2*c, h, w)).reshape(b, lights, c, h, w)
        joint = torch.cat((features, difference), 2)+self.light_embedding
        joint = joint.reshape(b*lights, 2*c, h, w)
        depth = c//self.heads
        v = self.value(joint).reshape(b, lights, self.heads, depth, h, w)
        # Attention is over the four lights, NEVER over all H*W pixels.
        q = self.query(common).reshape(b, self.heads, depth, h, w)
        k = self.key(joint).reshape(b, lights, self.heads, depth, h, w)
        scores = (q[:, None]*k).sum(3)/math.sqrt(depth)
        weights = scores.softmax(1)
        selected = (weights[:, :, :, None]*v).sum(1).reshape(b, c, h, w)
        fused = common+self.output(selected)
        guide = self.guide((weights.mean(2)[:, :, None]*difference).sum(1))
        return fused, guide, weights
