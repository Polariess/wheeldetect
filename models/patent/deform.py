"""Difference-guided DCNv2 using the actual torchvision sampling operator."""
import math
from functools import lru_cache
import torch
from torch import nn
import torch.nn.functional as F
from ..common import Conv


@lru_cache(maxsize=1)
def native_operator():
    try:
        from torchvision.ops import deform_conv2d
        from torchvision.extension import _assert_has_ops
        _assert_has_ops()
    except (ImportError, RuntimeError, AttributeError, OSError) as exc:
        raise RuntimeError('专利模型需要与 PyTorch 匹配的 torchvision，且必须包含可用的 DCNv2 算子。') from exc
    return deform_conv2d


class ModulatedDeformConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        native_operator()
        self.weight = nn.Parameter(torch.empty(channels, channels, 3, 3))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x, offsets, mask):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return native_operator()(x.float(), offsets.float(), self.weight.float(), self.bias.float(),
                                     stride=(1, 1), padding=(1, 1), mask=mask.float())


class DifferenceGuidedEnhancement(nn.Module):
    def __init__(self, channels, guide_channels):
        super().__init__()
        self.guide_projection = Conv(guide_channels, channels, 1)
        self.predictor = nn.Sequential(Conv(channels*2, channels, 3), nn.Conv2d(channels, 27, 3, 1, 1))
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        self.deform = ModulatedDeformConv(channels)
        self.norm = nn.GroupNorm(math.gcd(8, channels), channels)
        self.activation = nn.SiLU()

    def forward(self, feature, guide, return_sampling=False):
        guide = F.interpolate(guide, size=feature.shape[-2:], mode='bilinear', align_corners=False)
        mapped = self.guide_projection(guide)
        sampling = self.predictor(torch.cat((feature, mapped), 1))
        offsets, mask = sampling[:, :18], sampling[:, 18:].sigmoid()
        result = self.activation(feature+self.norm(self.deform(feature, offsets, mask)))
        return (result, offsets, mask) if return_sampling else result
