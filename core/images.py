"""BMP存储格式兼容：只做无损灰度提取，不改变尺寸，不静默丢弃颜色。"""
from pathlib import Path
import numpy as np
from PIL import Image


def read_bmp(path):
    """Return H×W uint8 pixels, independent of BMP byte length, padding or orientation.

    L/1 and grayscale palettes are accepted. RGB storage is accepted only when
    every decoded pixel has R=G=B. Genuine color requires a deliberate model/data
    decision, so it is rejected rather than silently projected to one channel.
    """
    path = Path(path)
    image = None
    try:
        image = Image.open(path)
        if image.format != 'BMP':
            raise ValueError(f'{path}: 扩展名虽为BMP，实际格式为{image.format}')
        image.load()  # Full decode detects truncation; header-only verify is insufficient.
        if image.mode == 'L':
            return np.array(image, dtype=np.uint8)
        if image.mode == '1':
            return np.array(image.convert('L'), dtype=np.uint8)
        if image.mode not in ('P', 'RGB', 'RGBA'):
            raise ValueError(f'{path}: 暂不支持{image.mode}，需先确定原始位深及映射方式，不能直接截断到8位')
        if image.mode == 'RGBA' and image.getchannel('A').getextrema() != (255, 255):
            raise ValueError(f'{path}: 含有效透明度，当前相机灰度输入不能自动忽略alpha')
        source = image if image.mode == 'RGB' else image.convert('RGB')
        rgb = np.asarray(source, dtype=np.uint8)
        if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
            raise ValueError(f'{path}: 检测到真实彩色像素(R/G/B不一致)。当前模型是单通道，须明确颜色处理方案，不能静默转灰')
        return rgb[..., 0].copy()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f'{path}: BMP像素解码失败，可能文件损坏或截断：{exc}') from exc
    finally:
        if image is not None:
            image.close()  # Close BMP memory maps too, including on validation failures.
