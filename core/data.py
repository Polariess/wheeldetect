"""原分辨率切片、同步增强、图像缓存和训练Dataset。"""
from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from .geometry import aabb, canonical
from .images import read_bmp


@dataclass(frozen=True)
class Tile:
    x: int
    y: int
    size: int
    valid_width: int
    valid_height: int
    core: tuple  # original-image bounds; half-open ownership region


def starts(length, size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError('Require tile_size > overlap >= 0')
    if length <= size:
        return [0]
    result = list(range(0, length-size+1, size-overlap))
    if result[-1] != length-size:
        result.append(length-size)
    return result


def make_tiles(width, height, size=1024, overlap=256):
    xs, ys = starts(width, size, overlap), starts(height, size, overlap)
    def bounds(points, length):
        return [0.0]+[(a+size+b)/2 for a, b in zip(points, points[1:])]+[float(length)]
    xb, yb = bounds(xs, width), bounds(ys, height)
    return [Tile(x, y, size, min(size, width-x), min(size, height-y),
                 (xb[i], yb[j], xb[i+1], yb[j+1]))
            for j, y in enumerate(ys) for i, x in enumerate(xs)]


def owns(tile, box):
    x0, y0, x1, y1 = tile.core
    return x0 <= box[0] < x1 and y0 <= box[1] < y1


def _fully_inside(bounds, tile):
    xmin, ymin, xmax, ymax = bounds
    # Padding is not image content and cannot make an annotation complete.
    return (xmin >= tile.x and xmax <= tile.x+tile.valid_width
            and ymin >= tile.y and ymax <= tile.y+tile.valid_height)


def validate_target_coverage(group, tiles, mode):
    """Audit original boxes as well as the actual fusion supervision, before training."""
    sources = [(f'light_{light}', rows) for light, rows in group['per_light'].items()]
    if mode == 'fusion':
        sources.append(('merged_targets', group['targets']))
    paths = {str(r['light']): r['path'] for r in group['images']}
    uncovered = []
    for source, rows in sources:
        for index, target in enumerate(rows):
            bounds = aabb(target['box'])
            if any(_fully_inside(bounds, tile) for tile in tiles):
                continue
            uncovered.append({'source': source, 'image': paths.get(source.removeprefix('light_')),
                              'annotation_index': target.get('annotation_index', index),
                              'label': target['label'], 'box': target['box'], 'bounds_xyxy': bounds})
    if uncovered:
        raise ValueError('切片覆盖检查失败：以下标注在所有固定切片中均未完整保留，'
                         '不能作为完整框正样本训练。请核对标注与切片大小/重叠；不会自动补窗。\n'
                         +json.dumps({'group': group['id'], 'image_size': [group['width'], group['height']],
                                      'uncovered_targets': uncovered}, ensure_ascii=False, indent=2))


def crop_targets(targets, tile):
    kept, ignored = [], []
    for t in targets:
        box = t['box']
        bounds = aabb(box)
        xmin, ymin, xmax, ymax = bounds
        if xmax < tile.x or xmin >= tile.x+tile.valid_width or ymax < tile.y or ymin >= tile.y+tile.valid_height:
            continue
        local = [box[0]-tile.x, box[1]-tile.y, *box[2:]]
        # A cut defect is never silently converted into a background negative.
        if _fully_inside(bounds, tile):
            kept.append(dict(t, box=local))
        else:
            ignored.append(local)
    return kept, ignored


class ImageCache:
    def __init__(self, max_images=4):
        if not isinstance(max_images, int) or max_images < 0:
            raise ValueError('cache_images must be a nonnegative integer')
        self.max_images = max_images
        self.cache = OrderedDict()

    def get(self, path):
        key = str(path)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        value = read_bmp(path)
        if self.max_images:
            self.cache[key] = value
            while len(self.cache) > self.max_images:
                self.cache.popitem(last=False)
        return value


def load_tile(root, group, tile, lights, cache):
    patches = []
    for light in lights:
        record = next(r for r in group['images'] if r['light'] == light)
        image = cache.get(Path(root)/record['path'])
        if image.shape != (group['height'], group['width']):
            raise ValueError(f"{record['path']}: unexpected dimensions {image.shape}")
        patch = np.zeros((tile.size, tile.size), dtype=np.uint8)
        patch[:tile.valid_height, :tile.valid_width] = image[tile.y:tile.y+tile.valid_height, tile.x:tile.x+tile.valid_width]
        patches.append(patch)
    # [lights, one grayscale channel, H, W]
    return np.stack(patches)[:, None].astype(np.float32)/255.0


def transform_box(box, size, flip, rotations):
    x, y, w, h, a = box
    if flip:
        x, a = size-x, -a
    for _ in range(rotations):
        x, y, a = size-y, x, a+90
    return canonical([x, y, w, h, a])


class TileDataset(Dataset):
    def __init__(self, manifest, mode='fusion', tile_size=1024, overlap=256,
                 augment=False, cache_images=4, negative_keep=1.0, seed=42):
        if mode not in ('fusion', 'single'):
            raise ValueError('mode must be fusion or single')
        if tile_size % 16:
            raise ValueError('tile_size must be divisible by 16')
        if not 0 < negative_keep <= 1:
            raise ValueError('negative_keep must be in (0, 1]')
        self.manifest, self.mode, self.augment = manifest, mode, augment
        self.cache, self.index = ImageCache(cache_images), []
        rng = random.Random(seed)
        for gi, g in enumerate(manifest['groups']):
            tiles = make_tiles(g['width'], g['height'], tile_size, overlap)
            validate_target_coverage(g, tiles, mode)
            for tile in tiles:
                for light in ([None] if mode == 'fusion' else range(1, 5)):
                    targets = g['targets'] if light is None else g['per_light'][str(light)]
                    kept, ignored = crop_targets(targets, tile)
                    if kept or ignored or rng.random() <= negative_keep:
                        self.index.append((gi, tile, light, kept, ignored))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        gi, tile, light, targets, ignored = self.index[i]
        g = self.manifest['groups'][gi]
        x = load_tile(self.manifest['data_root'], g, tile,
                      [1, 2, 3, 4] if light is None else [light], self.cache)
        boxes = [t['box'][:] for t in targets]
        ignored = [b[:] for b in ignored]
        valid = np.zeros((tile.size, tile.size), dtype=bool)
        valid[:tile.valid_height, :tile.valid_width] = True
        if self.augment:
            flip, rotations = random.random() < .5, random.randrange(4)
            if flip:
                x, valid = x[..., ::-1], valid[:, ::-1]
            x = np.rot90(x, -rotations, axes=(-2, -1))
            valid = np.rot90(valid, -rotations)
            boxes = [transform_box(b, tile.size, flip, rotations) for b in boxes]
            ignored = [transform_box(b, tile.size, flip, rotations) for b in ignored]
            # Small independent gain changes; no per-image min/max normalization.
            gains = np.array([random.uniform(.9, 1.1) for _ in range(x.shape[0])], dtype=np.float32)
            x = np.clip(x*gains[:, None, None, None], 0, 1)
        return torch.from_numpy(x.copy()), {
            'boxes': torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5),
            'labels': torch.tensor([t['label'] for t in targets], dtype=torch.long),
            'ignore_boxes': torch.tensor(ignored, dtype=torch.float32).reshape(-1, 5),
            'valid_mask': torch.from_numpy(valid.copy()), 'group_id': g['id'],
        }


def collate(batch):
    xs, targets = zip(*batch)
    return torch.stack(xs), list(targets)
