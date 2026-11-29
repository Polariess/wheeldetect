import math
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from . import LABELS
from .data import ImageCache, load_tile
from .geometry import canonical, corners, nms
from .annotations import NAME, validate_capture
from .images import read_bmp
from models import build_model
from .data import make_tiles, owns


def select_device(name='auto'):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)


def load_model(checkpoint, device='auto'):
    device = select_device(device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('labels') != LABELS:
        raise ValueError('Checkpoint label order differs from project labels')
    model = build_model(state['model_settings']).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state


def decode(output, index, score_threshold=.05, topk=300, nms_iou=.3):
    scores = output['logits'][index].float().sigmoid()
    flat = scores.flatten()
    eligible = torch.nonzero(flat >= score_threshold, as_tuple=False).flatten()
    if eligible.numel() > topk:
        eligible = eligible[flat[eligible].topk(topk).indices]
    indices = eligible // scores.shape[-1]
    boxes = output['boxes'][index, indices].detach().cpu().tolist()
    values, labels = flat[eligible].detach().cpu().tolist(), (eligible % scores.shape[-1]).cpu().tolist()
    detections = []
    for box, score, label in zip(boxes, values, labels):
        if not all(math.isfinite(v) for v in box+[score]):
            continue
        box[4] = math.degrees(box[4])
        detections.append({'box': canonical(box), 'score': score, 'label': label})
    return nms(detections, nms_iou, topk)


@torch.inference_mode()
def predict_group(model, root, group, settings, cache=None):
    device = next(model.parameters()).device
    cache = cache or ImageCache(4)
    tiles = make_tiles(group['width'], group['height'], settings['tile_size'], settings['overlap'])
    batch_size = settings.get('batch_size', 2)
    amp = settings.get('amp', True) and device.type == 'cuda'
    jobs = [(tile, None) for tile in tiles] if model.mode == 'fusion' else [(tile, light) for tile in tiles for light in range(1, 5)]
    found = []
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start+batch_size]
        arrays = [load_tile(root, group, tile, [1, 2, 3, 4] if light is None else [light], cache)
                  for tile, light in batch]
        images = torch.from_numpy(np.stack(arrays)).to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            output = model(images)
        for bi, (tile, light) in enumerate(batch):
            predictions = decode(output, bi, settings.get('score_threshold', .05), settings.get('topk', 300), settings.get('nms_iou', .3))
            for pred in predictions:
                box = pred['box'][:]
                box[0], box[1] = box[0]+tile.x, box[1]+tile.y
                if owns(tile, box):
                    found.append(dict(pred, box=box, source_lights=[light] if light else [1, 2, 3, 4]))
    return nms(found, settings.get('nms_iou', .3), settings.get('max_detections', 1000))


def predict_manifest(model, manifest, settings, progress=False):
    validate_capture(manifest['groups'], manifest['data_root'])
    model.eval()
    device = next(model.parameters()).device
    predictions, timings = {}, []
    cache = ImageCache(4)
    for i, group in enumerate(manifest['groups'], 1):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        predictions[group['id']] = predict_group(model, manifest['data_root'], group, settings, cache)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter()-start)
        if progress:
            print(f"[{i}/{len(manifest['groups'])}] {group['id']}: {len(predictions[group['id']])} boxes, {timings[-1]:.3f}s", flush=True)
    return predictions, {'group_seconds': timings, 'total_seconds': sum(timings),
                         'mean_group_seconds': sum(timings)/max(len(timings), 1),
                         'note': 'Includes BMP read/decode, transfer, tiles and CPU rotated NMS; excludes acquisition and output drawing. First group includes warmup.'}


def discover_images(root):
    """Inference accepts image-only wheel folders, without ground-truth JSON."""
    root = Path(root).resolve()
    entries = list(root.iterdir())
    folders = ([root] if any(p.is_file() and (NAME.fullmatch(p.name) or p.name == 'annotations.json') for p in entries)
               else sorted(p for p in entries if p.is_dir()))
    # An empty leaf directory is still a requested wheel, not a successful empty scan.
    folders = folders or [root]
    groups = []
    for folder in folders:
        indexed = {}
        for p in folder.iterdir():
            match = NAME.fullmatch(p.name)
            if p.is_file() and match:
                camera, light, pos = map(int, match.groups())
                if light not in (range(1, 5) if camera == 1 else range(5, 9)):
                    raise ValueError(f'Wrong light number for camera: {p}')
                local = light if camera == 1 else light-4
                lights = indexed.setdefault((camera, pos), {})
                if local in lights:
                    raise ValueError(f'Duplicate light image: {p}')
                lights[local] = p
        for (camera, pos), lights in sorted(indexed.items()):
            records = []
            for light, path in sorted(lights.items()):
                records.append({'light': light, 'source_light': light if camera == 1 else light+4,
                                'path': path.relative_to(root).as_posix()})
            groups.append({'id': f'{folder.name}/{camera}-{pos}', 'wheel_id': folder.name,
                           'camera': camera, 'position': pos, 'images': records, 'targets': []})
    validate_capture(groups, root, wheel_ids=[folder.name for folder in folders])
    for group in groups:
        sizes = set()
        for record in group['images']:
            pixels = read_bmp(root/record['path'])
            sizes.add((pixels.shape[1], pixels.shape[0]))
        if len(sizes) != 1:
            raise ValueError(f"{group['id']}: four light image sizes must match")
        group['width'], group['height'] = sizes.pop()
    return {'version': 1, 'data_root': str(root), 'labels': LABELS, 'groups': groups}


def render_predictions(manifest, predictions, output, threshold=.25):
    out = Path(output)
    for g in manifest['groups']:
        # Draw the SAME group predictions on each light so visibility can be inspected.
        for record in g['images']:
            with Image.open(Path(manifest['data_root'])/record['path']) as im:
                im = im.convert('RGB')
            draw = ImageDraw.Draw(im)
            for pred in predictions[g['id']]:
                if pred['score'] < threshold:
                    continue
                pts = corners(pred['box'])
                draw.line(pts+[pts[0]], fill='#ff4040', width=2)
                draw.text(pts[0], f"{pred['label']} {pred['score']:.2f}", fill='#ff4040')
            path = out/g['id']/f"light-{record['light']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path)
