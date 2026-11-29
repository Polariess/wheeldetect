import json
import hashlib
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from . import LABELS
from .data import TileDataset, collate
from .evaluation import evaluate
from .inference import predict_manifest, select_device
from .loss import detection_loss
from .annotations import write_json, validate_capture
from models import build_model


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_data(train_manifest, val_manifest):
    if not train_manifest['groups'] or not val_manifest['groups']:
        raise ValueError('Training and validation groups cannot be empty')
    if not any(g['targets'] for g in train_manifest['groups']):
        raise ValueError('训练集没有缺陷标注，无法训练当前有监督检测模型')
    if not any(g['targets'] for g in val_manifest['groups']):
        raise ValueError('验证集没有缺陷标注，无法用AP选择best.pt，请调整实物划分')
    tw = {g['wheel_id'] for g in train_manifest['groups']}
    vw = {g['wheel_id'] for g in val_manifest['groups']}
    if tw & vw:
        raise ValueError(f'Physical-wheel leakage between train and val: {tw & vw}')
    for manifest in (train_manifest, val_manifest):
        if manifest.get('audit_ok') is False:
            raise ValueError('Manifest has audit errors; fix data and rerun audit first')
        if manifest['labels'] != LABELS:
            raise ValueError('Label order mismatch')
        validate_capture(manifest['groups'], manifest['data_root'])


def train(config, train_manifest, val_manifest, output, device='auto', resume=None):
    validate_data(train_manifest, val_manifest)
    if config['training']['epochs'] < 1 or config['training'].get('val_every', 5) < 1:
        raise ValueError('epochs和val_every必须至少为1')
    device = select_device(device)
    seed = config.get('seed', 42)
    seed_all(seed)
    fingerprints = {key: hashlib.sha256(json.dumps({'labels': m['labels'], 'groups': m['groups']},
                    sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
                    for key, m in [('train', train_manifest), ('val', val_manifest)]}
    model = build_model(config['model']).to(device)
    if model.classes != len(LABELS):
        raise ValueError('This dataset requires exactly six classes')
    tile = config['tiling']
    if tile['tile_size'] % max(model.strides):
        raise ValueError(f'tile_size must be divisible by {max(model.strides)} for {model.architecture}')
    ds = TileDataset(train_manifest, mode=model.mode, augment=True, seed=seed,
                     negative_keep=config['training'].get('negative_keep', 1), **tile)
    if not len(ds):
        raise ValueError('Training dataset contains no tiles')
    cfg = config['training']
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=cfg.get('workers', 0),
                        collate_fn=collate, pin_memory=device.type == 'cuda', worker_init_fn=seed_worker,
                        generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', .01))
    epochs = cfg['epochs']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: .1+.9*(1+math.cos(math.pi*e/max(epochs, 1)))/2)
    amp = cfg.get('amp', True) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start_epoch, best = 0, -1.0
    if resume:
        checkpoint = torch.load(resume, map_location='cpu', weights_only=True)
        if checkpoint['model_settings'] != model.settings or checkpoint['labels'] != LABELS:
            raise ValueError('Resume checkpoint architecture/labels differ')
        if checkpoint['config'] != config:
            raise ValueError('Resume requires the original config, including epoch count')
        if checkpoint.get('data_fingerprints') != fingerprints:
            raise ValueError('Resume dataset/labels differ from the checkpoint dataset')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch, best = checkpoint['epoch']+1, checkpoint['best_map']
    out = Path(output)
    if not resume and out.exists() and any(out.iterdir()):
        raise ValueError('训练输出目录非空；请使用新目录，或用--resume明确续训，避免覆盖结果')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'config.json', config)
    print(f'模型 {model.architecture}，训练切片 {len(ds)}，参数 {sum(p.numel() for p in model.parameters()):,}', flush=True)
    for epoch in range(start_epoch, epochs):
        model.train()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        sums, batches, missed = {}, 0, 0
        begin = time.perf_counter()
        for images, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                prediction = model(images.to(device, non_blocking=True))
            # Geometry and loss deliberately stay float32, outside autocast.
            loss = detection_loss(prediction, targets)
            if not torch.isfinite(loss['total']):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch+1}')
            scaler.scale(loss['total']).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('clip_grad', 10.0))
            scaler.step(optimizer)
            scaler.update()
            for key in ('total', 'cls', 'box', 'aux', 'angle'):
                sums[key] = sums.get(key, 0)+float(loss[key].detach())
            missed += loss['unassigned_gt']
            batches += 1
        scheduler.step()
        record = {'epoch': epoch+1, 'loss': {k: v/batches for k, v in sums.items()},
                  'unassigned_gt': missed, 'lr': optimizer.param_groups[0]['lr'],
                  'train_seconds': time.perf_counter()-begin, 'optimizer_steps': batches,
                  'samples': len(ds), 'raw_light_exposures': len(ds)*(4 if model.mode == 'fusion' else 1)}
        if device.type == 'cuda':
            record['peak_allocated_vram_mb'] = torch.cuda.max_memory_allocated(device)/1024**2
        improved = False
        if (epoch+1) % cfg.get('val_every', 5) == 0 or epoch+1 == epochs:
            settings = dict(config['inference'], **{k: tile[k] for k in ('tile_size', 'overlap')})
            preds, timing = predict_manifest(model, val_manifest, settings)
            metrics = evaluate(val_manifest['groups'], preds, settings.get('operating_threshold', .25), .5)
            record['validation'] = metrics
            record['validation_timing'] = timing
            current = metrics['map_at_iou']
            if current is None:
                raise ValueError('Validation contains no GT; cannot choose a best detection model')
            improved = current > best
            if improved:
                best = current
        state = {'checkpoint_version': 2, 'model': model.state_dict(), 'model_settings': model.settings, 'labels': LABELS,
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'scaler': scaler.state_dict(), 'epoch': epoch, 'best_map': best, 'config': config,
                 'torch_version': str(torch.__version__), 'data_fingerprints': fingerprints}
        # Atomic replace protects the previous checkpoint if a write is interrupted.
        torch.save(state, out/'last.tmp')
        (out/'last.tmp').replace(out/'last.pt')
        if improved:
            torch.save(state, out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        with (out/'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
        print(json.dumps({'epoch': epoch+1, 'loss': record['loss']['total'], 'best_val_map50': best,
                          'unassigned_gt': missed}, ensure_ascii=False), flush=True)
    return model
