"""Train or evaluate a paper model with the mask-aware forecasting protocol."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_prep.pdformer_dataset import load_features
from data_prep.traffic_state_datatset import Protocol, load_series, normalize
from data_prep.traffic_state_point_dataset import Windows
from models.PDFormer_EDA import PDFormer
from models.graph_wavenet import PaperGraphWaveNet
from models.stid import PaperSTID
from scripts.evaluate_and_decompose import mask_digest, score


ROOT = Path(__file__).resolve().parents[1]


def array_sha256(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def check_targets(protocol, flow, mask, scaler, expected):
    for split, row in expected.items():
        origin = protocol.origins(split)
        indices = origin[:, None] + np.arange(12)
        m = mask[indices]
        raw = flow[indices]
        zeros = (m & (raw == 0)).sum()
        mean, std = scaler['train_mean'], scaler['train_std']
        truth = normalize(raw, m, mean, std) * std + mean
        if (m.sum() != row['count'] or zeros != row['observed_zeros'] or
                array_sha256(m) != row['mask_sha256'] or array_sha256(truth) != row['truth_sha256']):
            raise ValueError(f'{protocol.task} {split}: target fingerprint does not match the paper')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def optimizer_for(model, config):
    cls = {'AdamW': torch.optim.AdamW, 'Adam': torch.optim.Adam}[config['optimizer']]
    opt = cls(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'],
              betas=tuple(config['betas']), eps=config['epsilon'])
    schedule = config['lr_scheduler']
    if schedule == 'MultiStepLR':
        return opt, torch.optim.lr_scheduler.MultiStepLR(opt, config['milestones'], config['gamma'])
    if schedule == 'cosine':
        # The archived LibCity schedule interprets ticks as completed epochs.
        warmup, maximum = config['warmup_epochs'], config['max_epochs']
        low, high = config['min_learning_rate'], config['learning_rate']
        first = config['warmup_initial_lr']

        def cosine(epoch):
            if epoch < warmup:
                return (first + epoch * (high - first) / warmup) / high
            cycle, within = divmod(epoch, maximum)
            rate = low + .5 * (high - low) * (1 + math.cos(math.pi * within / maximum))
            return rate * config['cosine_cycle_decay']**cycle / high

        return opt, torch.optim.lr_scheduler.LambdaLR(opt, cosine)
    return opt, None


def make_model(config, data_dir, features, device):
    family = config['family']
    if family == 'pdformer_eda':
        graph = load_features(features)
        model = PDFormer({**config['model_args'], 'device': device}, graph)
        lap = torch.as_tensor(graph['lap_mx'], dtype=torch.float32, device=device)
    elif family == 'stid':
        model, lap = PaperSTID(**config['model_args']), None
    else:
        adjacency_path = Path(features or data_dir) / 'adj_mx.npy'
        adjacency = np.load(adjacency_path, allow_pickle=False)
        args = dict(config['model_args'], input_window=12, output_window=12, device=device)
        model = PaperGraphWaveNet(args, dict(adj_mx=adjacency, num_nodes=config['nodes'],
                                            feature_dim=9, output_dim=1))
        lap = None
    return model.to(device), lap


def batch_to(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


def predict(model, batch, lap, device):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        return model(batch, lap).float()


@torch.no_grad()
def validate(model, loader, lap, device, std):
    model.eval()
    count, absolute = 0, 0.
    for values in loader:
        batch = batch_to(values, device)
        residual = (predict(model, batch, lap, device) - batch['y']) * std
        observed = residual[batch['y_mask']]
        count += observed.numel()
        absolute += observed.abs().sum().item()
    return absolute / count


@torch.no_grad()
def forecasts(model, loader, lap, device, scaler):
    model.eval()
    items = []
    mean, std = scaler['train_mean'], scaler['train_std']
    for values in loader:
        batch = batch_to(values, device)
        point = predict(model, batch, lap, device)
        items.append(((point * std + mean).cpu().numpy(), (batch['y'] * std + mean).cpu().numpy(),
                      batch['y_mask'].cpu().numpy()))
    return tuple(np.concatenate(group) for group in zip(*items))


def read_checkpoint(path, model):
    # Apply only to paper checkpoints from a trusted source.
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(checkpoint, (tuple, list)):
        state = checkpoint[0]
    elif 'model_state_dict' in checkpoint:
        state = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state = checkpoint['model']
    else:
        state = checkpoint
    model.load_state_dict(state, strict=True)


def train(model, config, datasets, orders, lap, device, scaler, output):
    batch_size = config['batch_size']
    opt, schedule = optimizer_for(model, config)
    valid_loader = DataLoader(datasets['valid'], batch_size=batch_size)
    best, best_epoch = math.inf, -1
    checkpoint = output / 'best.pth'
    history = []
    for epoch in range(config['max_epochs']):
        model.train()
        order = orders[epoch].tolist() if orders is not None else None
        loader = DataLoader(datasets['train'], batch_size=batch_size, sampler=order, shuffle=order is None,
                            drop_last=False)
        loss_sum, updates = 0., 0
        for values in loader:
            batch = batch_to(values, device)
            opt.zero_grad(set_to_none=True)
            error = (predict(model, batch, lap, device) - batch['y']) * scaler['train_std']
            selected = error[batch['y_mask']]
            if selected.numel() == 0:
                continue
            absolute = selected.abs()
            delta = config['huber_delta']
            loss = torch.where(absolute <= delta, .5 * selected.square(),
                               delta * (absolute - .5 * delta)).mean()
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite observed training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
            opt.step()
            loss_sum += loss.item()
            updates += 1
        mae = validate(model, valid_loader, lap, device, scaler['train_std'])
        if not np.isfinite(mae):
            raise ArithmeticError('Nonfinite validation MAE')
        report = dict(epoch=epoch, train_huber=loss_sum / updates, valid_mae=mae,
                      learning_rate=opt.param_groups[0]['lr'], optimizer_updates=updates)
        history.append(report)
        print(json.dumps(report), flush=True)
        if mae < best:
            best, best_epoch = mae, epoch
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'valid_mae': mae}, checkpoint)
        if schedule is not None:
            schedule.step()
        if config['patience'] is not None and epoch - best_epoch >= config['patience']:
            break
    read_checkpoint(checkpoint, model)
    return best_epoch, best, history


def verify_assets(config, data, features, ref, scaler, exact):
    task = config['task']
    if config['nodes'] != ref['nodes'] or config['sampling_seconds'] != ref['sampling_seconds']:
        raise ValueError('Configuration does not match the task')
    if hashlib.sha256((data/'station_ids.csv').read_bytes()).hexdigest() != ref['station_axis_sha256']:
        raise ValueError('Wrong station axis or serialization. Use build_station_axis.')
    for key in ('train_mean','train_std'):
        if not math.isclose(scaler[key], ref['scaler'][key], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f'Scaler mismatch: {task} {key}')
    if exact and features is None:
        raise ValueError('--exact-assets requires --features-dir')
    for name,sha in ref['frozen_arrays_sha256'].items():
        if name.startswith(('station_flow_', 'observation_mask')):
            base = data
        elif features is not None:
            if not exact and config['family'] != 'pdformer_eda' and name != 'adj_mx.npy':
                continue
            base = features
        elif name=='adj_mx.npy' and config['family']=='graph_wavenet' and (data/name).exists():
            base = data
        else:
            continue
        path = base / name
        with path.open('rb') as f:
            digest=hashlib.sha256()
            for block in iter(lambda: f.read(1<<20), b''):
                digest.update(block)
        if digest.hexdigest()!=sha:
            if exact or name != 'lap_mx.npy':
                raise ValueError(f'Frozen asset mismatch: {task} {name}')
            from data_prep.build_graph_and_lappe import normalized_laplacian
            basis = np.load(path,allow_pickle=False).astype(np.float64)
            adj = np.load(base/'adj_mx.npy',allow_pickle=False)
            if (basis.shape!=(config['nodes'],8) or not np.isfinite(basis).all() or
                    np.linalg.norm(normalized_laplacian(adj)@basis)>1e-5 or
                    np.linalg.norm(basis.T@basis-np.eye(8))>1e-5):
                raise ValueError('Invalid rebuilt LapPE subspace')
            print(f'REBUILT input with a different file fingerprint: {task} {name}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--features-dir', type=Path)
    p.add_argument('--orders', type=Path, help='Frozen epoch permutation matrix')
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', type=Path, help='Evaluate a trusted local checkpoint')
    p.add_argument('--check-inputs', action='store_true')
    p.add_argument('--exact-assets', action='store_true', help='Require all frozen feature file hashes')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    protocol = Protocol(config['task'])
    canonical = ROOT/'configs'/config['family']/args.config.name
    if not canonical.is_file() or json.loads(canonical.read_text()) != config:
        p.error('Use a matching paper config from configs/. Run scripts.verify_release to check file integrity.')
    scaler = json.loads((args.data_dir / 'scaler.json').read_text())
    flow, mask = load_series(args.data_dir, protocol)
    reference = json.loads((ROOT / 'configs/task_protocol.json').read_text())[protocol.task]
    verify_assets(config, args.data_dir, args.features_dir, reference, scaler, args.exact_assets)
    check_targets(protocol, flow, mask, scaler, reference['splits'])
    print(f'{protocol.task}: train, validation and test fingerprints verified', flush=True)
    if args.check_inputs:
        if args.features_dir is None:
            print('Series and targets checked. Provide --features-dir and --exact-assets to check every graph asset.')
        return
    if args.output is None:
        p.error('--output is required for training or checkpoint evaluation')
    if config['family'] == 'pdformer_eda' and args.features_dir is None:
        p.error('--features-dir is required for PDFormer and EDA')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('The training protocol requires a CUDA GPU with BF16 support')
    set_seed(config['seed'])
    model, lap = make_model(config, args.data_dir, args.features_dir, device)
    datasets = {s: Windows(protocol, s, flow, mask, scaler) for s in ('train', 'valid', 'test')}
    orders = None
    if args.orders and (args.checkpoint or config['order_policy']=='seeded_loader_shuffle'):
        p.error('An order file is only applicable to training with a frozen permutation policy')
    if args.checkpoint is None and config['order_policy'] != 'seeded_loader_shuffle':
        from scripts.generate_epoch_orders import orders_for
        family = 'pdformer' if config['family']=='pdformer_eda' else 'baseline'
        expected = orders_for(protocol,config['seed'],family)
        orders = np.load(args.orders, allow_pickle=False) if args.orders else expected
        n = config['max_epochs']
        if not np.array_equal(orders[:n],expected[:n]):
            raise ValueError('Order file disagrees with the task, seed or model family')
        if (orders.ndim != 2 or orders.shape[0] < config['max_epochs'] or
                not np.issubdtype(orders.dtype, np.integer) or
                not np.all(np.sort(orders, axis=1) == np.arange(len(datasets['train'])))):
            raise ValueError('The epoch order asset must contain one full permutation per epoch')
    args.output.mkdir(parents=True, exist_ok=False)
    if args.checkpoint:
        read_checkpoint(args.checkpoint, model)
        epoch, valid, history = None, None, []
    else:
        epoch, valid, history = train(model, config, datasets, orders, lap, device, scaler, args.output)
    loader = DataLoader(datasets['test'], batch_size=config['batch_size'])
    pred, truth, target_mask = forecasts(model, loader, lap, device, scaler)
    if mask_digest(truth) != reference['splits']['test']['truth_sha256']:
        raise ValueError('Test ground truth differs from the paper')
    if mask_digest(target_mask) != reference['splits']['test']['mask_sha256']:
        raise ValueError('Test output mask differs from the paper target mask')
    by_step = [dict(horizon=h + 1, count=int(target_mask[:, h].sum()),
                    mae=mae, rmse=rmse) for h in range(12)
               for mae, rmse in [score(pred[:, h] - truth[:, h], target_mask[:, h])]]
    mae, rmse = score(pred - truth, target_mask)
    np.savez_compressed(args.output / 'test_predictions.npz', prediction=pred, truth=truth, mask=target_mask)
    result = dict(task=protocol.task, family=config['family'], seed=config['seed'], arm=config.get('arm'), best_epoch=epoch,
                  best_valid_mae=valid, test_mae=mae, test_rmse=rmse, per_horizon=by_step,
                  parameter_count=sum(p.numel() for p in model.parameters()), training=history)
    result['config_sha256']=hashlib.sha256(args.config.read_bytes()).hexdigest()
    if lap is not None:
        lap_hash=hashlib.sha256((args.features_dir/'lap_mx.npy').read_bytes()).hexdigest()
        result.update(lap_sha256=lap_hash, frozen_lap=lap_hash==reference['frozen_arrays_sha256']['lap_mx.npy'])
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Test MAE {mae:.6f} | Test RMSE {rmse:.6f}', flush=True)


if __name__ == '__main__':
    main()
