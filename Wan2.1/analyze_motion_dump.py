"""Offline comparison of motion metrics from --motion_dump_dir data.

Loads the per-step (diff, base) maps saved by sencache.py and evaluates
candidate motion levels, so the aggregate and motion_ref can be chosen on
measured data instead of guessed.

Usage:
    python analyze_motion_dump.py <dump_dir> [--late-progress 0.3]
"""

import argparse
import glob
import os
import re

import torch


def load_video(dump_dir):
    """Group dumps by video tag -> list of dicts sorted by step."""
    videos = {}
    for path in sorted(glob.glob(os.path.join(dump_dir, '*.pt'))):
        name = os.path.basename(path)
        m = re.match(r'^(.*)_step(\d+)\.pt$', name)
        if not m:
            continue
        tag = m.group(1)
        data = torch.load(path, map_location='cpu', weights_only=False)
        videos.setdefault(tag, []).append(data)
    for tag in videos:
        videos[tag].sort(key=lambda d: d['step'])
    return videos


def metrics_from_maps(diff, base):
    """Candidate scalar metrics for one step's diff/base maps."""
    eps = 1e-8
    rel = diff / (base + eps)                 # per-position relative map
    flat = rel.flatten()
    out = {
        'pos_mean': flat.mean().item(),
        'pos_p90': torch.quantile(flat, 0.90).item(),
        'pos_p95': torch.quantile(flat, 0.95).item(),
        # global normalization: frame-level diff magnitude over frame-level base
        'glob_mean': (diff.mean() / (base.mean() + eps)).item(),
        'glob_p90': (diff.flatten().quantile(0.90) /
                     (base.mean() + eps)).item(),
        'glob_p95': (diff.flatten().quantile(0.95) /
                     (base.mean() + eps)).item(),
    }
    # top-1% mean of the absolute diff map, normalized globally
    k = max(1, int(0.01 * flat.numel()))
    topk = torch.topk(diff.flatten(), k).values.mean()
    out['glob_top1'] = (topk / (base.mean() + eps)).item()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dump_dir')
    parser.add_argument('--late-progress', type=float, default=0.0,
                        help='Only use samples with progress >= this value.')
    args = parser.parse_args()

    videos = load_video(args.dump_dir)
    if not videos:
        raise SystemExit(f'no dumps found in {args.dump_dir}')

    keys = None
    summary = {}
    for tag, samples in videos.items():
        samples = [s for s in samples if s.get('progress', 0.0) >= args.late_progress]
        if not samples:
            continue
        per_step = [metrics_from_maps(s['diff'], s['base']) for s in samples]
        keys = keys or list(per_step[0].keys())
        summary[tag] = {
            k: sum(p[k] for p in per_step) / len(per_step) for k in keys
        }

    order = sorted(summary, key=lambda t: t)
    width = max(len(t) for t in order)
    header = 'video'.ljust(width) + ''.join(f'{k:>12}' for k in keys)
    print(header)
    for tag in order:
        row = tag.ljust(width)
        row += ''.join(f"{summary[tag][k]:>12.4f}" for k in keys)
        print(row)

    print('\nranking per metric (high -> low):')
    for k in keys:
        ranked = sorted(summary, key=lambda t: summary[t][k], reverse=True)
        print(f'{k:>10}: ' + ' > '.join(t[:4] for t in ranked))


if __name__ == '__main__':
    main()
