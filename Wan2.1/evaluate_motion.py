"""Evaluate one or more SenCache output directories against a dense reference.

Pairs videos across directories by the leading prompt index, so it works with
runs that only cover a subset of prompts.

Usage:
    python evaluate_motion.py \
        --ref   ../outputs/dense_smoke \
        --run   sencache=../outputs/sencache_smoke \
        --run   motion=../outputs/motion_ramp \
        --indices 5,6,7,8,9,10 \
        --static 5,6,7 --motion 8,9,10 \
        --stats sencache=../outputs/sencache_smoke/rank_0_sencache_stats_sub.txt \
        --stats motion=../outputs/motion_ramp/rank_0_sencache_stats_sub.txt
"""

import argparse
import glob
import os
import re

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64))
    cap.release()
    return frames


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    sigma = 1.5
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    mu_aa, mu_bb, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sig_aa = gaussian_filter(a * a, sigma) - mu_aa
    sig_bb = gaussian_filter(b * b, sigma) - mu_bb
    sig_ab = gaussian_filter(a * b, sigma) - mu_ab
    num = (2 * mu_ab + c1) * (2 * sig_ab + c2)
    den = (mu_aa + mu_bb + c1) * (sig_aa + sig_bb + c2)
    return float(np.mean(num / den))


def collect(directory):
    out = {}
    for p in sorted(glob.glob(os.path.join(directory, "*.mp4"))):
        m = re.match(r"^(\d+)_", os.path.basename(p))
        if m:
            out[int(m.group(1))] = p
    return out


def parse_skips(path):
    """Return {index: skipped_calls} the way the run wrote them, or {}."""
    if not path or not os.path.exists(path):
        return {}
    with open(path) as fh:
        for line in fh:
            if "Per-video skip counts" in line:
                body = line.split(":", 1)[1].strip().strip("[]")
                return [int(x) for x in body.split(",") if x.strip()]
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--run", action="append", required=True,
                    metavar="NAME=DIR", help="repeatable")
    ap.add_argument("--indices", type=str, default=None,
                    help="Comma-separated prompt indices to evaluate.")
    ap.add_argument("--static", type=str, default=None,
                    help="Comma-separated indices of the static class.")
    ap.add_argument("--motion", type=str, default=None,
                    help="Comma-separated indices of the motion class.")
    ap.add_argument("--stats", action="append", default=[],
                    metavar="NAME=PATH", help="stats file for skip counts")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs.append((name, collect(path)))
    ref = collect(args.ref)

    stats = {}
    for spec in args.stats:
        name, path = spec.split("=", 1)
        stats[name] = parse_skips(path)

    if args.indices:
        wanted = [int(x) for x in args.indices.split(",")]
    else:
        wanted = sorted(ref)
    # keep only indices present everywhere
    for _, files in runs:
        wanted = [i for i in wanted if i in files]
    wanted = [i for i in wanted if i in ref]
    if not wanted:
        raise SystemExit("no overlapping videos")

    static_set = {int(x) for x in args.static.split(",")} if args.static else set()
    motion_set = {int(x) for x in args.motion.split(",")} if args.motion else set()

    def cls_of(i):
        if i in motion_set:
            return "motion"
        if i in static_set:
            return "static"
        return "?"

    name_w = max(len(n) for n, _ in runs) + 10
    header = f"{'idx':<5}{'class':<8}" + "".join(
        f"{n + ' PSNR':>{name_w}}{n + ' SSIM':>{name_w}}" for n, _ in runs)
    print(header)

    per = {n: {"psnr": [], "ssim": []} for n, _ in runs}
    per_cls = {n: {"static": [[], []], "motion": [[], []]} for n, _ in runs}

    for i in wanted:
        a_all = read_frames(ref[i])
        row = f"{i:<5}{cls_of(i):<8}"
        for name, files in runs:
            b_all = read_frames(files[i])
            n = min(len(a_all), len(b_all))
            p = np.mean([psnr(a_all[k], b_all[k]) for k in range(n)]) if n else float("nan")
            s = np.mean([ssim(a_all[k], b_all[k]) for k in range(n)]) if n else float("nan")
            per[name]["psnr"].append(p)
            per[name]["ssim"].append(s)
            c = cls_of(i)
            if c in per_cls[name]:
                per_cls[name][c][0].append(p)
                per_cls[name][c][1].append(s)
            row += f"{p:>{name_w}.3f}{s:>{name_w}.4f}"
        print(row)

    print("\ngroup means (vs dense reference):")
    for name, _ in runs:
        ps = per[name]["psnr"]
        ss = per[name]["ssim"]
        print(f"  {name:<10} all    PSNR={np.mean(ps):.3f}  SSIM={np.mean(ss):.4f}")
        for c in ("static", "motion"):
            if per_cls[name][c][0]:
                print(f"  {'':<10} {c:<6} PSNR={np.mean(per_cls[name][c][0]):.3f}"
                      f"  SSIM={np.mean(per_cls[name][c][1]):.4f}")

    if stats:
        print("\nskip counts (skipped calls out of 40):")
        for name, _ in runs:
            counts = stats.get(name)
            if not counts:
                continue
            pairs = list(zip(wanted, counts))
            print(f"  {name}: " + ", ".join(f"{i}:{c}" for i, c in pairs))


if __name__ == "__main__":
    main()
