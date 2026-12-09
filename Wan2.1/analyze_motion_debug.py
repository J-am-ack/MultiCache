"""Summarize [MotionDebug] decision records from a sencache run log.

Usage:
    python analyze_motion_debug.py <log_file>

For each video prints:
  motion level, skipped step count, and the error/threshold distribution,
  so it is obvious whether a video is skipping because the threshold is too
  loose or because the K budget allows it.
"""

import argparse
import re
import statistics
import sys

DECISION_RE = re.compile(
    r"step=\s*(\d+) p=([\d.]+) motion=([\d.]+) err=\s*([-\d.]+) "
    r"thr=\s*([-\d.]+) factor=([\d.]+) K=(\d+) (SKIP|FULL)")
HEADER_RE = re.compile(r"\[MotionDebug\] video=(\S+) decisions=(\d+) skipped=(\d+)")


def parse(path):
    videos = []
    cur = None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = HEADER_RE.search(line)
            if m:
                cur = {"tag": m.group(1), "decisions": [], "skipped_hdr": int(m.group(3))}
                videos.append(cur)
                continue
            m = DECISION_RE.search(line)
            if m and cur is not None:
                cur["decisions"].append({
                    "step": int(m.group(1)),
                    "progress": float(m.group(2)),
                    "motion": float(m.group(3)),
                    "err": float(m.group(4)),
                    "thr": float(m.group(5)),
                    "factor": float(m.group(6)),
                    "K": int(m.group(7)),
                    "skip": m.group(8) == "SKIP",
                })
    return [v for v in videos if v["decisions"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_file")
    args = ap.parse_args()

    videos = parse(args.log_file)
    if not videos:
        sys.exit("no [MotionDebug] records found")

    print(f"{'video':<26}{'motion':>8}{'skip':>6}{'K<3':>5}"
          f"{'err_med':>10}{'err_min':>10}{'thr_med':>10}{'err/thr':>9}")
    for v in videos:
        d = v["decisions"]
        motion = statistics.mean(x["motion"] for x in d)
        skips = sum(x["skip"] for x in d)
        k_lt3 = sum(1 for x in d if x["K"] < 3)
        errs = [x["err"] for x in d]
        thrs = [x["thr"] for x in d]
        ratio = statistics.mean(
            x["err"] / x["thr"] if x["thr"] else float("inf") for x in d)
        print(f"{v['tag']:<26}{motion:>8.4f}{skips:>6}{k_lt3:>5}"
              f"{statistics.median(errs):>10.1f}{min(errs):>10.1f}"
              f"{statistics.median(thrs):>10.1f}{ratio:>9.2f}")

    print("\nper-video decision trace (step: err < thr ? -> SKIP/FULL, K):")
    for v in videos:
        trace = " ".join(
            f"{x['step']}:{'S' if x['skip'] else 'F'}({x['err']:.0f}<{x['thr']:.0f},K{x['K']})"
            for x in v["decisions"])
        print(f"{v['tag']}:\n  {trace}")


if __name__ == "__main__":
    main()
