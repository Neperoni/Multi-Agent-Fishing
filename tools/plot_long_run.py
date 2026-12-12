"""
Graphs for one training run.

1. Training curves, read from checkpoints/<run>/log.csv (written while training):
   fish landed and captures per game, by iteration.

2. Checkpoint tests (with --evaluate): every saved checkpoint is played against the
   scripted teams, which never change, plus learned vs learned. This is the
   "training longer" graph. Results are saved as they go, so you can stop and
   restart; checkpoints that were already tested are skipped.

Run from the repo root:

    uv run tools/plot_long_run.py --run both2000                 # training curves only (fast)
    uv run tools/plot_long_run.py --run both2000 --evaluate      # also test every checkpoint

If the run used non-default game settings, pass the same ones after --, e.g.:

    uv run tools/plot_long_run.py --run risk --evaluate -- --catch-penalty 0 --risk 1

Output (in plots/<run>/):
    training_curves.png
    checkpoint_tests.csv
    checkpoint_tests.png
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, RED, INK, GREY = "#1f3a68", "#c8102e", "#222222", "#888888"

# label -> (poacher, patrol); "ckpt" is replaced by the checkpoint path
PAIRINGS = {
    "learned patrols vs scripted poachers": ("basic", "ckpt"),
    "learned poachers vs scripted patrols": ("ckpt", "basic"),
    "learned vs learned": ("ckpt", "ckpt"),
}


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", required=True, help="run name used with train_ppo.py --run-name")
    a.add_argument("--evaluate", action="store_true", help="test every saved checkpoint against the scripted teams")
    a.add_argument("--games", type=int, default=16, help="games per test")
    a.add_argument("--smooth", type=int, default=10, help="moving average window for the training curves")
    a.add_argument("eval_args", nargs=argparse.REMAINDER, help="game settings for evaluate.py, after --")
    return a.parse_args()


def moving_average(values, window):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def plot_training_curves(run, out, window):
    log = Path("checkpoints") / run / "log.csv"
    if not log.exists():
        sys.exit(f"No training log at {log}")
    with open(log, newline="") as f:
        rows = list(csv.DictReader(f))
    it = [int(r["iter"]) for r in rows]
    # "per 1,000 game steps" is the same as per game, since a game lasts 1,000 steps
    fish = [float(r["fish_landed_per_1k_steps"]) for r in rows]
    caps = [float(r["captures_per_1k_steps"]) for r in rows]

    fig, ax = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    for a_, y, title in [(ax[0], fish, "Fish landed per game"), (ax[1], caps, "Captures per game")]:
        a_.plot(it, y, color=GREY, lw=0.6, alpha=0.5, label="each iteration")
        a_.plot(it, moving_average(y, window), color=INK, lw=1.6, label=f"{window}-iteration average")
        a_.set_title(title)
        a_.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_xlabel("Training iteration")
    fig.suptitle(f"{run}: measured during training (boats still acting partly at random)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    print(f"Saved {out / 'training_curves.png'}")


def checkpoints(run):
    found = []
    for p in (Path("checkpoints") / run).glob("iter_*.pkl"):
        m = re.match(r"iter_(\d+)\.pkl", p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


def done_labels(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {r["label"] for r in csv.DictReader(f)}


def run_evaluate(poacher, patrol, label, csv_path, games, extra):
    cmd = [sys.executable, "tools/evaluate.py", "--poacher", poacher, "--patrol", patrol,
           "--games", str(games), "--csv", str(csv_path), "--label", label, *extra]
    print(f"  {label}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def evaluate_checkpoints(run, out, games, extra):
    csv_path = out / "checkpoint_tests.csv"
    done = done_labels(csv_path)
    if "scripted vs scripted" not in done:
        run_evaluate("basic", "basic", "scripted vs scripted", csv_path, games, extra)
    ckpts = checkpoints(run)
    if not ckpts:
        sys.exit(f"No checkpoints in checkpoints/{run}/")
    for it, path in ckpts:
        for name, (poacher, patrol) in PAIRINGS.items():
            label = f"{name} @ {it}"
            if label in done:
                continue
            run_evaluate(str(path) if poacher == "ckpt" else poacher,
                         str(path) if patrol == "ckpt" else patrol, label, csv_path, games, extra)
    return csv_path


def plot_checkpoint_tests(run, csv_path, out):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    base = next((r for r in rows if r["label"] == "scripted vs scripted"), None)
    series = {name: [] for name in PAIRINGS}
    for r in rows:
        m = re.match(r"(.+) @ (\d+)$", r["label"])
        if m and m.group(1) in series:
            series[m.group(1)].append((int(m.group(2)), float(r["fish landed mean"]), float(r["captures mean"])))
    style = {"learned patrols vs scripted poachers": NAVY,
             "learned poachers vs scripted patrols": RED,
             "learned vs learned": INK}

    fig, ax = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    for name, pts in series.items():
        if not pts:
            continue
        pts.sort()
        x = [p[0] for p in pts]
        # like Fig. 2 in the report: the captures panel leaves out learned poachers vs scripted patrols
        if name != "learned poachers vs scripted patrols":
            ax[0].plot(x, [p[2] for p in pts], "-o", ms=3, color=style[name], label=name)
        ax[1].plot(x, [p[1] for p in pts], "-o", ms=3, color=style[name], label=name)
    if base:
        ax[0].axhline(float(base["captures mean"]), ls="--", color=GREY, label="scripted vs scripted")
        ax[1].axhline(float(base["fish landed mean"]), ls="--", color=GREY, label="scripted vs scripted")
    ax[0].set_title("Captures per game")
    ax[1].set_title("Fish landed per game")
    ax[1].set_xlabel("Training iteration of the checkpoint")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{run}: each checkpoint tested in full games", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "checkpoint_tests.png", dpi=150)
    print(f"Saved {out / 'checkpoint_tests.png'}")


def main():
    args = parse_args()
    extra = [x for x in args.eval_args if x != "--"]
    out = Path("plots") / args.run
    out.mkdir(parents=True, exist_ok=True)

    plot_training_curves(args.run, out, args.smooth)
    if args.evaluate:
        print(f"Testing checkpoints in checkpoints/{args.run}/ ({args.games} games each)...")
        csv_path = evaluate_checkpoints(args.run, out, args.games, extra)
        plot_checkpoint_tests(args.run, csv_path, out)


if __name__ == "__main__":
    main()
