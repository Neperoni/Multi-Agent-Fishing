"""
Maximum fish run: train learned poachers vs learned patrols, with no poacher penalties,
so the poachers are rewarded only for fish caught. Then evaluate learned vs learned.

Default scenario: 6 fishing boats, 3 patrols, capture_reward=10, risk=1,
catch_penalty=0, empty_stop_penalty=0, landing_penalty=1, 1000 iterations.

Run from the repo root (in its own terminal):

uv run maximum_fish_ppo.py
uv run maximum_fish_ppo.py --dry-run     # show the settings and stop

Output names look like:
  checkpoints/maximum_fish/f6_p3_C0_R1_cap10_S0_L1_s0/iter_1000.pkl
  sweeps/maximum_fish/parts/f6_p3_C0_R1_cap10_S0_L1.csv
  sweeps/maximum_fish/logs/f6_p3_C0_R1_cap10_S0_L1.log
  sweeps/maximum_fish/results.csv

Progress is printed to the terminal as it happens and also written to the log file.
Stop and restart with the same command: an existing checkpoint is not retrained,
and an existing result row is not replayed. Use --retrain to start over.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

PAIRING = "learned vs learned"

# setting name -> (train_ppo/evaluate flag, default, short code used in names)
SETTINGS = {
    "num_poachers": ("--num-poachers", 6, "f"),
    "num_patrols": ("--num-patrols", 3, "p"),
    "catch_penalty": ("--catch-penalty", 0.0, "C"),
    "risk": ("--risk", 0.0, "R"),
    "capture_reward": ("--capture-reward", 10.0, "cap"),
    "empty_stop_penalty": ("--empty-stop-penalty", 2.0, "S"),
    "landing_penalty": ("--landing-penalty", 1.0, "L"),
}


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def parse_args():
    a = argparse.ArgumentParser(description="Train and evaluate learned vs learned, maximising fish caught.")
    a.add_argument("--name", default="maximum_fish", help="folder name under sweeps/ and checkpoints/")
    for key, (flag, default, _) in SETTINGS.items():
        typ = int if key in ("num_poachers", "num_patrols") else float
        a.add_argument(flag, dest=key, type=typ, default=default)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--iterations", type=int, default=1000)
    a.add_argument("--num-envs", type=int, default=256)
    a.add_argument("--horizon", type=int, default=128)
    a.add_argument("--games", type=int, default=32, help="evaluation games")
    a.add_argument("--retrain", action="store_true", help="train again even if a checkpoint exists")
    a.add_argument("--dry-run", action="store_true", help="show the settings and stop")
    a.add_argument("--resume", default=None, help="checkpoint .pkl to continue the weights from")
    return a.parse_args()


def tag_for(args):
    return "_".join(f"{code}{fmt(getattr(args, key))}" for key, (_, _, code) in SETTINGS.items())


def flags_for(args):
    out = []
    for key, (flag, _, _) in SETTINGS.items():
        out += [flag, fmt(getattr(args, key))]
    return out


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, log, env):
    """Run a command, showing its output on the terminal and in the log file."""
    say("$ " + " ".join(cmd))
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env=env, bufsize=1)
        for line in p.stdout:
            f.write(line)
            f.flush()
            print("    " + line, end="", flush=True)
        return p.wait()


def done_labels(path):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["label"] for r in csv.DictReader(f)}


def merge(out):
    """Combine the result files into results.csv."""
    parts = sorted((out / "parts").glob("*.csv"))
    results = out / "results.csv"
    header, rows = None, []
    for p in parts:
        with open(p, newline="") as f:
            r = csv.DictReader(f)
            if header is None:
                header = r.fieldnames
            rows += list(r)
    if header is None:
        return results
    with open(results, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    return results


def summarise(results):
    if not results.exists():
        return
    with open(results, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    fish = sum(float(r["fish landed mean"]) for r in rows) / len(rows)
    cap = sum(float(r["captures mean"]) for r in rows) / len(rows)
    say(f"{PAIRING}: fish landed per game {fish:.0f}, captures per game {cap:.1f}")


def main():
    args = parse_args()
    tag = tag_for(args)
    flags = flags_for(args)
    run_name = f"{args.name}/{tag}_s{args.seed}"

    out = Path("sweeps") / args.name
    part = out / "parts" / f"{tag}.csv"
    log = out / "logs" / f"{tag}.log"
    ck = Path("checkpoints") / run_name / f"iter_{args.iterations:04d}.pkl"

    say(f"Run:        {args.name}/{tag}  (seed {args.seed})")
    say("Settings:   " + ", ".join(f"{k}={fmt(getattr(args, k))}" for k in SETTINGS))
    say(f"Iterations: {args.iterations}   envs: {args.num_envs}   horizon: {args.horizon}")
    say(f"Checkpoint: {ck}")
    say(f"Results:    {part}")
    say(f"Log:        {log}")
    if args.resume:
        say(f"Resume:     {args.resume}")
    if args.dry_run:
        return

    part.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    py = sys.executable
    t0 = time.time()

    # 1. Train
    if args.retrain or not ck.exists():
        say(f"STEP 1/2: training {args.iterations} iterations")
        code = run([py, "tools/train_ppo.py", "--run-name", run_name, *flags,
                    "--seed", str(args.seed), "--iterations", str(args.iterations),
                    "--num-envs", str(args.num_envs), "--horizon", str(args.horizon),
                    "--save-every", str(args.iterations), "--no-record",
                    *(["--resume", args.resume] if args.resume else [])], log, env)
        if code != 0 or not ck.exists():
            say(f"Training failed (exit code {code}). See {log}")
            return
        say(f"Training finished in {(time.time() - t0) / 60:.1f} min")
    else:
        say(f"STEP 1/2: checkpoint already exists, skipping training: {ck}")

    # 2. Evaluate
    label = f"{tag} | {PAIRING} | seed {args.seed}"
    if label in done_labels(part):
        say("STEP 2/2: result already recorded, skipping evaluation")
    else:
        say(f"STEP 2/2: evaluating {PAIRING} over {args.games} games")
        code = run([py, "tools/evaluate.py", "--poacher", str(ck), "--patrol", str(ck),
                    "--games", str(args.games), *flags, "--csv", str(part), "--label", label], log, env)
        if code != 0:
            say(f"Evaluation failed (exit code {code}). See {log}")
            return

    results = merge(out)
    say(f"Done in {(time.time() - t0) / 60:.1f} min. Results: {results}")
    summarise(results)


if __name__ == "__main__":
    main()