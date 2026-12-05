"""
Grid sweeps: train both teams together for every combination of settings, then
evaluate each combination against the scripted (basic) brains.

Every setting takes a list of values; the sweep runs every combination.

Run from the repo root:

    # number of boats and the ratio between the teams
    uv run tools/sweep.py --name boats --num-poachers 4 6 8 12 --num-patrols 2 3 4 6

    # risk tolerance: fishing boats (R) x patrols (empty-stop penalty S against capture reward C)
    uv run tools/sweep.py --name risk --catch-penalty 0 --risk 0.5 1 2 --empty-stop-penalty 0 2 5 10

    uv run tools/sweep.py ... --dry-run      # list the runs and stop
    uv run tools/sweep.py ... --seeds 0 1 2  # repeat every combination with several seeds

For each combination the sweep:
  1. trains both teams together (tools/train_ppo.py) into checkpoints/<name>/<run>/;
  2. plays four pairings (tools/evaluate.py), using the same settings:
       basic vs basic      scripted fishing boats against scripted patrols (no training needed)
       learned vs basic    learned fishing boats against scripted patrols
       basic vs learned    scripted fishing boats against learned patrols
       learned vs learned  both learned teams
     and appends one row per pairing to sweeps/<name>/results.csv.

A sweep can be stopped and started again with the same command: combinations that
already have a checkpoint are not retrained, and pairings already in the results
file are not replayed. Use --retrain to start over.

Rewards (see jax_sim/env.py):
  fishing boat: +F per fish landed; -(C + R x fish on board) when caught
  patrol:       +capture reward per capture; -S per empty-hold stop; -F (shared) when fish are landed
"""
import argparse
import csv
import itertools
import subprocess
import sys
import time
from pathlib import Path

PAIRINGS = ("basic vs basic", "learned vs basic", "basic vs learned", "learned vs learned")

# sweep option -> (train_ppo/evaluate flag, default)
SETTINGS = {
    "num_poachers": ("--num-poachers", [6]),
    "num_patrols": ("--num-patrols", [3]),
    "catch_penalty": ("--catch-penalty", [10.0]),
    "risk": ("--risk", [0.0]),
    "capture_reward": ("--capture-reward", [10.0]),
    "empty_stop_penalty": ("--empty-stop-penalty", [2.0]),
    "landing_penalty": ("--landing-penalty", [1.0]),
}
SHORT = {"num_poachers": "f", "num_patrols": "p", "catch_penalty": "C", "risk": "R",
         "capture_reward": "cap", "empty_stop_penalty": "S", "landing_penalty": "L"}


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def parse_args():
    a = argparse.ArgumentParser(description="Train and evaluate every combination of settings.")
    a.add_argument("--name", required=True, help="name of this sweep (folder under sweeps/ and checkpoints/)")
    a.add_argument("--num-poachers", type=int, nargs="+", default=SETTINGS["num_poachers"][1])
    a.add_argument("--num-patrols", type=int, nargs="+", default=SETTINGS["num_patrols"][1])
    a.add_argument("--catch-penalty", type=float, nargs="+", default=SETTINGS["catch_penalty"][1],
                   help="C: fixed penalty for a fishing boat caught with fish")
    a.add_argument("--risk", type=float, nargs="+", default=SETTINGS["risk"][1],
                   help="R: fishing boats also lose R x (fish on board) when caught")
    a.add_argument("--capture-reward", type=float, nargs="+", default=SETTINGS["capture_reward"][1],
                   help="patrol reward per capture")
    a.add_argument("--empty-stop-penalty", type=float, nargs="+", default=SETTINGS["empty_stop_penalty"][1],
                   help="S: patrol penalty for stopping an empty boat")
    a.add_argument("--landing-penalty", type=float, nargs="+", default=SETTINGS["landing_penalty"][1],
                   help="patrols pay this x fish landed")
    a.add_argument("--seeds", type=int, nargs="+", default=[0])
    a.add_argument("--iterations", type=int, default=400)
    a.add_argument("--num-envs", type=int, default=256)
    a.add_argument("--horizon", type=int, default=128)
    a.add_argument("--games", type=int, default=32, help="evaluation games per pairing")
    a.add_argument("--retrain", action="store_true", help="train again even if a checkpoint exists")
    a.add_argument("--dry-run", action="store_true", help="list the runs and stop")
    return a.parse_args()


def run(cmd, log):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def done_pairings(results):
    if not results.exists():
        return set()
    with open(results, newline="") as f:
        return {r["label"] for r in csv.DictReader(f)}


def main():
    args = parse_args()
    names = list(SETTINGS)
    grid = [getattr(args, n) for n in names]
    varied = [n for n, vals in zip(names, grid) if len(vals) > 1]
    combos = [dict(zip(names, c)) for c in itertools.product(*grid)]

    out = Path("sweeps") / args.name
    ck_root = Path("checkpoints") / args.name
    results = out / "results.csv"
    log = out / "sweep.log"

    print(f"Sweep '{args.name}': {len(combos)} combinations x {len(args.seeds)} seed(s) "
          f"= {len(combos) * len(args.seeds)} training runs, varying {', '.join(varied) or 'nothing'}")
    for c in combos:
        print("  " + ", ".join(f"{n}={fmt(c[n])}" for n in names))
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    t_start = time.time()
    total = len(combos) * len(args.seeds)
    k = 0
    failures = []
    for c in combos:
        flags = []
        for n in names:
            flags += [SETTINGS[n][0], fmt(c[n])]
        tag = "_".join(f"{SHORT[n]}{fmt(c[n])}" for n in names if n in varied) or "default"

        # scripted vs scripted needs no training; once per combination
        seen = done_pairings(results)
        label0 = f"{tag} | basic vs basic"
        if label0 not in seen:
            run([py, "tools/evaluate.py", "--poacher", "basic", "--patrol", "basic", "--games", str(args.games),
                 *flags, "--csv", str(results), "--label", label0], log)

        for seed in args.seeds:
            k += 1
            run_name = f"{args.name}/{tag}_s{seed}"
            ck = Path("checkpoints") / run_name / f"iter_{args.iterations:04d}.pkl"
            elapsed = time.time() - t_start
            eta = "" if k == 1 else f", about {elapsed / (k - 1) * (total - k + 1) / 60:.0f} min left"
            print(f"[{k}/{total}] {tag} seed {seed}{eta}", flush=True)

            if args.retrain or not ck.exists():
                code = run([py, "tools/train_ppo.py", "--run-name", run_name, *flags,
                            "--seed", str(seed), "--iterations", str(args.iterations),
                            "--num-envs", str(args.num_envs), "--horizon", str(args.horizon),
                            "--save-every", str(args.iterations), "--no-record"], log)
                if code != 0 or not ck.exists():
                    print(f"  training failed; see {log}")
                    failures.append(run_name)
                    continue

            seen = done_pairings(results)
            for pairing in PAIRINGS[1:]:
                label = f"{tag} | {pairing} | seed {seed}"
                if label in seen:
                    continue
                poacher = str(ck) if pairing.startswith("learned") else "basic"
                patrol = str(ck) if pairing.endswith("learned") else "basic"
                code = run([py, "tools/evaluate.py", "--poacher", poacher, "--patrol", patrol,
                            "--games", str(args.games), *flags, "--csv", str(results), "--label", label], log)
                if code != 0:
                    print(f"  evaluation '{pairing}' failed; see {log}")
                    failures.append(f"{run_name} {pairing}")

    print(f"\nDone in {(time.time() - t_start) / 60:.0f} min. Results: {results}")
    if failures:
        print("Failed: " + "; ".join(failures))
    summarise(results, varied)


def summarise(results, varied):
    """Print fish landed and captures per combination and pairing (averaged over seeds)."""
    if not results.exists():
        return
    with open(results, newline="") as f:
        rows = list(csv.DictReader(f))
    table = {}
    for r in rows:
        parts = [p.strip() for p in r["label"].split("|")]
        tag, pairing = parts[0], parts[1]
        table.setdefault(tag, {}).setdefault(pairing, []).append(
            (float(r["fish landed mean"]), float(r["captures mean"])))
    print("\nFish landed / captures per game (mean over seeds)")
    head = "".join(p.rjust(22) for p in PAIRINGS)
    print("combination".ljust(28) + head)
    for tag, d in table.items():
        cells = []
        for p in PAIRINGS:
            v = d.get(p)
            if v:
                fish = sum(x[0] for x in v) / len(v)
                cap = sum(x[1] for x in v) / len(v)
                cells.append(f"{fish:7.0f} / {cap:5.1f}".rjust(22))
            else:
                cells.append("-".rjust(22))
        print(tag.ljust(28) + "".join(cells))


if __name__ == "__main__":
    main()
