"""
Grid sweeps: train both teams together for every combination of settings, then
evaluate each combination against the scripted (basic) brains.

Every setting takes a list of values; the sweep runs every combination.
Combinations run in parallel: --jobs sets how many training processes run at once.

Run from the repo root:

    # fishing boats (4-12) x patrols (2-4), 4 combinations at a time
    uv run tools/sweep.py --name boats --jobs 4

    # risk tolerance: fishing boats (R) x patrols (empty-stop penalty S against capture reward C)
    uv run tools/sweep.py ... --catch-penalty 0 --risk 0.5 1 2 --empty-stop-penalty 0 2 5 10

    uv run tools/sweep.py ... --dry-run      # list the runs and stop
    uv run tools/sweep.py ... --seeds 0 1 2  # repeat every combination with several seeds
    uv run tools/sweep.py ... --homing 0     # turn the homing shaping off for every run

Homing shaping (potential-based reward for fishing boats sailing home with fish):
  on by default at --homing 0.5, tapering linearly to 0 at --homing-taper 150
  iterations and staying off after that. Training runs never load a checkpoint,
  so it is always on at the start of every run. train_ppo.py turns it off for any
  run that resumes from a checkpoint.

For each combination the sweep:
  1. trains both teams together (tools/train_ppo.py) into checkpoints/<name>/<run>/;
  2. plays four pairings (tools/evaluate.py), using the same settings:
       basic vs basic      scripted fishing boats against scripted patrols (no training needed)
       learned vs basic    learned fishing boats against scripted patrols
       basic vs learned    scripted fishing boats against learned patrols
       learned vs learned  both learned teams
     and writes one row per pairing to sweeps/<name>/results.csv.

Files written:
  sweeps/<name>/parts/<combination>.csv   results for one combination (written while running)
  sweeps/<name>/logs/<combination>.log    output for one combination
  sweeps/<name>/results.csv               all combinations, merged at the end
  sweeps/<name>/sweep.log                 sweep-level messages and settings

A sweep can be stopped and started again with the same command: combinations that
already have a checkpoint are not retrained, and pairings already in their results
file are not replayed. Use --retrain to start over.

Rewards (see jax_sim/env.py):
  fishing boat: +F per fish landed; -(C + R x fish on board) when caught
  patrol:       +capture reward per capture; -S per empty-hold stop; -F (shared) when fish are landed
"""
import argparse
import csv
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PAIRINGS = ("basic vs basic", "learned vs basic", "basic vs learned", "learned vs learned")

# sweep option -> (train_ppo/evaluate flag, default)
SETTINGS = {
    "num_poachers": ("--num-poachers", list(range(4, 13))),   # 4, 5, ..., 12
    "num_patrols": ("--num-patrols", [2, 3, 4]),
    "catch_penalty": ("--catch-penalty", [10.0]),
    "risk": ("--risk", [0.0]),
    "capture_reward": ("--capture-reward", [10.0]),
    "empty_stop_penalty": ("--empty-stop-penalty", [2.0]),
    "landing_penalty": ("--landing-penalty", [1.0]),
}
SHORT = {"num_poachers": "f", "num_patrols": "p", "catch_penalty": "C", "risk": "R",
         "capture_reward": "cap", "empty_stop_penalty": "S", "landing_penalty": "L"}

HOMING_DEFAULT = 0.5
HOMING_TAPER_DEFAULT = 150


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def parse_args():
    a = argparse.ArgumentParser(description="Train and evaluate every combination of settings.")
    a.add_argument("--name", required=True, help="name of this sweep (folder under sweeps/ and checkpoints/)")
    a.add_argument("--num-poachers", type=int, nargs="+", default=SETTINGS["num_poachers"][1],
                   help="number of fishing boats (default: 4 to 12)")
    a.add_argument("--num-patrols", type=int, nargs="+", default=SETTINGS["num_patrols"][1],
                   help="number of patrol boats (default: 2 3 4)")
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
    a.add_argument("--homing", type=float, default=HOMING_DEFAULT,
                   help="strength of homing shaping for fishing boats; 0 turns it off (default: 0.5)")
    a.add_argument("--homing-taper", type=int, default=HOMING_TAPER_DEFAULT,
                   help="iteration at which homing shaping reaches 0 and stays off; "
                        "0 keeps it at full strength (default: 150)")
    a.add_argument("--seeds", type=int, nargs="+", default=[0])
    a.add_argument("--jobs", type=int, default=2,
                   help="combinations to run at the same time (each gets an equal share of CPU threads)")
    a.add_argument("--iterations", type=int, default=400)
    a.add_argument("--num-envs", type=int, default=256)
    a.add_argument("--horizon", type=int, default=128)
    a.add_argument("--games", type=int, default=32, help="evaluation games per pairing")
    a.add_argument("--retrain", action="store_true", help="train again even if a checkpoint exists")
    a.add_argument("--dry-run", action="store_true", help="list the runs and stop")
    return a.parse_args()


def say(msg, log_file=None):
    """Print a sweep-level message, and append it to sweep.log if a path is given."""
    print(msg, flush=True)
    if log_file is not None:
        with open(log_file, "a") as f:
            f.write(msg + "\n")


def homing_lines(args):
    if args.homing <= 0:
        return ["Homing shaping: off (--homing 0)"]
    if args.homing_taper > 0:
        mode = f"tapers linearly to 0 at iteration {args.homing_taper}, off after that"
    else:
        mode = "constant for the whole run (--homing-taper 0)"
    return [
        f"Homing shaping: on, strength {fmt(args.homing)}, {mode}",
        "Resume: none in this sweep, so homing is on from iteration 1 of every run. "
        "train_ppo.py turns homing off for any run that loads a checkpoint.",
    ]


def run(cmd, log, env=None):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return p.returncode


def done_labels(path):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["label"] for r in csv.DictReader(f)}


def run_combo(c, names, varied, args, out, py, threads):
    """Train and evaluate one combination (all its seeds). Runs in a worker thread."""
    flags = []
    for n in names:
        flags += [SETTINGS[n][0], fmt(c[n])]
    # Homing goes to train_ppo.py only; evaluate.py doesn't take these flags.
    train_flags = flags + ["--homing", fmt(args.homing), "--homing-taper", str(args.homing_taper)]
    tag = "_".join(f"{SHORT[n]}{fmt(c[n])}" for n in names if n in varied) or "default"

    part = out / "parts" / f"{tag}.csv"
    log = out / "logs" / f"{tag}.log"
    part.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)

    # Limit each process's CPU threads so the jobs don't fight over cores.
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    failures = []

    # scripted vs scripted needs no training; once per combination
    label0 = f"{tag} | basic vs basic"
    if label0 not in done_labels(part):
        run([py, "tools/evaluate.py", "--poacher", "basic", "--patrol", "basic", "--games", str(args.games),
             *flags, "--csv", str(part), "--label", label0], log, env)

    for seed in args.seeds:
        run_name = f"{args.name}/{tag}_s{seed}"
        ck = Path("checkpoints") / run_name / f"iter_{args.iterations:04d}.pkl"

        if args.retrain or not ck.exists():
            code = run([py, "tools/train_ppo.py", "--run-name", run_name, *train_flags,
                        "--seed", str(seed), "--iterations", str(args.iterations),
                        "--num-envs", str(args.num_envs), "--horizon", str(args.horizon),
                        "--save-every", str(args.iterations), "--no-record"], log, env)
            if code != 0 or not ck.exists():
                failures.append(f"{run_name} (training)")
                continue

        for pairing in PAIRINGS[1:]:
            label = f"{tag} | {pairing} | seed {seed}"
            if label in done_labels(part):
                continue
            poacher = str(ck) if pairing.startswith("learned") else "basic"
            patrol = str(ck) if pairing.endswith("learned") else "basic"
            code = run([py, "tools/evaluate.py", "--poacher", poacher, "--patrol", patrol,
                        "--games", str(args.games), *flags, "--csv", str(part), "--label", label], log, env)
            if code != 0:
                failures.append(f"{run_name} {pairing}")

    return tag, failures


def merge(out):
    """Combine the per-combination result files into results.csv."""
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


def main():
    args = parse_args()
    names = list(SETTINGS)
    grid = [getattr(args, n) for n in names]
    varied = [n for n, vals in zip(names, grid) if len(vals) > 1]
    combos = [dict(zip(names, c)) for c in itertools.product(*grid)]

    out = Path("sweeps") / args.name
    sweep_log = out / "sweep.log"

    header = [f"Sweep '{args.name}': {len(combos)} combinations x {len(args.seeds)} seed(s) "
              f"= {len(combos) * len(args.seeds)} training runs, varying {', '.join(varied) or 'nothing'}",
              f"Running {args.jobs} at a time",
              *homing_lines(args)]
    header += ["  " + ", ".join(f"{n}={fmt(c[n])}" for n in names) for c in combos]

    if args.dry_run:
        for line in header:
            say(line)
        return

    out.mkdir(parents=True, exist_ok=True)
    for line in header:
        say(line, sweep_log)

    py = sys.executable
    threads = max(1, (os.cpu_count() or 1) // args.jobs)
    say(f"CPU threads per job: {threads}", sweep_log)
    t_start = time.time()
    all_failures = []

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_combo, c, names, varied, args, out, py, threads): c for c in combos}
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                tag, failures = fut.result()
            except Exception as e:
                tag, failures = str(futures[fut]), [f"exception: {e}"]
            elapsed = (time.time() - t_start) / 60
            say(f"[{done}/{len(combos)}] finished {tag} ({elapsed:.0f} min elapsed)", sweep_log)
            all_failures += failures

    results = merge(out)
    say(f"\nDone in {(time.time() - t_start) / 60:.0f} min. Results: {results}", sweep_log)
    if all_failures:
        say("Failed (see sweeps/%s/logs/): " % args.name + "; ".join(all_failures), sweep_log)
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