"""
Ablations: train the full method and versions with one piece removed, on one or two
representative setups and several seeds, then test them all in the standard game.

Variants (both teams are trained together in each):
    full        the full method
    no_comm     no communication: teammates share no sightings and don't know each other's positions
    no_S        patrols are not penalised for stopping an empty boat (S = 0 during training)

Run from the repo root:
    uv run tools/ablation.py                                  # 6 fishing boats vs 3 patrols, seeds 0 1 2
    uv run tools/ablation.py --setups 6x3 12x3 --seeds 0 1 2 3 4
    uv run tools/ablation.py --variants full no_comm          # only some variants
    uv run tools/ablation.py --dry-run

Every variant is tested in the standard game (default rewards, including S = 2), so the
numbers are comparable: removing a piece changes how a team was trained, not the game it
is scored in. For each setup, seed and variant the tool plays:
    learned vs learned          the variant's two teams against each other
    learned vs basic            the variant's fishing boats against scripted patrols
    basic vs learned            scripted fishing boats against the variant's patrols
    vs full patrols             the variant's fishing boats against the full method's patrols (same seed)
    full fish vs                the full method's fishing boats against the variant's patrols (same seed)
The last two (cross-play) isolate each team: they show what removing the piece did to that
team alone, against the same opponent as the full method faces.

Results: sweeps/<name>/results.csv (one row per game set) and a summary printed at the end:
mean and spread across seeds of fish landed, captures and empty stops per game.
A stopped run can be restarted with the same command; finished work is skipped.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VARIANTS = {
    "full": [],
    "no_comm": ["--no-communication"],
    "no_S": ["--empty-stop-penalty", "0"],
}
PAIRINGS = ["learned vs learned", "learned vs basic", "basic vs learned", "vs full patrols", "full fish vs"]


def parse_args():
    a = argparse.ArgumentParser(description="Run the ablation study.")
    a.add_argument("--name", default="ablation", help="folder under sweeps/ and checkpoints/")
    a.add_argument("--setups", nargs="+", default=["6x3"], help="FISHINGxPATROLS, e.g. 6x3 12x3")
    a.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--iterations", type=int, default=400)
    a.add_argument("--num-envs", type=int, default=256)
    a.add_argument("--horizon", type=int, default=128)
    a.add_argument("--games", type=int, default=32, help="evaluation games per pairing")
    a.add_argument("--dry-run", action="store_true")
    return a.parse_args()


def run(cmd, log):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def labels_done(results):
    if not results.exists():
        return set()
    with open(results, newline="") as f:
        return {r["label"] for r in csv.DictReader(f)}


def main():
    args = parse_args()
    if "full" not in args.variants and any(v != "full" for v in args.variants):
        print("note: 'full' is needed for the cross-play pairings; adding it")
        args.variants = ["full"] + args.variants
    setups = []
    for s in args.setups:
        f, p = s.lower().split("x")
        setups.append((int(f), int(p)))

    out = Path("sweeps") / args.name
    results, log = out / "results.csv", out / "ablation.log"
    n_train = len(setups) * len(args.seeds) * len(args.variants)
    print(f"Ablation '{args.name}': setups {args.setups}, variants {args.variants}, seeds {args.seeds} "
          f"= {n_train} training runs")
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    t0, k, failures = time.time(), 0, []

    def ckpt(setup, variant, seed):
        return Path("checkpoints") / args.name / f"f{setup[0]}_p{setup[1]}" / f"{variant}_s{seed}" / \
            f"iter_{args.iterations:04d}.pkl"

    def evaluate(setup, poacher, patrol, label):
        if label in labels_done(results):
            return
        code = run([py, "tools/evaluate.py", "--poacher", str(poacher), "--patrol", str(patrol),
                    "--num-poachers", str(setup[0]), "--num-patrols", str(setup[1]),
                    "--games", str(args.games), "--csv", str(results), "--label", label], log)
        if code != 0:
            failures.append(label)

    for setup in setups:
        tag = f"f{setup[0]}_p{setup[1]}"
        evaluate(setup, "basic", "basic", f"{tag} | basic | basic vs basic")
        for seed in args.seeds:
            # train every variant for this seed first (cross-play needs the full method)
            for variant in args.variants:
                k += 1
                ck = ckpt(setup, variant, seed)
                eta = "" if k == 1 else f", about {(time.time() - t0) / (k - 1) * (n_train - k + 1) / 60:.0f} min left"
                print(f"[{k}/{n_train}] {tag} {variant} seed {seed}{eta}", flush=True)
                if ck.exists():
                    continue
                code = run([py, "tools/train_ppo.py", "--run-name", str(ck.parent.relative_to("checkpoints")),
                            "--num-poachers", str(setup[0]), "--num-patrols", str(setup[1]),
                            *VARIANTS[variant], "--seed", str(seed), "--iterations", str(args.iterations),
                            "--num-envs", str(args.num_envs), "--horizon", str(args.horizon),
                            "--save-every", str(args.iterations), "--no-record"], log)
                if code != 0 or not ck.exists():
                    print(f"  training failed; see {log}")
                    failures.append(f"train {tag} {variant} s{seed}")

            full = ckpt(setup, "full", seed)
            for variant in args.variants:
                ck = ckpt(setup, variant, seed)
                if not ck.exists():
                    continue
                base = f"{tag} | {variant} | "
                evaluate(setup, ck, ck, base + f"learned vs learned | seed {seed}")
                evaluate(setup, ck, "basic", base + f"learned vs basic | seed {seed}")
                evaluate(setup, "basic", ck, base + f"basic vs learned | seed {seed}")
                if variant != "full" and full.exists():
                    evaluate(setup, ck, full, base + f"vs full patrols | seed {seed}")
                    evaluate(setup, full, ck, base + f"full fish vs | seed {seed}")

    print(f"\nDone in {(time.time() - t0) / 60:.0f} min. Results: {results}")
    if failures:
        print("Failed: " + "; ".join(failures))
    summarise(results)


def summarise(results):
    if not results.exists():
        return
    with open(results, newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        parts = [p.strip() for p in r["label"].split("|")]
        key = tuple(parts[:3])                       # setup, variant, pairing
        groups.setdefault(key, []).append(r)

    def cell(rs, col):
        v = np.array([float(r[col]) for r in rs])
        return f"{v.mean():.0f} ± {v.std():.0f}" if len(v) > 1 else f"{v.mean():.0f}"

    setups = sorted({k[0] for k in groups})
    for setup in setups:
        print(f"\n{setup}: mean ± spread across seeds (per game)")
        print("variant".ljust(10) + "pairing".ljust(22) + "fish landed".rjust(14) + "captures".rjust(12)
              + "empty stops".rjust(14) + "seeds".rjust(7))
        if (setup, "basic", "basic vs basic") in groups:
            rs = groups[(setup, "basic", "basic vs basic")]
            print("basic".ljust(10) + "basic vs basic".ljust(22) + cell(rs, "fish landed mean").rjust(14)
                  + cell(rs, "captures mean").rjust(12) + cell(rs, "empty stops mean").rjust(14) + "-".rjust(7))
        for variant in VARIANTS:
            for pairing in PAIRINGS:
                rs = groups.get((setup, variant, pairing))
                if not rs:
                    continue
                print(variant.ljust(10) + pairing.ljust(22) + cell(rs, "fish landed mean").rjust(14)
                      + cell(rs, "captures mean").rjust(12) + cell(rs, "empty stops mean").rjust(14)
                      + str(len(rs)).rjust(7))


if __name__ == "__main__":
    main()
