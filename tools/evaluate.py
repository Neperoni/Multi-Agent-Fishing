"""
Play full games between any two brains and report the results per game.

Each team can be:
    basic                              the hand-coded brain
    dummy                              the straight-line dummy brain
    checkpoints/<run>/<name>.pkl       a team trained with tools/train_ppo.py
                                       or tools/train_tarmac.py (detected from the checkpoint)

Run from the repo root:
    uv run tools/evaluate.py --poacher basic --patrol basic
    uv run tools/evaluate.py --poacher checkpoints/ppo/iter_0500.pkl --patrol basic
    uv run tools/evaluate.py --poacher checkpoints/tarmac/history_test/tarmac_iter_0500.pkl --patrol basic
    uv run tools/evaluate.py --poacher checkpoints/ppo/iter_0500.pkl --patrol checkpoints/ppo/iter_0500.pkl --save
    uv run tools/evaluate.py ... --csv results.csv --label "6v3 default"     # append one row for a results table

Numbers reported (mean and standard deviation over games, each game is --steps long):
    fish landed       fish brought back to home ports (the fishing team's goal)
    fish caught       fish taken from the sea (landed or not)
    captures          fishing boats stopped with fish on board (the patrols' goal)
    empty stops       fishing boats stopped with an empty hold (patrol penalty)
    fish seized       fish on board of boats when they were caught
    landings          trips that ended with fish landed
    fisher / patrol reward    team rewards under the game rules
"""
import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import multiagent_fishing as mf
from multiagent_fishing.jax_sim.maps import JaxMap
from multiagent_fishing.jax_sim.env import FishingEnv, EnvConfig, POACHER, PATROL
from multiagent_fishing.jax_sim.rollout import make_training_rollout_fn
from multiagent_fishing.jax_sim.game_store import GameStore
from multiagent_fishing.brains.abstract_brain import BrainOutput
from multiagent_fishing.brains.dummy_brain import DummyPoacherBrain, DummyPatrolBrain
from multiagent_fishing.brains.basic_brain import BasicPoacherBrain, BasicPatrolBrain
from multiagent_fishing.brains.ppo_brain import PPOBrain, ObsConfig
from multiagent_fishing.brains.tarmac_brain import TarMACBrain
from multiagent_fishing.training.ppo import load_params

FILE_PATH = "datasets/gebco_2026_n55.0_s35.0_w-135.0_e-118.0.nc"
PORTS_PATH = "datasets/ports.json"
RESOLUTION = 1.0
COASTAL_SUBSET = {"lon_min": -126.0, "lon_max": -123.0, "lat_min": 42.0, "lat_max": 48.0}
BIOMASS_SEED = 42


class Greedy:
    """Wraps a learned brain so it always takes its most likely action.

    Forwards the history methods and uses_history flag, so the rollout
    passes the brain its observation history, as it does for the PPOBrain.
    """
    def __init__(self, brain):
        self.brain = brain
        self.uses_history = getattr(brain, "uses_history", False)

    def new_history(self, state):
        return self.brain.new_history(state)

    def push_history(self, hist, next_state, done):
        return self.brain.push_history(hist, next_state, done)

    def get_action_jax(self, params, hist, cfg, rng):
        out = self.brain.get_action_greedy(params, hist, cfg, rng)
        return BrainOutput(out.action, out.log_prob, out.raw_action)


def parse_args():
    a = argparse.ArgumentParser(description="Evaluate two brains against each other.")
    a.add_argument("--poacher", default="basic", help="basic | dummy | path to a checkpoint .pkl")
    a.add_argument("--patrol", default="basic", help="basic | dummy | path to a checkpoint .pkl")
    a.add_argument("--games", type=int, default=32)
    a.add_argument("--steps", type=int, default=1000)
    a.add_argument("--num-poachers", type=int, default=6)
    a.add_argument("--num-patrols", type=int, default=3)
    a.add_argument("--max-cargo", type=float, default=100.0)
    a.add_argument("--dock-radius", type=float, default=5.0)
    a.add_argument("--catch-penalty", type=float, default=10.0)
    a.add_argument("--capture-reward", type=float, default=10.0)
    a.add_argument("--risk", type=float, default=0.0, help="R: fishing boats also lose R x (fish on board) when caught")
    a.add_argument("--empty-stop-penalty", type=float, default=2.0)
    a.add_argument("--landing-reward", type=float, default=1.0)
    a.add_argument("--landing-penalty", type=float, default=1.0)
    a.add_argument("--greedy", action="store_true", help="trained teams take their most likely action")
    a.add_argument("--seed", type=int, default=123)
    a.add_argument("--save", action="store_true", help="also save the games for tools/jax_playback.py")
    a.add_argument("--csv", default=None, help="append the results as one row to this CSV file")
    a.add_argument("--label", default="", help="name for this row in the CSV file")
    return a.parse_args()


def make_brain(spec, team, env, map_data, greedy):
    if spec == "basic":
        return (BasicPoacherBrain(map_data) if team == POACHER else BasicPatrolBrain(map_data)), None
    if spec == "dummy":
        return (DummyPoacherBrain() if team == POACHER else DummyPatrolBrain()), None

    ckpt = load_params(spec)
    if team not in ckpt["params"]:
        raise SystemExit(f"{spec} has no trained {team} team (it was trained with that team fixed)")
    meta = ckpt["meta"]
    args = meta.get("args", {})
    obs_cfg = ObsConfig(**meta.get("obs_cfg", {}))
    # Checkpoints from before history stacking have no k_frames saved, so default to 1 (no history).
    k_frames = meta.get("k_frames", args.get("k_frames", 1))

    if meta.get("model") == "tarmac":
        # Message and key sizes were saved in the training args; the old defaults are 8.
        brain = TarMACBrain(env, team, obs_cfg, k_frames=k_frames,
                            msg_dim=args.get("msg_dim", 8), key_dim=args.get("key_dim", 8))
    else:
        brain = PPOBrain(env, team, obs_cfg, k_frames=k_frames)

    return (Greedy(brain) if greedy else brain), ckpt["params"][team]


def main():
    args = parse_args()
    print("Loading map...")
    generator = mf.MapGenerator(FILE_PATH, ports_path=PORTS_PATH)
    map_data = JaxMap.from_numpy_map(generator.generate_map(RESOLUTION, COASTAL_SUBSET, biomass_seed=BIOMASS_SEED))
    env_cfg = EnvConfig(num_poachers=args.num_poachers, num_patrols=args.num_patrols, max_steps=args.steps,
                        poacher_max_cargo=args.max_cargo, dock_radius_km=args.dock_radius,
                        reward_caught=args.catch_penalty, risk_r=args.risk, reward_apprehension=args.capture_reward,
                        penalty_empty_stop=args.empty_stop_penalty, reward_cargo=args.landing_reward,
                        patrol_landing_penalty=args.landing_penalty)
    env = FishingEnv(cfg=env_cfg, map_data=map_data)

    nets, params = {}, {}
    for team, spec in ((POACHER, args.poacher), (PATROL, args.patrol)):
        nets[team], params[team] = make_brain(spec, team, env, map_data, args.greedy)

    reset, rollout = make_training_rollout_fn(env, nets, args.games, args.steps)
    key = jax.random.PRNGKey(args.seed)
    k_reset, k_roll = jax.random.split(key)
    _, traj = rollout(params, reset(k_reset), k_roll)

    info = traj["info"]
    per_game = {   # each (games,)
        "fish landed": info["landed"].sum(axis=(0, 2)),
        "fish caught": info["harvested"].sum(axis=(0, 2)),
        "captures": info["caught"].sum(axis=(0, 2)),
        "empty stops": info["empty_stops"].sum(axis=(0, 2)),
        "fish seized": info["seized"].sum(axis=(0, 2)),
        "landings": (info["landed"] > 0).sum(axis=(0, 2)),
        "fisher reward": traj["rewards"][POACHER].sum(axis=(0, 2)),
        "patrol reward": traj["rewards"][PATROL].sum(axis=(0, 2)),
    }
    per_game = {k: np.asarray(v, dtype=np.float64) for k, v in per_game.items()}

    print(f"\nFishing boats: {args.poacher}   ({args.num_poachers} boats)")
    print(f"Patrols:       {args.patrol}   ({args.num_patrols} boats)")
    print(f"{args.games} games x {args.steps} steps{'  (greedy)' if args.greedy else ''}\n")
    for k, v in per_game.items():
        print(f"  {k:<15} {v.mean():9.1f}  +/- {v.std():7.1f}   per game")

    if args.csv:
        path = Path(args.csv)
        cols = list(per_game)
        row = {"label": args.label, "poacher": args.poacher, "patrol": args.patrol,
               "num_poachers": args.num_poachers, "num_patrols": args.num_patrols,
               "catch_penalty": args.catch_penalty, "risk": args.risk, "capture_reward": args.capture_reward,
               "empty_stop_penalty": args.empty_stop_penalty, "games": args.games}
        row.update({f"{c} mean": round(per_game[c].mean(), 3) for c in cols})
        row.update({f"{c} sd": round(per_game[c].std(), 3) for c in cols})
        fields, rows = list(row), []
        if path.exists():
            # keep earlier rows; if this file was written with fewer columns, add the new ones (blank)
            with open(path, newline="") as f:
                old = csv.DictReader(f)
                rows = list(old)
                fields = list(old.fieldnames or []) + [k for k in row if k not in (old.fieldnames or [])]
        rows.append(row)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"\nAppended to {path}")

    if args.save:
        name = f"eval_{Path(args.poacher).parent.name or args.poacher}_vs_{Path(args.patrol).parent.name or args.patrol}"
        n = min(args.games, 16)
        small = jax.tree_util.tree_map(lambda x: x[:, :n], traj)
        store = GameStore.from_rollout(small, map_data, env_cfg, meta={"run": name})
        out = Path("datasets/jax_runs") / f"{name}.npz"
        store.save(out)
        playback_cmd = f"uv run tools/jax_playback.py {out.as_posix()}"
        print(f"\nSaved {len(store.games)} games to {out}")
        print("\nTo watch the games, run:")
        print(f"  {playback_cmd}")
    else:
        print("\n(Add --save to write games for playback)")


if __name__ == "__main__":
    main()