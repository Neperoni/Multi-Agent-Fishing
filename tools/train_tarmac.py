"""
Train both teams with TarMAC-style learned messages on top of PPO.

Run from the repo root:
    uv run tools/train_tarmac.py --run-name tarmac/f6_p3_test --iterations 20 --num-envs 64 --horizon 64 --no-record
    uv run tools/train_tarmac.py --run-name tarmac/f6_p3_C0_R0_cap10_S0_L1_s0 --seed 0
    uv run tools/train_tarmac.py --run-name tarmac/k4_test --k-frames 4

Outputs:
    checkpoints/<run-name>/tarmac_iter_XXXX.pkl   network weights for both teams
    checkpoints/<run-name>/log.csv                training curves
    datasets/jax_runs/<run-name>.npz              games for tools/jax_playback.py
"""
import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp

import multiagent_fishing as mf
from multiagent_fishing.jax_sim.maps import JaxMap, jax_nav_to_specific_port
from multiagent_fishing.jax_sim.env import FishingEnv, EnvConfig, POACHER, PATROL
from multiagent_fishing.jax_sim.rollout import make_training_rollout_fn
from multiagent_fishing.jax_sim.game_store import GameStore
from multiagent_fishing.brains.dummy_brain import DummyPoacherBrain, DummyPatrolBrain
from multiagent_fishing.brains.basic_brain import BasicPoacherBrain, BasicPatrolBrain
from multiagent_fishing.brains.ppo_brain import ObsConfig
from multiagent_fishing.brains.tarmac_brain import TarMACBrain
from multiagent_fishing.training.ppo import PPOConfig, make_update_fn, save_params, load_params

# =========================================================================
# MAP (same as tools/train_ppo.py)
# =========================================================================
FILE_PATH = "datasets/gebco_2026_n55.0_s35.0_w-135.0_e-118.0.nc"
PORTS_PATH = "datasets/ports.json"
RESOLUTION = 1.0
COASTAL_SUBSET = {"lon_min": -126.0, "lon_max": -123.0, "lat_min": 42.0, "lat_max": 48.0}
BIOMASS_SEED = 42
PREFIX = "tarmac"   # used in checkpoint names


def parse_args():
    a = argparse.ArgumentParser(description="Train fishing boats and patrols with TarMAC + PPO.")
    a.add_argument("--run-name", default="tarmac/default", help="folder under checkpoints/ and datasets/jax_runs/")
    a.add_argument("--iterations", type=int, default=500)
    a.add_argument("--num-envs", type=int, default=1024)
    a.add_argument("--horizon", type=int, default=128)
    a.add_argument("--num-poachers", type=int, default=6)
    a.add_argument("--num-patrols", type=int, default=3)
    a.add_argument("--max-steps", type=int, default=1000)
    a.add_argument("--dock-radius", type=float, default=5.0)
    a.add_argument("--max-cargo", type=float, default=100.0)
    # Rewards / risk tolerance
    a.add_argument("--catch-penalty", type=float, default=10.0)
    a.add_argument("--capture-reward", type=float, default=10.0)
    a.add_argument("--risk", type=float, default=0.0)
    a.add_argument("--empty-stop-penalty", type=float, default=2.0)
    a.add_argument("--landing-reward", type=float, default=1.0)
    a.add_argument("--landing-penalty", type=float, default=1.0)
    a.add_argument("--harvest-reward", type=float, default=0.0)
    a.add_argument("--homing", type=float, default=0.5)
    a.add_argument("--homing-fade", type=float, default=None,
                   help="fraction of iterations over which homing fades to zero (default: same as --shaping-fade)")
    a.add_argument("--shaping", type=float, default=0.0)
    a.add_argument("--shaping-fade", type=float, default=0.6,
                   help="fraction of iterations over which shaping and homing fade to zero")
    # Communication and TarMAC
    a.add_argument("--no-communication", action="store_true", help="rule-based sharing off")
    a.add_argument("--key-dim", type=int, default=8, help="TarMAC attention key size")
    a.add_argument("--msg-dim", type=int, default=8, help="TarMAC message size")
    a.add_argument("--k-frames", type=int, default=1,
                   help="observation history length (frames stacked). 1 = no history")
    # Training
    a.add_argument("--fixed", choices=[POACHER, PATROL], default=None)
    a.add_argument("--opponent", choices=["basic", "dummy"], default="basic")
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--ent-coef", type=float, default=0.003)
    a.add_argument("--team-reward", action="store_true")
    a.add_argument("--save-every", type=int, default=100)
    a.add_argument("--no-record", action="store_true")
    a.add_argument("--resume", default=None, help="tarmac checkpoint .pkl to continue from")
    a.add_argument("--seed", type=int, default=0)
    return a.parse_args()


def main():
    args = parse_args()
    out_dir = Path("checkpoints") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices())

    # ------------------------------------------------------------ world
    print("Loading map...")
    generator = mf.MapGenerator(FILE_PATH, ports_path=PORTS_PATH)
    map_data = JaxMap.from_numpy_map(generator.generate_map(RESOLUTION, COASTAL_SUBSET, biomass_seed=BIOMASS_SEED))
    env_cfg = EnvConfig(num_poachers=args.num_poachers, num_patrols=args.num_patrols,
                        max_steps=args.max_steps, poacher_max_cargo=args.max_cargo, dock_radius_km=args.dock_radius,
                        reward_caught=args.catch_penalty, risk_r=args.risk, reward_apprehension=args.capture_reward,
                        penalty_empty_stop=args.empty_stop_penalty, reward_cargo=args.landing_reward,
                        patrol_landing_penalty=args.landing_penalty, reward_harvest=args.harvest_reward)
    env = FishingEnv(cfg=env_cfg, map_data=map_data)

    # ------------------------------------------------------------ brains
    obs_cfg = ObsConfig(communication=not args.no_communication)
    ppo_cfg = PPOConfig(lr=args.lr, ent_coef=args.ent_coef, team_reward=args.team_reward)
    if args.opponent == "basic":
        hand_coded = {POACHER: BasicPoacherBrain(map_data), PATROL: BasicPatrolBrain(map_data)}
    else:
        hand_coded = {POACHER: DummyPoacherBrain(), PATROL: DummyPatrolBrain()}
    learning = [t for t in (POACHER, PATROL) if t != args.fixed]

    nets, params, opt_states, updates = {}, {}, {}, {}
    key = jax.random.PRNGKey(args.seed)
    resumed_ckpt = load_params(args.resume) if args.resume else None
    if resumed_ckpt is not None:
        ckpt_k = resumed_ckpt["meta"].get("k_frames", 1)
        if ckpt_k != args.k_frames:
            raise SystemExit(f"--resume checkpoint was trained with k_frames={ckpt_k}, "
                             f"but --k-frames is {args.k_frames}. Use the same value or start a new run.")
    resumed = resumed_ckpt["params"] if resumed_ckpt is not None else {}
    for team in (POACHER, PATROL):
        if team in learning:
            brain = TarMACBrain(env, team, obs_cfg, k_frames=args.k_frames,
                                msg_dim=args.msg_dim, key_dim=args.key_dim)
            key, k = jax.random.split(key)
            nets[team] = brain
            params[team] = resumed.get(team) or brain.init(k)
            optimizer, updates[team] = make_update_fn(brain, ppo_cfg)
            opt_states[team] = optimizer.init(params[team])
        else:
            nets[team] = hand_coded[team]
            params[team] = None
    fixed_note = f" | fixed: {args.fixed} ({args.opponent})" if args.fixed else ""
    history_note = f" | k_frames: {args.k_frames}" if args.k_frames > 1 else ""
    print(f"TarMAC | learning teams: {learning} | rule-based communication: "
          f"{obs_cfg.communication}{fixed_note}{history_note}")

    # ------------------------------------------------------------ rollout
    # carry = (states, hists). Random start times are applied inside reset,
    # so each game's observation history matches its starting time.
    reset, rollout = make_training_rollout_fn(env, nets, args.num_envs, args.horizon)
    key, k, k_t = jax.random.split(key, 3)
    carry = reset(k, k_t)

    # ------------------------------------------------------------ training loop
    log_path = out_dir / "log.csv"
    log_file = open(log_path, "w", newline="")
    writer = None
    steps_per_iter = args.num_envs * args.horizon
    t0 = time.time()

    for it in range(1, args.iterations + 1):
        key, k_roll = jax.random.split(key)
        carry_next, traj = rollout(params, carry, k_roll)
        states_next = carry_next[0]          # the update uses these for bootstrap values

        row = {"iter": it, "env_steps": it * steps_per_iter}

        fade_iters = max(1, int(args.shaping_fade * args.iterations))
        shaping_fade = max(0.0, 1.0 - (it - 1) / fade_iters)
        homing_fade_frac = args.homing_fade if args.homing_fade is not None else args.shaping_fade
        homing_fade_iters = max(1, int(homing_fade_frac * args.iterations))
        homing_fade = max(0.0, 1.0 - (it - 1) / homing_fade_iters)
        shaping = args.shaping * shaping_fade
        homing_w = args.homing * homing_fade
        row["shaping"] = shaping
        row["homing"] = homing_w
        train_traj = traj
        if POACHER in learning and (shaping > 0 or homing_w > 0):
            extra = shaping * traj["info"]["harvested"]
            if homing_w > 0:
                def phi(st):
                    pp = st.poachers
                    d = jax.vmap(lambda port, x, y: jax_nav_to_specific_port(env.map_data, port, x, y)[..., 0])(
                        pp.home_port, pp.x, pp.y) / env.scale
                    return homing_w * env.cfg.reward_cargo * pp.cargo * jnp.clip(1.0 - d, 0.0, 1.0)
                not_done = 1.0 - traj["done"].astype(jnp.float32)[..., None]
                extra = extra + ppo_cfg.gamma * phi(traj["next_state"]) * not_done - phi(traj["state"])
            train_traj = dict(traj)
            train_traj["rewards"] = dict(traj["rewards"])
            train_traj["rewards"][POACHER] = traj["rewards"][POACHER] + extra

        for team in learning:
            key, k_up = jax.random.split(key)
            params[team], opt_states[team], m = updates[team](params[team], opt_states[team], train_traj, states_next, k_up)
            row.update({f"{team}_{name}": float(v) for name, v in m.items()})
        carry = carry_next

        info = traj["info"]
        per_k = 1000.0 / steps_per_iter
        r_p = traj["rewards"][POACHER]
        row.update({
            "fish_landed_per_1k_steps": float(info["landed"].sum()) * per_k,
            "fish_caught_per_1k_steps": float(info["harvested"].sum()) * per_k,
            "captures_per_1k_steps": float(info["caught"].sum()) * per_k,
            "empty_stops_per_1k_steps": float(info["empty_stops"].sum()) * per_k,
            "poacher_team_reward_per_step": float(r_p.sum(-1).mean()),
            "patrol_team_reward_per_step": float(traj["rewards"][PATROL].sum(-1).mean()),
            "games_finished": int(traj["done"].sum()),
        })
        row["steps_per_sec"] = it * steps_per_iter / (time.time() - t0)

        if writer is None:
            writer = csv.DictWriter(log_file, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        log_file.flush()

        if it == 1 or it % 10 == 0:
            parts = [f"iter {it:4d}", f"{row['steps_per_sec']:,.0f} steps/s",
                     f"landed/1k {row['fish_landed_per_1k_steps']:.1f}", f"captures/1k {row['captures_per_1k_steps']:.2f}",
                     f"empty stops/1k {row['empty_stops_per_1k_steps']:.2f}"]
            for team in learning:
                parts.append(f"{team}: ent {row[f'{team}_entropy']:.2f} kl {row[f'{team}_approx_kl']:.4f}")
            print(" | ".join(parts))

        if it % args.save_every == 0 or it == args.iterations:
            save_params(out_dir / f"{PREFIX}_iter_{it:04d}.pkl", params,
                        meta={"iter": it, "model": "tarmac", "args": vars(args),
                              "obs_cfg": obs_cfg._asdict(), "k_frames": args.k_frames})
    log_file.close()
    print(f"Training log: {log_path}")

    # ------------------------------------------------------------ games for playback
    if args.no_record:
        return
    print("Recording games with the final agents...")
    rec_reset, rec_rollout = make_training_rollout_fn(env, nets, num_envs=16, horizon=args.max_steps)
    key, k = jax.random.split(key)
    _, traj = rec_rollout(params, rec_reset(k), k)
    store = GameStore.from_rollout(traj, map_data, env_cfg, meta={"run": args.run_name, "model": "tarmac"})
    store_path = Path("datasets/jax_runs") / f"{args.run_name.replace('/', '_')}.npz"
    store.save(store_path)
    print(f"Saved {len(store.games)} games to {store_path}")
    print(f"Watch them with: uv run tools/jax_playback.py {store_path}")


if __name__ == "__main__":
    main()