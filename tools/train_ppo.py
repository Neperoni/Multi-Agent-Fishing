"""
Train both teams with PPO in the JAX simulation.

Run from the repo root:
    uv run tools/train_ppo.py                         # default run
    uv run tools/train_ppo.py --iterations 20 --num-envs 64 --horizon 64   # quick test on a laptop
    uv run tools/train_ppo.py --no-communication      # ablation: no shared sightings
    uv run tools/train_ppo.py --fixed patrol          # train fishing boats only, against the basic (hand-coded) patrols
    uv run tools/train_ppo.py --fixed patrol --opponent dummy   # ...or against the straight-line dummy patrols
    uv run tools/train_ppo.py --fixed patrol --resume checkpoints/<run>/iter_0100.pkl   # continue from earlier weights
    uv run tools/train_ppo.py --k-frames 4            # actor sees the last 4 observations of each boat

Compare trained teams with the hand-coded ones using tools/evaluate.py. See docs/PPO.md.

Outputs:
    checkpoints/<run>/iter_XXXX.pkl   network weights for both teams
    checkpoints/<run>/log.csv         training curves
    datasets/jax_runs/<run>.npz       games played by the final agents, for tools/jax_playback.py
"""
import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import multiagent_fishing as mf
from multiagent_fishing.jax_sim.maps import JaxMap, jax_nav_to_specific_port
from multiagent_fishing.jax_sim.env import FishingEnv, EnvConfig, POACHER, PATROL
from multiagent_fishing.jax_sim.rollout import make_training_rollout_fn
from multiagent_fishing.jax_sim.game_store import GameStore
from multiagent_fishing.brains.dummy_brain import DummyPoacherBrain, DummyPatrolBrain
from multiagent_fishing.brains.basic_brain import BasicPoacherBrain, BasicPatrolBrain
from multiagent_fishing.brains.ppo_brain import PPOBrain, ObsConfig
from multiagent_fishing.training.ppo import PPOConfig, make_update_fn, save_params, load_params

# =========================================================================
# MAP (same as tools/jax_test.py)
# =========================================================================
FILE_PATH = "datasets/gebco_2026_n55.0_s35.0_w-135.0_e-118.0.nc"
PORTS_PATH = "datasets/ports.json"
RESOLUTION = 1.0
COASTAL_SUBSET = {"lon_min": -126.0, "lon_max": -123.0, "lat_min": 42.0, "lat_max": 48.0}
BIOMASS_SEED = 42


def parse_args():
    a = argparse.ArgumentParser(description="Train fishing boats and patrols with PPO.")
    a.add_argument("--run-name", default="ppo")
    a.add_argument("--iterations", type=int, default=500, help="rollout + update cycles")
    a.add_argument("--num-envs", type=int, default=1024, help="games played in parallel")
    a.add_argument("--horizon", type=int, default=128, help="steps per rollout")
    a.add_argument("--num-poachers", type=int, default=6)
    a.add_argument("--num-patrols", type=int, default=3)
    a.add_argument("--max-steps", type=int, default=1000, help="steps before a game ends")
    a.add_argument("--dock-radius", type=float, default=5.0, help="km from the home port at which fish are landed")
    a.add_argument("--max-cargo", type=float, default=100.0, help="fishing boat hold size (vessels.py uses 100)")
    # Rewards / risk tolerance
    a.add_argument("--catch-penalty", type=float, default=10.0, help="C: fishing team penalty when caught with fish")
    a.add_argument("--capture-reward", type=float, default=10.0, help="patrol team reward per capture")
    a.add_argument("--risk", type=float, default=0.0,
                   help="R: fishing boats also lose R x (fish on board) when caught. <1 = bolder, >1 = more cautious, 0 = off")
    a.add_argument("--empty-stop-penalty", type=float, default=2.0, help="S: patrol team penalty for stopping an empty boat")
    a.add_argument("--landing-reward", type=float, default=1.0, help="F scale: fishing team reward per unit of fish landed")
    a.add_argument("--landing-penalty", type=float, default=1.0, help="patrol team pays this x the fish landed")
    a.add_argument("--harvest-reward", type=float, default=0.0, help="game setting: permanent reward per fish caught at sea (off)")
    a.add_argument("--homing", type=float, default=0.5,
                   help="training aid: potential-based shaping that values fish on board more the closer the boat "
                        "is to its home port (does not change which strategy is best; 0 turns it off)")
    a.add_argument("--homing-taper", type=int, default=150,
                   help="iteration at which homing reaches 0 and stays off; 0 = constant (default 150)")
    a.add_argument("--shaping", type=float, default=0.0,
                   help="training aid: extra reward per fish caught at sea, faded to 0 (not part of the game rules)")
    a.add_argument("--shaping-fade", type=float, default=0.6,
                   help="fraction of the iterations over which --shaping fades to 0")
    a.add_argument("--no-communication", action="store_true", help="ablation: teammates share nothing")
    a.add_argument("--k-frames", type=int, default=1,
                   help="observation history length (frames stacked). 1 = no history, the baseline")
    a.add_argument("--fixed", choices=[POACHER, PATROL], default=None,
                   help="don't train this team; it plays with a hand-coded brain (see --opponent)")
    a.add_argument("--opponent", choices=["basic", "dummy"], default="basic",
                   help="hand-coded brain for the --fixed team: basic (smart) or dummy (straight lines)")
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--ent-coef", type=float, default=0.003, help="exploration bonus")
    a.add_argument("--team-reward", action="store_true", help="every boat learns from its team's total reward")
    a.add_argument("--save-every", type=int, default=50)
    a.add_argument("--no-record", action="store_true", help="skip recording games for playback at the end")
    a.add_argument("--resume", default=None, help="checkpoint .pkl to continue from")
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
    resumed = load_params(args.resume)["params"] if args.resume else {}
    for team in (POACHER, PATROL):
        if team in learning:
            brain = PPOBrain(env, team, obs_cfg, k_frames=args.k_frames)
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
    print(f"Learning teams: {learning} | communication: {obs_cfg.communication}{fixed_note}{history_note}")

    # ------------------------------------------------------------ homing schedule
    def homing_at(it):
        if args.resume:
            return 0.0                                   # resumed runs never get homing
        if args.homing_taper > 0:
            return args.homing * max(0.0, 1.0 - it / args.homing_taper)
        return args.homing

    if args.resume:
        print("Homing shaping: off (resumed from checkpoint)")
    elif args.homing > 0:
        taper = f"tapers to 0 at iteration {args.homing_taper}" if args.homing_taper > 0 else "constant"
        print(f"Homing shaping: {args.homing} at start, {taper}")
    else:
        print("Homing shaping: off (--homing 0)")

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

        # Training aid: reward fishing boats for fish caught at sea, fading linearly to zero.
        # Rewards are only changed for the PPO update; the game itself (and the logged
        # statistics) use the real rules.
        fade_iters = max(1, int(args.shaping_fade * args.iterations))
        shaping = args.shaping * max(0.0, 1.0 - (it - 1) / fade_iters)
        row["shaping"] = shaping

        homing = homing_at(it)
        row["homing"] = homing
        train_traj = traj
        if POACHER in learning and (shaping > 0 or homing > 0):
            extra = shaping * traj["info"]["harvested"]
            if homing > 0:
                # Potential-based shaping: phi = homing * F * cargo * (1 - distance home / map size).
                # The boat gets gamma*phi(next) - phi(now): credit for fishing and for every km
                # sailed home with fish on board, paid back when the fish are landed or seized.
                def phi(st):
                    pp = st.poachers
                    d = jax.vmap(lambda port, x, y: jax_nav_to_specific_port(env.map_data, port, x, y)[..., 0])(
                        pp.home_port, pp.x, pp.y) / env.scale       # water distance home
                    return homing * env.cfg.reward_cargo * pp.cargo * jnp.clip(1.0 - d, 0.0, 1.0)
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

        # game statistics for this rollout (per 1,000 game steps)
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
            save_params(out_dir / f"iter_{it:04d}.pkl", params,
                        meta={"iter": it, "args": vars(args), "obs_cfg": obs_cfg._asdict(),
                              "k_frames": args.k_frames})
    log_file.close()
    print(f"Training log: {log_path}")

    # ------------------------------------------------------------ games for playback
    if args.no_record:
        return
    print("Recording games with the final agents...")
    rec_reset, rec_rollout = make_training_rollout_fn(env, nets, num_envs=16, horizon=args.max_steps)
    key, k = jax.random.split(key)
    _, traj = rec_rollout(params, rec_reset(k), k)
    store = GameStore.from_rollout(traj, map_data, env_cfg, meta={"run": args.run_name})
    store_path = Path("datasets/jax_runs") / f"{args.run_name}.npz"
    store.save(store_path)
    print(f"Saved {len(store.games)} games to {store_path}")
    print(f"Watch them with: uv run tools/jax_playback.py {store_path}")


if __name__ == "__main__":
    main()