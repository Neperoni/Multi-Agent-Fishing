"""
Run the hand-coded basic brains (BasicPoacherBrain vs BasicPatrolBrain) in the
JAX simulation and save the games for playback.

Run from the repo root:
    uv run tools/jax_basic_replay.py
    uv run tools/jax_playback.py datasets/jax_runs/basic.npz
"""
from pathlib import Path

import jax

import multiagent_fishing as mf
from multiagent_fishing.jax_sim.maps import JaxMap
from multiagent_fishing.jax_sim.env import FishingEnv, EnvConfig, POACHER, PATROL
from multiagent_fishing.jax_sim.rollout import make_rollout_fn
from multiagent_fishing.jax_sim.game_store import GameStore
from multiagent_fishing.brains.basic_brain import BasicPoacherBrain, BasicPatrolBrain

FILE_PATH = "datasets/gebco_2026_n55.0_s35.0_w-135.0_e-118.0.nc"
PORTS_PATH = "datasets/ports.json"
RESOLUTION = 1.0
COASTAL_SUBSET = {"lon_min": -126.0, "lon_max": -123.0, "lat_min": 42.0, "lat_max": 48.0}
BIOMASS_SEED = 42

NUM_GAMES = 16
STEPS = 1000
OUT_PATH = Path("datasets/jax_runs/basic.npz")

print("Loading map...")
generator = mf.MapGenerator(FILE_PATH, ports_path=PORTS_PATH)
map_data = JaxMap.from_numpy_map(generator.generate_map(RESOLUTION, COASTAL_SUBSET, biomass_seed=BIOMASS_SEED))

# Same boat numbers and hold size as tools/pygame2.py and simulation/vessels.py
env_cfg = EnvConfig(num_poachers=6, num_patrols=3, max_steps=STEPS, poacher_max_cargo=100.0)
env = FishingEnv(cfg=env_cfg, map_data=map_data)

# The JAX versions need the map passed in
nets = {POACHER: BasicPoacherBrain(map_data), PATROL: BasicPatrolBrain(map_data)}
params = {POACHER: None, PATROL: None}

print("Running games...")
rollout = make_rollout_fn(env, nets, num_envs=NUM_GAMES, horizon=STEPS)
traj = rollout(params, jax.random.PRNGKey(0))

store = GameStore.from_rollout(traj, map_data, env_cfg, meta={"run": "basic"})
store.save(OUT_PATH)
print(f"Saved {len(store.games)} games to {OUT_PATH}")
print(f"Watch them with: uv run tools/jax_playback.py {OUT_PATH}")
