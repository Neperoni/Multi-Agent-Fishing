# Multi-Agent Fishing
**COMP4900/5801 — Multi-Agent Reinforcement Learning, Carleton University — Final Project**
*SWEEEEEEEEET*

<img width="360" height="272" alt="cat_waving" src="https://github.com/user-attachments/assets/fa226d6d-997c-4e22-b1ab-da336e7ed1da" />

Proposal video: https://youtu.be/5GxwH0rLSBs

Poachers vs patrol boats on the Pacific coast, both teams trained with multi-agent PPO in JAX.
How the PPO code works: [`docs/PPO.md`](docs/PPO.md). Run all commands from the repo root.

---

## 1. Setup

### Install `uv`

* **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
* **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Restart the terminal, then check with `uv --version`.

### Get the code and install packages

```bash
git clone https://github.com/Neperoni/Multi-Agent-Fishing.git
cd Multi-Agent-Fishing
git checkout ppo-training      # a fresh clone starts on main, which has no PPO code
uv sync                        # creates .venv and installs JAX, pygame, etc. (first time: a few minutes)
```

If `multiagent_fishing` is not found, run `uv pip install -e .` once.

---

## 2. Quick test

```bash
uv run tools/train_ppo.py --run-name quicktest --iterations 20 --num-envs 64 --horizon 64
uv run tools/jax_playback.py datasets/jax_runs/quicktest.npz
```

---

## 3. Train

```bash
# Both teams learn together (standard game: 6 poachers vs 3 patrols, Z = 10, R = 0)
uv run tools/train_ppo.py --run-name both --iterations 400 --num-envs 256

# Only poachers learn, against scripted patrols
uv run tools/train_ppo.py --run-name fish --iterations 400 --num-envs 256 --fixed patrol

# Only patrols learn, against scripted poachers
uv run tools/train_ppo.py --run-name patrol --iterations 400 --num-envs 256 --fixed poacher

# Risk-ratio game with a different fleet
uv run tools/train_ppo.py --run-name risk --catch-penalty 0 --risk 1 --num-poachers 8 --num-patrols 4

# Long run, saving a checkpoint every 100 iterations
uv run tools/train_ppo.py --run-name both2000 --iterations 2000 --num-envs 256 --save-every 100

# Continue from a checkpoint
uv run tools/train_ppo.py --run-name both_more --iterations 100 --resume checkpoints/both/iter_0400.pkl
```

All options: `uv run tools/train_ppo.py --help`.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--run-name` | `ppo` | Folder name for checkpoints and the recording |
| `--iterations` | 500 | Training rounds (play → judge → update) |
| `--num-envs` | 1024 | Games played side by side (256 for the report's runs; lower is faster on a laptop) |
| `--horizon` | 128 | Steps played per iteration before each update |
| `--num-poachers`, `--num-patrols` | 6, 3 | Fleet sizes |
| `--catch-penalty` (Z) | 10 | Poacher's fixed penalty when caught with fish |
| `--risk` (R) | 0 | Extra poacher penalty per fish taken |
| `--capture-reward` (C) | 10 | Patrol's points per capture |
| `--empty-stop-penalty` (S) | 2 | Patrol's penalty for stopping a boat with no fish |
| `--landing-reward` (F) | 1 | Points per fish landed |
| `--fixed poacher` / `--fixed patrol` | — | Keep that team scripted; only the other learns |
| `--no-communication` | off | Ablation: teammates share nothing |
| `--homing` | 0.5 | Strength of the training-only homing bonus (0 turns it off) |
| `--homing-taper` | 150 | Iteration by which the homing bonus fades to 0 |
| `--save-every` | 50 | Checkpoint frequency |
| `--no-record` | off | Skip recording 16 games at the end |
| `--resume` | — | Checkpoint `.pkl` to continue from |
| `--seed` | 0 | Random seed |

### TarMAC (learned messages)

Learned messages between teammates on top of PPO:

```bash
uv run tools/train_tarmac.py --run-name tarmac/f6_p3_test --iterations 20 --num-envs 64 --horizon 64 --no-record
```

---

## 4. Test trained teams

Each team can be `basic` (scripted), `dummy`, or a checkpoint `.pkl`.

```bash
# Scripted vs scripted (baseline)
uv run tools/evaluate.py --poacher basic --patrol basic

# Learned poachers vs scripted patrols
uv run tools/evaluate.py --poacher checkpoints/both/iter_0400.pkl --patrol basic

# Learned vs learned, and save the games to watch
uv run tools/evaluate.py --poacher checkpoints/both/iter_0400.pkl --patrol checkpoints/both/iter_0400.pkl --save

# Append the result as a row to a CSV
uv run tools/evaluate.py --poacher basic --patrol checkpoints/both/iter_0400.pkl --csv results.csv --label "6v3 learned patrols"
```

Use the same game settings the checkpoint was trained with, e.g. `checkpoints/boats/` used the risk-ratio game:

```bash
uv run tools/evaluate.py --poacher checkpoints/boats/f6_p3_s0/iter_0400.pkl --patrol checkpoints/boats/f6_p3_s0/iter_0400.pkl --catch-penalty 0 --risk 1 --save
```

---

## 5. Watch games

Recordings (`.npz`) are saved at the end of each `train_ppo.py` run and by `evaluate.py --save`, in `datasets/jax_runs/`.

```bash
uv run tools/jax_playback.py datasets/jax_runs/both.npz
```

| Key | Action |
|---|---|
| `SPACE` | Play / pause |
| `[` / `]` | Slower / faster |
| `,` / `.` | Step back / forward one frame |
| `HOME` / `END` | Jump to start / end |
| `H` / `J` / `K` | Overlays (e.g. fish density) |
| `F` | Flow view |
| `L` | Labels on/off |
| `R` | Fit the map to the window |
| `ESC` | Quit |

**Without a window:**

```bash
uv run tools/gif_jax_playback.py datasets/jax_runs/both.npz both.gif   # save a game as a GIF
uv run tools/frame_jax_playback.py map.png                              # one high-resolution frame
```

**Scripted teams only:** `uv run tools/jax_basic_replay.py`, then
`uv run tools/jax_playback.py datasets/jax_runs/basic.npz`.

---

## 6. Experiments: sweeps, ablations, long runs

Rerunning a command skips finished runs; `--dry-run` lists runs without starting them.

```bash
# Fleet size: 4–12 poachers × 2–4 patrols, 4 runs at a time
uv run tools/sweep.py --name boats --jobs 4

# Risk tolerance: poachers' R × patrols' S
uv run tools/sweep.py --name risk --catch-penalty 0 --risk 0.5 1 2 --empty-stop-penalty 0 2 5 10

# Repeat every combination with several seeds
uv run tools/sweep.py --name boats --seeds 0 1 2

# Ablations: full method vs no communication vs no empty-stop penalty, 3 seeds
uv run tools/ablation.py

# One long run (2,000 iterations), then learned vs learned
uv run tools/long_ppo.py

# Poachers rewarded only for fish (no penalties), 1,000 iterations
uv run tools/maximum_fish_ppo.py
```

Results go to `sweeps/<name>/results.csv`, with logs in `sweeps/<name>/logs/`.

---

## 7. Analysis and figures

### Checkpoint tests over a long run

```bash
uv run tools/plot_long_run.py --run both2000                 # training curves only (seconds)
uv run tools/plot_long_run.py --run both2000 --evaluate      # also test every checkpoint
uv run tools/plot_long_run.py --run risk --evaluate -- --catch-penalty 0 --risk 1   # non-default game
```

Output: `plots/<run>/training_curves.png`, `checkpoint_tests.csv`, `checkpoint_tests.png`.

### Movement analysis

```bash
uv run tools/analyze_movement.py basic=datasets/jax_runs/basic.npz learned=datasets/jax_runs/eval_both_vs_both.npz
```

Output (in `analysis/` by default): `summary.csv`, `heatmaps.png`, `reaction.png`,
`trips.png`, `clusters.csv`.

---

## 8. Where things are saved

| Folder | Contents | Made by |
|---|---|---|
| `checkpoints/<run>/iter_XXXX.pkl` | Trained weights for both teams | `train_ppo.py` |
| `checkpoints/<run>/log.csv` | Training curves (one row per iteration) | `train_ppo.py` |
| `datasets/jax_runs/*.npz` | Game recordings for playback | `train_ppo.py`, `evaluate.py --save` |
| `sweeps/<name>/results.csv` | Sweep / ablation results | `sweep.py`, `ablation.py`, `long_ppo.py` |
| `plots/<run>/` | Checkpoint-test figures | `plot_long_run.py` |
| `analysis/` | Movement analysis | `analyze_movement.py` |

---

## 9. Code map

| File | What it does |
|---|---|
| `src/multiagent_fishing/jax_sim/env.py` | The game rules: movement, fishing, captures, landings, points |
| `src/multiagent_fishing/jax_sim/rollout.py` | Plays many games at once and records every decision |
| `src/multiagent_fishing/brains/ppo_brain.py` | Actor and critic networks, what each boat sees, picking actions |
| `src/multiagent_fishing/training/ppo.py` | PPO: advantages (GAE), clipped loss, weight updates |
| `tools/train_ppo.py` | Training loop, homing bonus, checkpoints, logging |
| `tools/evaluate.py` | Plays any two teams against each other |
| `tools/jax_playback.py` | Replay viewer (pygame) |
