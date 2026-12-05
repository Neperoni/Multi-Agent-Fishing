# PPO training

How the PPO code fits into the JAX simulation, how to run it, and which game rules the
simulation follows.

## Run it

```bash
uv add jax optax flax                  # once
uv run tools/train_ppo.py --iterations 20 --num-envs 64 --horizon 64   # quick test on a laptop
uv run tools/train_ppo.py              # full run, both teams learning (use a GPU)
uv run tools/jax_playback.py datasets/jax_runs/ppo.npz                 # watch the trained agents
```

### Stage 1: learned team vs hand-coded team

Fishing boats learn faster if they first practise against patrols that don't chase them
(`--opponent dummy`), then continue against the hand-coded patrols:

```bash
# fishing boats
uv run tools/train_ppo.py --run-name fish_dummy --fixed patrol --opponent dummy --iterations 100
uv run tools/train_ppo.py --run-name fish --fixed patrol --resume checkpoints/fish_dummy/iter_0100.pkl --iterations 400

# patrols
uv run tools/train_ppo.py --run-name patrol --fixed poacher --iterations 400
```

### Stage 2: learned vs learned

Start both teams from their stage-1 weights by resuming from each checkpoint in turn, or
train both from scratch:

```bash
uv run tools/train_ppo.py --run-name both --iterations 500
```

### Compare against the hand-coded brains

`tools/evaluate.py` plays full games between any two brains (`basic`, `dummy` or a checkpoint)
and reports fish landed, fish caught, captures, empty stops, landings and both team rewards
per game:

```bash
uv run tools/evaluate.py --poacher basic --patrol basic
uv run tools/evaluate.py --poacher checkpoints/fish/iter_0400.pkl --patrol basic
uv run tools/evaluate.py --poacher basic --patrol checkpoints/patrol/iter_0400.pkl --save   # also save for playback
uv run tools/evaluate.py ... --csv results.csv --label "6v3 default"                      # one row per experiment
```

### Experiments in the proposal

| Experiment | Options (same for train_ppo.py and evaluate.py) |
|---|---|
| Number of agents / ratio | `--num-poachers 6 --num-patrols 3` |
| Risk tolerance, fishing boats | `--risk` (R: a caught boat also loses R × the fish on board; below 1 = bolder, above 1 = more cautious), `--catch-penalty` (C, fixed penalty when caught with fish) |
| Risk tolerance, patrols | `--empty-stop-penalty` (S) against `--capture-reward` (C): a higher S/C makes patrols more careful about whom they stop |
| Landing rewards | `--landing-reward` (F per fish landed), `--landing-penalty` (patrols pay this × fish landed) |
| Communication ablation | `--no-communication` (train_ppo.py only) |

### Grid sweeps

`tools/sweep.py` trains both teams together for every combination of settings, then plays four
pairings for each (basic vs basic, learned vs basic, basic vs learned, learned vs learned) and
writes one row per pairing to `sweeps/<name>/results.csv`. Every setting takes a list of values:

```bash
# number of boats and the ratio between the teams (9 runs)
uv run tools/sweep.py --name boats --num-poachers 4 8 12 --num-patrols 2 3 4

# risk tolerance: fishing boats (R, with C = 0 so the penalty is exactly -R x fish on board)
# against patrols (S/C, with the capture reward fixed at 10) (12 runs)
uv run tools/sweep.py --name risk --catch-penalty 0 --risk 0.5 1 2 --empty-stop-penalty 0 2 5 10
```

Add `--dry-run` to list the runs first and `--seeds 0 1 2` to repeat each combination. A sweep
that is stopped can be restarted with the same command; finished runs are skipped. A summary
table of fish landed and captures per combination is printed at the end.

### Ablations

`tools/ablation.py` trains the full method and versions with one piece removed, on a
representative setup (default 6 fishing boats vs 3 patrols) with several seeds (default 0 1 2):

| Variant | What is removed |
|---|---|
| `full` | nothing |
| `no_comm` | communication: teammates share no sightings and don't know each other's positions |
| `no_S` | the patrols' penalty for stopping an empty boat (S = 0 during training) |

```bash
uv run tools/ablation.py                        # 9 training runs
uv run tools/ablation.py --setups 6x3 12x3      # a second setup
```

All variants are scored in the standard game (S = 2), against scripted opponents, against each
other, and in cross-play against the full method's teams (same seed), which isolates the effect
on each team. Results go to `sweeps/ablation/results.csv`, with a summary of mean ± spread across
seeds printed at the end.

Other training options: `--resume`, `--run-name`, `--max-cargo` (default 100), `--dock-radius`
(default 5 km), `--lr`, `--ent-coef` (default 0.003), `--team-reward`, `--homing`, `--shaping`
(see Training aids).

Watch the hand-coded brains in the JAX simulation:

```bash
uv run tools/jax_basic_replay.py
uv run tools/jax_playback.py datasets/jax_runs/basic.npz
```

Outputs: `checkpoints/<run>/iter_XXXX.pkl` (weights), `checkpoints/<run>/log.csv`
(training curves), `datasets/jax_runs/<run>.npz` (games for playback).

## Game rules in `jax_sim/env.py`

- **Spawning.** Every fishing boat starts at a random port, which is its home port. Patrols
  start at random ports.
- **Fishing.** A fishing boat sails at up to 20 km/h. While fishing it is slowed to 3 km/h and
  catches fish at a rate proportional to the fish density under it, up to a 100-unit hold.
- **Landing.** A fishing boat within `dock_radius_km` (5 km, one step at full speed) of its own
  home port lands all its fish: fishing team +F per fish, patrol team −F per fish (shared
  equally between patrols).
- **Patrols** sail at up to 45 km/h. A patrol within `catch_radius_km` (2 km) of a fishing boat
  stops it:
  - with fish on board: fishing team −(C + R × fish on board), the patrol gets +reward, the catch is seized, and the
    boat respawns at a random port, which becomes its new home port;
  - with an empty hold: the boat carries on and the patrol pays −S (once per encounter, not
    every step they stay close).
- **Land and map edge.** A boat that would move onto land or off the map stays where it is for
  that step. Boats never leave the game; a game always runs to `max_steps`.
- **Defaults:** F = 1, C = 10, R = 0, capture reward = 10, S = 2.

State fields added for these rules: `poachers.home_port`, `home_x`, `home_y`, `landed` (fish
landed this step), `captures` (per boat this game) and `caught` (True on the step a boat is
caught). `detained` exists but is 0 by default (`detain_steps = 0`).

## Files

| File | What it is |
|---|---|
| `jax_sim/env.py` | The game rules above |
| `brains/ppo_brain.py` | `PPOBrain`: actor and critic networks, what each boat observes, and `get_action_jax` (same interface as the other brains) |
| `training/ppo.py` | The PPO update: advantages (GAE), clipped loss, Adam step; saving and loading weights |
| `jax_sim/rollout.py` | `make_training_rollout_fn`: carries games over between rollouts and stores raw actions and per-step game events |
| `tools/train_ppo.py` | Training loop, logging, checkpoints and the playback file |
| `tools/evaluate.py` | Head-to-head games between any two brains, with a results table |
| `brains/basic_brain.py` | JAX versions (`get_action_jax`) of `BasicPoacherBrain` and `BasicPatrolBrain`; construct them with the map: `BasicPoacherBrain(jax_map)`. The basic fishing boat returns to its own home port |
| `brains/abstract_brain.py` | `BrainOutput` has an optional `raw_action` field (hand-coded brains leave it as `None`) |
| `tools/jax_basic_replay.py` | Records basic-vs-basic games in the JAX simulation for playback |
| `jax_sim/game_store.py`, `tools/jax_playback.py` | Summaries and playback show fish landed, captures and respawns |

## One training iteration

1. **Rollout.** `num_envs` games run in parallel for `horizon` steps. At the start the games
   are set to random points in time so they don't all end on the same step.
2. **Advantages.** For each learning team, the critic estimates a value for every boat in every
   stored state. GAE turns each boat's rewards and values into an advantage (how much better
   things went than expected) and a return (what the critic should have predicted).
3. **Update.** Four passes over the batch in eight minibatches. The policy loss raises the
   probability of actions with positive advantage, with the probability ratio clipped to
   [0.8, 1.2]. The critic is trained towards the returns, and a small entropy bonus keeps
   exploration going.

Both teams update from the same rollout, each with its own networks and optimizer.

## Design choices

- **One shared network per team.** All fishing boats use the same weights, as do all patrols;
  they behave differently because they see different things.
- **Centralized critic.** The critic sees the whole game (every boat's state, and each fishing
  boat's distance home) and estimates a value per boat; boats act only on their own
  observation.
- **Per-boat rewards.** Each boat learns from its own reward, so a boat isn't credited for a
  teammate's catch. `--team-reward` switches to every boat learning from the team total.
- **Actions.** The actor outputs a direction vector (x, y), a speed and, for fishing boats, a
  fishing on/off probability. The direction is converted to a heading with `arctan2`.
- **Observations (per boat).** Own position, heading, speed and fish density; for fishing boats
  also fish held, fishing flag, and the direction and water distance to their own home port;
  the 3 nearest known opponents (direction, distance, speed) and the 3 nearest teammates; and
  the time in the game. Patrols can tell a slow (fishing) boat from a fast one by its speed.
- **Communication.** No learned messages. With communication on (default), an opponent seen by
  any teammate is known to the whole team, and teammates know each other's positions.
  Sight ranges: fishing boats 10 km, patrols 50 km (the basic patrol's radar range).

## Training aids

These only change the rewards the PPO update sees; the game, its rewards and all logged
statistics follow the rules above.

- **`--homing` (default 0.5).** Potential-based shaping for fishing boats: fish on board are
  worth more the closer the boat is to its home port. The boat gets credit for catching fish and
  for every km sailed home with them, and pays it back when the fish are landed or seized.
  Shaping of this form doesn't change which strategy is best, only how quickly it is found.
  Without it, fishing boats rarely find their way home with fish and stop fishing altogether.
- **`--shaping` (default 0).** Extra reward per fish caught at sea, faded to 0 over
  `--shaping-fade` of the run.
