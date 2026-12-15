# MARL-PPO: patrol vs illegal fishing

```
pip install numpy torch
python random_rollout.py      # sanity check + random baseline
python train.py --iters 300   # ~3-5 min on a laptop CPU
python evaluate.py            # trained vs random tables + rendered episode
```

| File | What it does | What you learn |
|---|---|---|
| env.py | The game | Multi-agent env API (dict in, dict out), rewards, termination vs truncation, local obs vs global state |
| random_rollout.py | Random-agent simulation | Running the simulation loop; a baseline to beat |
| mappo.py | The learner | Actor/critic, parameter sharing, centralised critic (CTDE), GAE, PPO clipped loss, masking dead agents |
| train.py | Training loop | Rollout collection for two teams, self-play training loop |
| evaluate.py | Evaluation | Evaluating competitive agents against fixed opponents |