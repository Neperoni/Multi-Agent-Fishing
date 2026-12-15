"""
Play the game with every boat moving at random.

Good to run before training. It checks that the game works, shows you what
a boat's observation looks like, and gives you a score to beat. If the
trained boats can't beat random ones, something is wrong.
"""
import numpy as np
from env import FishingPatrolEnv

env = FishingPatrolEnv()
obs, infos = env.reset(seed=0)

print("agents:", env.possible_agents)
print("obs_dim:", env.obs_dim, " state_dim:", env.state_dim)
print("example obs for patrol_0:", np.round(obs["patrol_0"], 2))
env.render()

# Play one game with random moves and add up each boat's reward
totals = {a: 0.0 for a in env.possible_agents}
while env.agents:                                   # empty list means the game is over
    actions = {a: np.random.randint(env.n_actions) for a in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
    for a, r in rewards.items():
        totals[a] += r
env.render()
print("episode returns:", {a: round(v, 1) for a, v in totals.items()})

# Now play 200 random games and average the results. This is the baseline.
pat, fis, caught = [], [], []
for ep in range(200):
    env.reset()
    ret_p = ret_f = n_caught = 0
    while env.agents:
        obs, r, *_ , info = env.step({a: np.random.randint(5) for a in env.agents})
        ret_p += np.mean([r[a] for a in env.patrols])
        ret_f += np.mean([r[a] for a in env.fishers])
        n_caught += info["patrol_0"]["caught"]
    pat.append(ret_p); fis.append(ret_f); caught.append(n_caught)
print(f"RANDOM baseline | patrol return {np.mean(pat):6.2f} | "
      f"fisher return {np.mean(fis):6.2f} | fishers caught/ep {np.mean(caught):.2f}")
