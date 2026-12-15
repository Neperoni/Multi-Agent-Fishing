"""
Test the trained boats and watch a game.

Since both teams changed during training, their scores against each other
don't tell you much on their own. So we also play each trained team against
boats that move at random. Then we print one full game so you can watch it.

Run:  python evaluate.py
"""
import numpy as np
import torch
from env import FishingPatrolEnv
from mappo import mlp

# Load the trained actors saved by train.py
env = FishingPatrolEnv()
ckpt = torch.load("actors.pt")
actors = {}
for k in ("patrol", "fisher"):
    actors[k] = mlp(env.obs_dim, env.n_actions)
    actors[k].load_state_dict(ckpt[k])
    actors[k].eval()


def policy(team, kind):
    """Returns a function that picks a move, either at random or with the trained actor."""
    def act(agent, o):
        if kind == "random":
            return np.random.randint(env.n_actions)
        with torch.no_grad():
            logits = actors[team](torch.as_tensor(o))
        return int(torch.distributions.Categorical(logits=logits).sample())
    return act


def run(patrol_kind, fisher_kind, episodes=300, render=False):
    """Play some games and return the average catches and fishing turns per game."""
    pol = {"patrol": policy("patrol", patrol_kind), "fisher": policy("fisher", fisher_kind)}
    caught, fished = [], []
    for ep in range(episodes):
        # Fixed seeds so every matchup starts from the same positions
        obs, _ = env.reset(seed=1000 + ep)
        c = f = 0
        if render: env.render()
        while env.agents:
            acts = {a: pol["patrol" if a in env.patrols else "fisher"](a, obs[a])
                    for a in env.agents}
            obs, r, term, trunc, info = env.step(acts)
            c += info["patrol_0"]["caught"]; f += info["patrol_0"]["fishing"]
            if render: env.render()
        caught.append(c); fished.append(f)
    return np.mean(caught), np.mean(fished)


# fishing-steps/ep is the total for all three fishers, not per fisher
print(f"{'patrol':>8} vs {'fisher':<8} | caught/ep | fishing-steps/ep")
for pk, fk in [("random", "random"), ("trained", "random"),
               ("random", "trained"), ("trained", "trained")]:
    c, f = run(pk, fk)
    print(f"{pk:>8} vs {fk:<8} | {c:9.2f} | {f:8.2f}")

print("\nOne game, trained vs trained  (P patrol, F fisher, ~ fishing spot, * two boats on one cell):\n")
run("trained", "trained", episodes=1, render=True)
