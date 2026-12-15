"""
Train both teams at the same time.

Each iteration we play 1024 turns (about 20 games back to back), then each
team learns from what happened. Then we do it again.

The teams are playing against each other, so when one gets better the other
one's job gets harder. Don't expect the numbers to go up in a straight line.
They usually go back and forth.

Run:  python train.py --iters 300
"""
import argparse
import numpy as np
import torch
from env import FishingPatrolEnv
from mappo import TeamPPO, RolloutBuffer

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=300)
p.add_argument("--steps", type=int, default=1024, help="turns to play before each update")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)

env = FishingPatrolEnv()
teams = {"patrol": env.patrols, "fisher": env.fishers}
# One learner per team. The two teams don't share anything.
learners = {k: TeamPPO(len(v), env.obs_dim, env.state_dim, env.n_actions)
            for k, v in teams.items()}

obs, _ = env.reset(seed=args.seed)
alive = {a: True for a in env.possible_agents}
# These three are only for printing progress
ep_ret = {k: 0.0 for k in teams}
ep_caught = 0
history = []

for it in range(1, args.iters + 1):
    # Start each iteration with an empty buffer. PPO only learns from games
    # played with the current version of the networks, so old data is thrown out.
    bufs = {k: RolloutBuffer(args.steps, len(v), env.obs_dim, learners[k].critic_dim)
            for k, v in teams.items()}
    finished = []   # scores from games that ended this iteration

    for t in range(args.steps):
        # Each team picks moves for its boats
        state = env.state()
        actions, step_data = {}, {}
        for k, members in teams.items():
            o = np.stack([obs[a] for a in members])
            a, logp, v, cin = learners[k].act(o, state)
            # Save this now. We'll add the reward once we know it.
            step_data[k] = dict(obs=o, cstate=cin, actions=a, logp=logp, values=v,
                                mask=np.array([alive[m] for m in members], np.float32))
            # Only boats still in the game get to move
            for i, m in enumerate(members):
                if alive[m]:
                    actions[m] = int(a[i])

        # Play the turn
        obs, rew, term, trunc, info = env.step(actions)
        episode_over = not env.agents
        ep_caught += info["patrol_0"]["caught"]

        # Write the turn into each team's buffer
        for k, members in teams.items():
            r = np.array([rew[m] for m in members], np.float32)
            # A boat counts as done if it just got caught, the game ended,
            # or it was already out from an earlier turn
            d = np.array([term[m] or trunc[m] or not alive[m] for m in members], np.float32)
            bufs[k].add(**step_data[k], rewards=r, dones=d)
            ep_ret[k] += r.mean()

        # Update who's still in the game. We do this after saving the turn
        # so a fisher caught this turn is still counted as having played it.
        for a in env.possible_agents:
            alive[a] = alive[a] and not term[a]

        # Game over: save the score and start a new game right away
        if episode_over:
            finished.append((ep_ret["patrol"], ep_ret["fisher"], ep_caught))
            obs, _ = env.reset()
            alive = {a: True for a in env.possible_agents}
            ep_ret = {k: 0.0 for k in teams}
            ep_caught = 0

    # The last turn usually lands in the middle of a game, so ask the critic
    # how good the current position looks. compute_gae needs it for the last row.
    state = env.state()
    losses = {}
    for k, members in teams.items():
        o = np.stack([obs[a] for a in members])
        _, _, last_v, _ = learners[k].act(o, state)
        losses[k] = learners[k].update(bufs[k], last_v)

    # Print progress every 10 iterations
    # eps = games finished, ret = average score per game, caught/ep = catches per game,
    # ent = how random each team still is (about 1.61 is fully random, 0 is always the same move)
    if finished:
        pr, fr, c = np.mean(finished, axis=0)
        history.append((it, pr, fr, c))
        if it % 10 == 0 or it == 1:
            print(f"iter {it:4d} | eps {len(finished):3d} | patrol ret {pr:7.2f} | "
                  f"fisher ret {fr:7.2f} | caught/ep {c:4.2f} | "
                  f"ent P {losses['patrol'][2]:.2f} F {losses['fisher'][2]:.2f}")

# Only the actors are saved. That's all you need to play. The critics were just for training.
torch.save({k: l.actor.state_dict() for k, l in learners.items()}, "actors.pt")
np.savetxt("history.csv", np.array(history), delimiter=",",
           header="iter,patrol_return,fisher_return,caught_per_ep", comments="")
print("saved actors.pt and history.csv")
