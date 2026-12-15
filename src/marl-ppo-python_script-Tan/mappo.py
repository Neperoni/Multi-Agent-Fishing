"""
PPO for a team of boats (MAPPO).

Each team gets one TeamPPO with two small networks:

    actor:  looks at what one boat sees and gives a probability for each move
    critic: looks at the whole board and guesses how much reward a boat
            will get from here to the end of the game

All boats on a team share the same actor. They still behave differently
because each one sees the board from its own position.

The actor only ever uses the boat's own view, so a trained boat can play on
its own. The critic gets the whole board, but it's only used during training
to help grade moves.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def mlp(inp, out, hidden=64):
    # A small network: input, two hidden layers of 64, output
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


class RolloutBuffer:
    """
    Keeps a record of what happened so we can learn from it later.
    One row per turn, one column per boat on the team.
    """

    def __init__(self, T, N, obs_dim, critic_dim):
        self.obs = np.zeros((T, N, obs_dim), np.float32)       # what each boat saw
        self.cstate = np.zeros((T, N, critic_dim), np.float32) # what the critic saw
        self.actions = np.zeros((T, N), np.int64)              # the move each boat made
        self.logp = np.zeros((T, N), np.float32)               # how likely that move was at the time
        self.values = np.zeros((T, N), np.float32)             # the critic's guess at the time
        self.rewards = np.zeros((T, N), np.float32)
        self.dones = np.zeros((T, N), np.float32)   # 1 if this boat's game ended after this turn
        self.mask = np.zeros((T, N), np.float32)    # 1 if this boat was still playing this turn
        self.t = 0

    def add(self, **kw):
        for k, v in kw.items():
            getattr(self, k)[self.t] = v
        self.t += 1


class TeamPPO:
    def __init__(self, n_agents, obs_dim, state_dim, n_actions,
                 lr=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=4, minibatch=256, ent_coef=0.01, vf_coef=0.5):
        # lr        learning rate
        # gamma     how much future rewards count (0.99 = a reward 50 turns away is worth about 0.6)
        # lam       used when grading moves, see compute_gae
        # clip      the most a move's probability can change in one update (0.2 = 20%)
        # epochs    how many times we go over the same data when learning
        # minibatch how many rows we learn from at once
        # ent_coef  small bonus for keeping some randomness so boats keep trying new moves
        # vf_coef   how much the critic's error counts in the total loss
        self.N = n_agents
        # The critic gets the board plus a one-hot id, so it knows which boat it's judging
        self.critic_dim = state_dim + n_agents
        self.actor = mlp(obs_dim, n_actions)
        self.critic = mlp(self.critic_dim, 1)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) +
                                    list(self.critic.parameters()), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatch = epochs, minibatch
        self.ent_coef, self.vf_coef = ent_coef, vf_coef
        self.ids = np.eye(n_agents, dtype=np.float32)

    def critic_input(self, state):
        # Copy the board once per boat and add that boat's id on the end,
        # e.g. patrol_0 gets [board..., 1, 0] and patrol_1 gets [board..., 0, 1]
        return np.concatenate([np.repeat(state[None], self.N, 0), self.ids], axis=1)

    @torch.no_grad()
    def act(self, obs, state, greedy=False):
        """Pick a move for every boat on the team. No learning happens here."""
        logits = self.actor(torch.as_tensor(obs))
        dist = Categorical(logits=logits)
        # During training we pick moves at random using the actor's probabilities.
        # That randomness is how the boats try new things.
        a = logits.argmax(-1) if greedy else dist.sample()
        cin = self.critic_input(state)
        v = self.critic(torch.as_tensor(cin)).squeeze(-1)
        return a.numpy(), dist.log_prob(a).numpy(), v.numpy(), cin

    def compute_gae(self, buf, last_values):
        """
        Grade every move: was it better or worse than the critic expected?
        A positive number (advantage) means better than expected.

        For one turn the check is:
            reward I got + critic's guess for where I ended up - critic's guess for where I was

        GAE also looks a few turns ahead so the credit for a catch can flow back
        to the moves that set it up. We go backwards through time because each
        turn's grade uses the one after it.
        """
        T = buf.t
        adv = np.zeros((T, self.N), np.float32)
        last = np.zeros(self.N, np.float32)
        for t in reversed(range(T)):
            # For the very last row there's no next row, so use the extra guess we were given
            next_v = last_values if t == T - 1 else buf.values[t + 1]
            # If the boat's game ended here, don't look past it
            not_done = 1.0 - buf.dones[t]
            delta = buf.rewards[t] + self.gamma * next_v * not_done - buf.values[t]
            last = delta + self.gamma * self.lam * not_done * last
            adv[t] = last
        # What the critic should have guessed. We train the critic toward this.
        returns = adv + buf.values[:T]
        return adv, returns

    def update(self, buf, last_values):
        """Learn from the buffer: good moves get more likely, bad ones less likely."""
        adv, ret = self.compute_gae(buf, last_values)

        # Drop rows where the boat was already out (e.g. a fisher that got caught),
        # then flatten everything into one long list of rows
        m = buf.mask[:buf.t].reshape(-1).astype(bool)
        flat = lambda x: x[:buf.t].reshape(-1, *x.shape[2:])[m]
        obs = torch.as_tensor(flat(buf.obs))
        cin = torch.as_tensor(flat(buf.cstate))
        act = torch.as_tensor(flat(buf.actions))
        old_logp = torch.as_tensor(flat(buf.logp))
        adv = torch.as_tensor(adv.reshape(-1)[m])
        ret = torch.as_tensor(ret.reshape(-1)[m])
        # Rescale the grades so the step size doesn't depend on how big the rewards are
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(obs)
        stats = []
        for _ in range(self.epochs):
            for idx in torch.randperm(n).split(self.minibatch):
                dist = Categorical(logits=self.actor(obs[idx]))
                logp = dist.log_prob(act[idx])
                # How much more (or less) likely is this move now than when we made it?
                # 1.3 means 30% more likely.
                ratio = torch.exp(logp - old_logp[idx])
                # The PPO part: push good moves up and bad moves down, but stop
                # once the change goes past 20%. This stops one update from
                # wrecking a policy that was working.
                s1 = ratio * adv[idx]
                s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv[idx]
                pi_loss = -torch.min(s1, s2).mean()
                # Critic: get its guesses closer to what actually happened
                v_loss = (self.critic(cin[idx]).squeeze(-1) - ret[idx]).pow(2).mean()
                # Entropy is how spread out the move probabilities are. We give
                # a small bonus for it so the boats don't stop exploring too early.
                entropy = dist.entropy().mean()
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                # Cap the size of each update in case one batch is unusual
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) +
                                         list(self.critic.parameters()), 0.5)
                self.opt.step()
                stats.append((pi_loss.item(), v_loss.item(), entropy.item()))
        return np.mean(stats, axis=0)
