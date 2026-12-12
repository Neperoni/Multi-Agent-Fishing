#training/ppo.py
"""PPO update for one team.

Overview of one training iteration (see tools/train_ppo.py):

1. Rollout: both teams play `horizon` steps in `num_envs` games at once,
   using their current weights. We store states, observation histories, raw
   actions, log-probs, rewards and done flags.
2. For each learning team, separately:
   a. The critic estimates a value for every stored state.
   b. Generalized advantage estimation (GAE) works out, for each step, how
      much better the outcome was than the critic expected (the advantage),
      and the target the critic should have predicted (the return).
   c. Several epochs of minibatch gradient steps on the clipped PPO loss:
        policy loss  - push up the probability of actions with positive
                       advantage, but clip the ratio new/old probability to
                       [1 - eps, 1 + eps] so one update can't move too far
        value loss   - make the critic predict the returns
        entropy      - a small bonus for staying random, so agents keep
                       exploring
Each boat gets its own advantage from its own reward (the patrols' landing
penalty is already shared equally by all patrols in the environment). With
team_reward=True, rewards are summed over the team instead and every boat on
the team gets the same advantage.

The actor sees a stack of the last k observations (the history). The critic
sees the full game state, so it doesn't need history.
"""
from typing import NamedTuple, Dict, Any
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multiagent_fishing.brains.ppo_brain import PPOBrain


class PPOConfig(NamedTuple):
    gamma: float = 0.99            # discount: how much future reward counts
    gae_lambda: float = 0.95       # GAE smoothing between short- and long-term estimates
    clip_eps: float = 0.2          # PPO clipping range for the probability ratio
    vf_coef: float = 0.5           # weight of the critic's loss
    ent_coef: float = 0.01         # weight of the exploration bonus
    lr: float = 3e-4               # Adam learning rate
    max_grad_norm: float = 0.5     # gradient clipping
    update_epochs: int = 4         # passes over each batch of experience
    num_minibatches: int = 8       # batch is split into this many minibatches per pass
    reward_scale: float = 0.1      # rewards are multiplied by this (keeps critic targets small)
    team_reward: bool = False      # True: every boat learns from the team total instead of its own reward


def make_optimizer(cfg: PPOConfig):
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """rewards, values: (H, E, A); dones: (H, E); last_value: (E, A) value after the last step.
    Works backwards in time. Where a game ended (done), nothing is bootstrapped past it."""
    dones = dones.reshape(dones.shape + (1,) * (rewards.ndim - dones.ndim))
    def step(carry, x):
        adv_next, v_next = carry
        r, v, d = x
        not_done = 1.0 - d
        delta = r + gamma * v_next * not_done - v
        adv = delta + gamma * lam * not_done * adv_next
        return (adv, v), adv

    init = (jnp.zeros_like(last_value), last_value)
    _, advantages = jax.lax.scan(step, init, (rewards, values, dones.astype(jnp.float32)), reverse=True)
    return advantages, advantages + values


def make_update_fn(brain: PPOBrain, cfg: PPOConfig):
    """Returns a jitted update(params, opt_state, traj, final_states, key) for one team."""
    team = brain.team
    optimizer = make_optimizer(cfg)

    values_over_batch = jax.vmap(jax.vmap(brain.value, (None, 0)), (None, 0))   # (H, E, A)
    eval_batch = jax.vmap(brain.evaluate, (None, 0, 0))                        # (B, A)
    value_batch = jax.vmap(brain.value, (None, 0))                             # (B, A)
    active_batch = jax.vmap(brain.active_mask)                                 # (B, A)

    def loss_fn(params, mb):
        log_prob, entropy = eval_batch(params, mb["hist"], mb["raw"])
        active = active_batch(mb["state"]).astype(jnp.float32)
        denom = jnp.maximum(active.sum(), 1.0)

        adv = mb["adv"]                                         # (B, A)
        mean = (adv * active).sum() / denom
        std = jnp.sqrt((((adv - mean) ** 2) * active).sum() / denom)
        adv = (adv - mean) / (std + 1e-8)                       # normalise over active boats in the minibatch

        log_ratio = log_prob - mb["old_log_prob"]
        ratio = jnp.exp(log_ratio)
        surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv)
        policy_loss = -(surrogate * active).sum() / denom

        value = value_batch(params, mb["state"])
        value_loss = 0.5 * jnp.mean((value - mb["ret"]) ** 2)

        ent = (entropy * active).sum() / denom
        total = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * ent

        approx_kl = (((ratio - 1.0) - log_ratio) * active).sum() / denom
        clip_frac = ((jnp.abs(ratio - 1.0) > cfg.clip_eps) * active).sum() / denom
        return total, {"policy_loss": policy_loss, "value_loss": value_loss, "entropy": ent,
                       "approx_kl": approx_kl, "clip_frac": clip_frac}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def update(params, opt_state, traj: Dict[str, Any], final_states, key):
        states = traj["state"]
        rewards = traj["rewards"][team] * cfg.reward_scale                    # per boat, (H, E, A)
        if cfg.team_reward:
            rewards = jnp.broadcast_to(rewards.sum(axis=-1, keepdims=True), rewards.shape)
        dones = traj["done"]

        # a. critic values, b. advantages and returns
        values = values_over_batch(params, states)
        last_value = jax.vmap(brain.value, (None, 0))(params, final_states)
        advantages, returns = compute_gae(rewards, values, dones, last_value, cfg.gamma, cfg.gae_lambda)

        # flatten time and games into one batch
        H, E = dones.shape
        flat = lambda x: x.reshape((H * E,) + x.shape[2:])
        batch = {
            "state": jax.tree_util.tree_map(flat, states),
            "hist": flat(traj["hist"][team]),                  # actor input, (H*E, k, A, d)
            "raw": flat(traj["raw_actions"][team]),
            "old_log_prob": flat(traj["log_probs"][team]),
            "adv": flat(advantages),
            "ret": flat(returns),
        }
        n = H * E
        mb_size = n // cfg.num_minibatches

        # c. epochs x minibatches of gradient steps
        def epoch(carry, k):
            params, opt_state = carry
            perm = jax.random.permutation(k, n)[: mb_size * cfg.num_minibatches]
            perm = perm.reshape(cfg.num_minibatches, mb_size)

            def minibatch(carry, idx):
                params, opt_state = carry
                mb = jax.tree_util.tree_map(lambda x: x[idx], batch)
                (_, metrics), grads = grad_fn(params, mb)
                updates, opt_state = optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return (params, opt_state), metrics

            return jax.lax.scan(minibatch, (params, opt_state), perm)

        (params, opt_state), metrics = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(key, cfg.update_epochs))
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        metrics["value_mean"] = values.mean()
        metrics["std"] = jnp.exp(params["log_std"]).mean()
        return params, opt_state, metrics

    return optimizer, jax.jit(update)


# ----------------------------------------------------------------------------
# Saving and loading weights
# ----------------------------------------------------------------------------
def save_params(path, params: dict, meta: dict = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"params": jax.device_get(params), "meta": meta or {}}, f)
    return path


def load_params(path) -> dict:
    """Returns {"params": {team: params}, "meta": {...}}."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    data["params"] = jax.tree_util.tree_map(jnp.asarray, data["params"])
    return data