"""TarMAC brain: PPOBrain plus learned attention-based messages between teammates.

Each boat sends a message vector with a key, and each boat attends over its
teammates' keys to decide how much of each message to read. The messages are
appended to the observation history that the actor sees. The critic is unchanged.

Messages are computed from each boat's current observation (the newest frame
in its history). The actor sees the full history plus the messages.
"""
from typing import Any

import jax
import jax.numpy as jnp
import flax.linen as nn

from multiagent_fishing.brains.ppo_brain import PPOBrain, ObsConfig
from multiagent_fishing.jax_sim.env import EnvConfig, EnvState, FishingEnv, POACHER, PATROL


class TarMACComm(nn.Module):
    """Attention-based message passing within one team, for one time step."""
    msg_dim: int = 8
    key_dim: int = 8

    @nn.compact
    def __call__(self, base):                           # base: (A, obs_dim)
        A = base.shape[0]
        if A == 1:                                      # no teammates to hear from
            return jnp.zeros((1, self.msg_dim))
        keys = nn.Dense(self.key_dim)(base)             # what each boat is about
        values = nn.Dense(self.msg_dim)(base)           # what each boat tells others
        query = nn.Dense(self.key_dim)(base)            # what each boat wants to hear about
        scores = query @ keys.T / jnp.sqrt(float(self.key_dim))
        scores = jnp.where(jnp.eye(A, dtype=bool), -1e9, scores)   # never attend to self
        attn = jax.nn.softmax(scores, axis=-1)
        return attn @ values                            # (A, msg_dim)


class TarMACBrain(PPOBrain):
    """PPOBrain whose actor also receives a TarMAC message for each boat."""

    def __init__(self, env: FishingEnv, team: str, obs_cfg: ObsConfig = ObsConfig(),
                 hidden: int = 128, k_frames: int = 1, msg_dim: int = 8, key_dim: int = 8):
        super().__init__(env, team, obs_cfg, hidden, k_frames=k_frames)
        self.msg_dim = msg_dim
        self.comm = TarMACComm(msg_dim=msg_dim, key_dim=key_dim)
        # self.actor from the base class already infers its input width at init,
        # so the actor input can be wider (history + messages) without rebuilding it.

    def _actor_input(self, params, hist: jax.Array):
        """hist: (k, A, d). Returns the flattened history plus one message per boat."""
        current = hist[-1]                                        # newest frame, (A, d)
        msgs = self.comm.apply(params["comm"], current)           # (A, msg_dim)
        return jnp.concatenate([self._flatten_history(hist), msgs], axis=-1)

    def init(self, key: jax.Array) -> dict:
        example = self.env.reset(jax.random.PRNGKey(0))
        ka, kc, kcomm = jax.random.split(key, 3)
        hist = self.new_history(example)
        params = {
            "critic": self.critic.init(kc, self.global_obs(example)[None, :]),
            "log_std": jnp.full((self.n_cont,), -0.5),
            "comm": self.comm.init(kcomm, hist[-1]),
        }
        params["actor"] = self.actor.init(ka, self._actor_input(params, hist))
        return params

    def _policy(self, params, hist: jax.Array):
        out = self.actor.apply(params["actor"], self._actor_input(params, hist))
        mean = out[:, :self.n_cont]
        fish_logit = out[:, self.n_cont] if self.has_fish else None
        std = jnp.exp(params["log_std"])
        return mean, std, fish_logit