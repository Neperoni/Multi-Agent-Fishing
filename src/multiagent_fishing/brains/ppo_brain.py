"""PPO brains for the JAX simulation.

Each team (poachers, patrols) gets its own PPOBrain with its own networks:

* an **actor**, which turns what one boat has seen recently into a random action, and
* a **critic**, which looks at the full game state (both teams) and estimates
  how much reward each boat can still expect. The critic is only used during
  training ("centralized critic"); boats act on their own observations only.

The actor sees a stack of the last `k_frames` observations for each boat
(oldest first). With k_frames=1 this is just the current observation.

All boats on a team share the same actor weights. Each boat still behaves
differently because it sees different things.

The brain plugs into the rollout through
``get_action_jax(params, hist, cfg, rng) -> BrainOutput``, where ``hist`` is
the boat history of shape (k, A, d).
"""
from typing import Any, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn

from multiagent_fishing.brains.abstract_brain import AbstractBrain, BrainOutput
from multiagent_fishing.jax_sim.env import EnvConfig, EnvState, FishingEnv, POACHER, PATROL
from multiagent_fishing.jax_sim.maps import JaxLayers, _jax_cell_index, jax_nav_to_specific_port

LOG_2PI = jnp.log(2.0 * jnp.pi)


# ----------------------------------------------------------------------------
# Settings for what a boat can see
# ----------------------------------------------------------------------------
class ObsConfig(NamedTuple):
    poacher_sight_km: float = 10.0   # fishing boats see patrols within this range
    patrol_sight_km: float = 50.0    # patrol radar range; same as the basic patrol brain (README says 20 km)
    k_opponents: int = 3             # how many nearest opponents go into the observation
    k_teammates: int = 3             # how many nearest teammates go into the observation
    communication: bool = True       # share sightings and positions within a team (ablation switch)


# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    """Two hidden layers with tanh, the usual PPO choice."""
    out_dim: int
    hidden: int = 128
    out_scale: float = 1.0           # small for the actor so early actions are near-random

    @nn.compact
    def __call__(self, x):
        init = nn.initializers.orthogonal
        x = nn.tanh(nn.Dense(self.hidden, kernel_init=init(jnp.sqrt(2.0)))(x))
        x = nn.tanh(nn.Dense(self.hidden, kernel_init=init(jnp.sqrt(2.0)))(x))
        return nn.Dense(self.out_dim, kernel_init=init(self.out_scale))(x)


# ----------------------------------------------------------------------------
# Probability helpers
# ----------------------------------------------------------------------------
def gaussian_logp(x, mean, std):
    """Log-probability of x under independent Gaussians, summed over the last axis."""
    z = (x - mean) / std
    return jnp.sum(-0.5 * z ** 2 - jnp.log(std) - 0.5 * LOG_2PI, axis=-1)


def gaussian_entropy(std):
    return jnp.sum(jnp.log(std) + 0.5 * (LOG_2PI + 1.0), axis=-1)


def bernoulli_logp(x, logit):
    return x * jax.nn.log_sigmoid(logit) + (1.0 - x) * jax.nn.log_sigmoid(-logit)


def bernoulli_entropy(logit):
    p = jax.nn.sigmoid(logit)
    return -(p * jax.nn.log_sigmoid(logit) + (1.0 - p) * jax.nn.log_sigmoid(-logit))


# ----------------------------------------------------------------------------
# Observation helpers
# ----------------------------------------------------------------------------
def _relative_slots(sx, sy, ox, oy, visible, k, far_km, o_speed=None):
    """For each 'self' boat, describe its k nearest visible 'other' boats.

    sx, sy: (A,) self positions; ox, oy: (B,) other positions
    visible: (A, B) bool, which others each self boat knows about
    o_speed: optional (B,) speed of the others as a fraction of their top speed
             (radar shows how fast a boat moves; a slow fishing boat is probably fishing)
    Returns (A, k * 4) or (A, k * 5): per slot [dir_x, dir_y, distance (0-1), present flag(, speed)].
    Empty slots are all zeros.
    """
    dx = ox[None, :] - sx[:, None]
    dy = oy[None, :] - sy[:, None]
    d = jnp.hypot(dx, dy)
    d_masked = jnp.where(visible, d, jnp.inf)
    k = min(k, ox.shape[0])
    _, idx = jax.lax.top_k(-d_masked, k)                       # (A, k) nearest first
    take = lambda a: jnp.take_along_axis(a, idx, axis=1)
    sel_dx, sel_dy, sel_d = take(dx), take(dy), take(d)
    present = jnp.isfinite(take(d_masked))
    safe_d = jnp.maximum(sel_d, 1e-6)
    cols = [sel_dx / safe_d, sel_dy / safe_d, jnp.minimum(sel_d / far_km, 1.0), jnp.ones_like(sel_d)]
    if o_speed is not None:
        cols.append(jnp.take(o_speed, idx))
    slots = jnp.stack(cols, axis=-1) * present[..., None]
    return slots.reshape(sx.shape[0], k * len(cols))


# ----------------------------------------------------------------------------
# The PPO brain
# ----------------------------------------------------------------------------
class PPOBrain(AbstractBrain):
    """One team's PPO agent.

    Raw actions sampled by the actor:
      * poachers: [dir_x, dir_y, speed, fish]  (3 Gaussian + 1 Bernoulli)
      * patrols:  [dir_x, dir_y, speed]        (3 Gaussian)
    They are converted to the simulator's [heading, speed 0-1, fishing 0/1].
    A direction vector is used instead of an angle, because an angle jumps
    from 2*pi back to 0, which is hard for a network to learn.

    The actor's input is the last k_frames observations of each boat,
    flattened per boat. The critic uses the full game state and no history.
    """

    uses_history = True   # the rollout passes history, not raw state, to get_action_jax

    def __init__(self, env: FishingEnv, team: str, obs_cfg: ObsConfig = ObsConfig(),
                 hidden: int = 128, k_frames: int = 1):
        assert team in (POACHER, PATROL)
        assert k_frames >= 1
        self.env = env
        self.team = team
        self.obs_cfg = obs_cfg
        self.has_fish = team == POACHER
        self.n_cont = 3
        self.raw_dim = self.n_cont + (1 if self.has_fish else 0)
        self.k_frames = k_frames
        # Per-boat observation width, measured once from a real state.
        example = env.reset(jax.random.PRNGKey(0))
        self.obs_dim = self.observe(example).shape[-1]
        self.actor = MLP(self.raw_dim, hidden, out_scale=0.01)   # input width comes from init
        n = env.cfg.num_poachers if team == POACHER else env.cfg.num_patrols
        self.critic = MLP(n, hidden, out_scale=1.0)              # one value per boat, from the full game state

    # ------------------------------------------------------------ sizes
    @property
    def num_agents(self) -> int:
        cfg = self.env.cfg
        return cfg.num_poachers if self.team == POACHER else cfg.num_patrols

    # ------------------------------------------------------------ observations
    def observe(self, state: EnvState) -> jax.Array:
        """What each boat on this team can see. Shape (num_agents, obs_dim)."""
        env, oc, cfg = self.env, self.obs_cfg, self.env.cfg
        p, q, g = state.poachers, state.patrols, env.map_data
        p_feat, q_feat = env._self_features(state)              # own position, heading, speed, cargo, fish under the boat
        t_frac = jnp.full((self.num_agents, 1), state.t / cfg.max_steps)

        if self.team == POACHER:
            sx, sy, s_active, own = p.x, p.y, p.active, p_feat
            ox, oy, o_active = q.x, q.y, q.active
            o_speed = q.speed / cfg.patrol_max_speed
            sight = oc.poacher_sight_km
            # Navigation home: flow direction and water distance to the boat's own home port
            home = jax_nav_to_specific_port(g, p.home_port, p.x, p.y)      # (N, 3): distance, dir_x, dir_y
            nav = jnp.stack([
                home[:, 1],
                home[:, 2],
                jnp.minimum(home[:, 0] / env.scale, 1.0),
            ], axis=-1)
            own = jnp.concatenate([own, nav], axis=-1)
        else:
            sx, sy, s_active, own = q.x, q.y, q.active, q_feat
            ox, oy, o_active = p.x, p.y, p.active & (p.detained == 0)   # boats held in port are ignored
            o_speed = p.speed / cfg.poacher_max_speed
            sight = oc.patrol_sight_km

        # Opponents each boat can see with its own eyes or radar
        d = jnp.hypot(ox[None, :] - sx[:, None], oy[None, :] - sy[:, None])
        own_view = (d <= sight) & s_active[:, None] & o_active[None, :]
        if oc.communication:
            # Teammates share sightings: an opponent seen by anyone on the team is known to everyone
            team_view = own_view.any(axis=0)
            opp_visible = jnp.broadcast_to(team_view[None, :], own_view.shape)
        else:
            opp_visible = own_view
        opp_slots = _relative_slots(sx, sy, ox, oy, opp_visible, oc.k_opponents, far_km=5 * sight, o_speed=o_speed)

        # Teammates' positions (only known through communication)
        A = sx.shape[0]
        if A > 1:
            mate_visible = (~jnp.eye(A, dtype=bool)) & s_active[None, :] & s_active[:, None]
            if not oc.communication:
                mate_visible = jnp.zeros_like(mate_visible)
            mate_slots = _relative_slots(sx, sy, sx, sy, mate_visible, oc.k_teammates, far_km=5 * sight)
        else:
            mate_slots = jnp.zeros((A, 0))

        return jnp.concatenate([own, t_frac, opp_slots, mate_slots], axis=-1)

    def global_obs(self, state: EnvState) -> jax.Array:
        """Everything about the game, for the centralized critic. Shape (G,)."""
        env, p = self.env, state.poachers
        p_feat, q_feat = env._self_features(state)
        # how far each fishing boat is from its own home port (by water), so the critic can value its fish
        home = jax_nav_to_specific_port(env.map_data, p.home_port, p.x, p.y)
        home_d = jnp.minimum(home[:, 0] / env.scale, 1.0)
        return jnp.concatenate([p_feat.reshape(-1), home_d, q_feat.reshape(-1),
                                jnp.array([state.t / env.cfg.max_steps])])

    def active_mask(self, state: EnvState) -> jax.Array:
        """Boats whose actions count in the PPO loss (a boat held in port after a capture has no say)."""
        if self.team == POACHER:
            return state.poachers.active & (state.poachers.detained == 0)
        return state.patrols.active

    # ------------------------------------------------------------ history
    def new_history(self, state: EnvState) -> jax.Array:
        """Start a window by filling every slot with the current observation. Shape (k, A, d)."""
        obs = self.observe(state)
        return jnp.broadcast_to(obs[None], (self.k_frames,) + obs.shape)

    def push_history(self, hist: jax.Array, next_state: EnvState, done) -> jax.Array:
        """Slide the window forward by one frame.

        next_state must already be post-reset, so when `done` is True the
        observation comes from the new episode and the window is refilled with
        it, instead of mixing frames across episodes. `done` is a scalar bool
        for one game (this runs under vmap).
        """
        obs = self.observe(next_state)
        pushed = jnp.concatenate([hist[1:], obs[None]], axis=0)
        fresh = jnp.broadcast_to(obs[None], hist.shape)
        return jnp.where(done, fresh, pushed)

    @staticmethod
    def _flatten_history(hist: jax.Array) -> jax.Array:
        """(k, A, d) -> (A, k*d). Each boat gets its own window of the last k frames."""
        return jnp.transpose(hist, (1, 0, 2)).reshape(hist.shape[1], -1)

    # ------------------------------------------------------------ parameters
    def init(self, key: jax.Array) -> dict:
        """Fresh random weights. The params dict is what the rollout passes back in as `params`."""
        example = self.env.reset(jax.random.PRNGKey(0))       # only used to get input sizes
        ka, kc = jax.random.split(key)
        x = self._flatten_history(self.new_history(example))
        return {
            "actor": self.actor.init(ka, x),
            "critic": self.critic.init(kc, self.global_obs(example)[None, :]),
            "log_std": jnp.full((self.n_cont,), -0.5),   # starting exploration noise, std ~ 0.6
        }

    # ------------------------------------------------------------ policy
    def _policy(self, params, hist):
        """hist: (k, A, d) observation history for one game."""
        out = self.actor.apply(params["actor"], self._flatten_history(hist))
        mean = out[:, :self.n_cont]
        fish_logit = out[:, self.n_cont] if self.has_fish else None
        std = jnp.exp(params["log_std"])
        return mean, std, fish_logit

    def _to_sim_action(self, raw):
        heading = jnp.arctan2(raw[:, 0], raw[:, 1])   # env moves x by sin(h), y by cos(h)
        speed = jax.nn.sigmoid(raw[:, 2])            # squash to 0-1
        cols = [heading, speed] + ([raw[:, 3]] if self.has_fish else [])
        return jnp.stack(cols, axis=-1)

    def get_action_jax(self, params: Any, hist: jax.Array, cfg: EnvConfig, rng: jax.Array) -> BrainOutput:
        """Sample one action per boat from this game's history. Called inside the rollout for every game in parallel."""
        mean, std, fish_logit = self._policy(params, hist)
        k_cont, k_fish = jax.random.split(rng)
        cont = mean + std * jax.random.normal(k_cont, mean.shape)
        log_prob = gaussian_logp(cont, mean, std)
        raw = cont
        if self.has_fish:
            fish = jax.random.bernoulli(k_fish, jax.nn.sigmoid(fish_logit)).astype(jnp.float32)
            log_prob = log_prob + bernoulli_logp(fish, fish_logit)
            raw = jnp.concatenate([cont, fish[:, None]], axis=-1)
        return BrainOutput(action=self._to_sim_action(raw), log_prob=log_prob, raw_action=raw)

    def get_action_greedy(self, params: Any, hist: jax.Array, cfg: EnvConfig, rng: jax.Array) -> BrainOutput:
        """Most likely action, no randomness. Useful for evaluation and demos."""
        mean, std, fish_logit = self._policy(params, hist)
        raw = mean
        if self.has_fish:
            raw = jnp.concatenate([mean, (fish_logit > 0).astype(jnp.float32)[:, None]], axis=-1)
        zeros = jnp.zeros(mean.shape[0])
        return BrainOutput(action=self._to_sim_action(raw), log_prob=zeros, raw_action=raw)

    def evaluate(self, params, hist: jax.Array, raw: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Re-score stored raw actions under (possibly updated) weights.
        hist: (k, A, d) history the actor saw. Returns per-boat log-probabilities
        and entropies, each shape (num_agents,)."""
        mean, std, fish_logit = self._policy(params, hist)
        cont = raw[:, :self.n_cont]
        log_prob = gaussian_logp(cont, mean, std)
        entropy = jnp.broadcast_to(gaussian_entropy(std), log_prob.shape)
        if self.has_fish:
            log_prob = log_prob + bernoulli_logp(raw[:, self.n_cont], fish_logit)
            entropy = entropy + bernoulli_entropy(fish_logit)
        return log_prob, entropy

    def value(self, params, state: EnvState) -> jax.Array:
        """The critic's estimate of each boat's future reward, from the full game state. Shape (num_agents,)."""
        return self.critic.apply(params["critic"], self.global_obs(state)[None, :])[0]

    # ------------------------------------------------------------ old interface
    def get_action(self, obs):
        raise NotImplementedError("PPOBrain only runs inside the JAX simulation (get_action_jax).")