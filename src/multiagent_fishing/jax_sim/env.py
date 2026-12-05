import jax
import jax.numpy as jnp
from typing import NamedTuple, Dict

# Explicitly import your JaxMap container and map lookups
from .maps import JaxMap, JaxLayers, _jax_cell_index

# Maintain your exact simulation constants
POACHER = "poacher"
PATROL = "patrol"


class EnvConfig(NamedTuple):
    num_poachers: int = 8
    num_patrols: int = 3
    dt: float = 0.25                    # hours per step
    max_steps: int = 1000
    poacher_max_speed: float = 20.0
    poacher_fishing_speed: float = 3.0  # speed cap while fishing
    poacher_max_cargo: float = 100.0    # matches simulation/vessels.py
    patrol_max_speed: float = 45.0
    catch_radius_km: float = 2.0        # a patrol this close stops (inspects) a fishing boat
    dock_radius_km: float = 5.0         # a fishing boat this close to its home port lands its catch (one full-speed step)

    # ---- Rewards
    reward_cargo: float = 1.0           # fishing team: + per unit of fish landed at the home port (F)
    reward_caught: float = 10.0         # fishing team: - when caught with fish on board (C)
    risk_r: float = 0.0                 # fishing team: extra - R x F when caught with F fish on board (risk tolerance;
                                        # R < 1 = boats take more risks, R > 1 = boats take fewer; 0 = off)
    reward_apprehension: float = 10.0   # patrol team: + per capture
    penalty_empty_stop: float = 2.0     # patrol team: - for stopping a boat with no fish on board (S)
    patrol_landing_penalty: float = 1.0 # patrol team: - this x the fish landed whenever a fishing boat lands (F)
    reward_harvest: float = 0.0         # optional shaping: fishing team + per unit of fish caught at sea (off by default)

    # ---- Rules
    catch_requires_cargo: bool = True   # only boats with fish on board can be caught; empty boats are released
    detain_steps: int = 0               # optional: steps a caught boat waits in port before moving again (off by default)


class PoacherState(NamedTuple):
    x: jax.Array; y: jax.Array; heading: jax.Array; speed: jax.Array
    active: jax.Array; cargo: jax.Array; fishing: jax.Array
    caught: jax.Array      # True only on the step a boat is caught
    home_port: jax.Array   # index of the boat's home port (changes to a random port after each capture)
    home_x: jax.Array; home_y: jax.Array   # position of the home port
    captures: jax.Array    # times each boat has been caught this game
    detained: jax.Array    # steps left waiting in port after a capture (only used if detain_steps > 0)
    landed: jax.Array      # total fish each boat has landed this game


class PatrolState(NamedTuple):
    x: jax.Array; y: jax.Array; heading: jax.Array; speed: jax.Array; active: jax.Array


class EnvState(NamedTuple):
    t: jax.Array
    poachers: PoacherState
    patrols: PatrolState
    key: jax.Array         # random key, used to pick respawn ports


def _wrap(h):
    return jnp.mod(h, 2 * jnp.pi)


class FishingEnv:
    """A pure physical simulation sandbox.

    Game rules:
      * Fishing boats spawn at a random port, which becomes their home port.
      * Fishing slows a boat to `poacher_fishing_speed`; fish are caught at a rate
        proportional to the local fish density.
      * A boat within `dock_radius_km` of its home port lands all its fish:
        fishing team +F, patrol team -F (F = fish landed).
      * A patrol within `catch_radius_km` of a fishing boat stops it. With fish on
        board the boat is caught: fishing team -(C + R x fish on board), patrol team +reward, the catch is
        seized and the boat respawns at a random port, which becomes its new home
        port. With no fish on board it is released and the patrol team pays -S.
      * Boats are never removed: land and the map edge block movement for that step.
    """
    # Renamed 'grid: Any' to 'map_data: JaxMap' for strict type clarity
    def __init__(self, cfg: EnvConfig, map_data: JaxMap):
        self.cfg = cfg
        self.map_data = map_data  # Stored explicitly as map_data

        # Pull map configurations directly from the static map properties
        width_km = map_data.width_km
        height_km = map_data.height_km
        self.scale = max(width_km, height_km)

        self.cx = width_km / 2
        self.cy = height_km / 2

    def reset(self, key: jax.Array) -> EnvState:
        cfg, g = self.cfg, self.map_data
        N, M = cfg.num_poachers, cfg.num_patrols
        n_ports = g.ports_xy.shape[0]
        kp, kb, kph, kbh, k_next = jax.random.split(key, 5)

        # Boats spawn at random ports; a fishing boat's spawn port is its home port
        home = jax.random.randint(kp, (N,), 0, n_ports)
        px, py = g.ports_xy[home, 0], g.ports_xy[home, 1]
        b_ports = jax.random.randint(kb, (M,), 0, n_ports)
        bx, by = g.ports_xy[b_ports, 0], g.ports_xy[b_ports, 1]

        ph = jax.random.uniform(kph, (N,), minval=0.0, maxval=2 * jnp.pi)
        bh = jax.random.uniform(kbh, (M,), minval=0.0, maxval=2 * jnp.pi)

        return EnvState(
            t=jnp.zeros((), jnp.int32),
            poachers=PoacherState(px, py, ph, jnp.zeros(N), jnp.ones(N, bool), jnp.zeros(N), jnp.zeros(N, bool),
                                  jnp.zeros(N, bool), home, px, py, jnp.zeros(N, jnp.int32),
                                  jnp.zeros(N, jnp.int32), jnp.zeros(N)),
            patrols=PatrolState(bx, by, bh, jnp.zeros(M), jnp.ones(M, bool)),
            key=k_next,
        )

    def step(self, s: EnvState, actions: Dict[str, jax.Array]):
        cfg, g, dt = self.cfg, self.map_data, self.cfg.dt
        p, q = s.poachers, s.patrols
        key, k_respawn = jax.random.split(s.key)

        # ---- Kinematics: Poachers
        a_p = actions[POACHER]
        free = p.active & (p.detained == 0)          # boats waiting in port after a capture can't act
        fishing = jnp.where(free, a_p[:, 2] > 0.5, False)
        p_heading = jnp.where(free, _wrap(a_p[:, 0]), p.heading)
        vmax = jnp.where(fishing, cfg.poacher_fishing_speed, cfg.poacher_max_speed)
        p_speed = jnp.where(free, jnp.clip(a_p[:, 1], 0.0, 1.0) * vmax, 0.0)
        px = p.x + jnp.sin(p_heading) * p_speed * dt
        py = p.y + jnp.cos(p_heading) * p_speed * dt

        # Blocked by land or the map edge: stay put this step instead of being removed
        row_p, col_p, inb_p = _jax_cell_index(g, px, py)
        p_off = (~inb_p) | (g.layers[row_p, col_p, JaxLayers.HEIGHT] > 0.0)
        px = jnp.where(p_off, p.x, px)
        py = jnp.where(p_off, p.y, py)
        p_speed = jnp.where(p_off, 0.0, p_speed)
        p_active = p.active
        row_p, col_p, _ = _jax_cell_index(g, px, py)

        # ---- Harvesting Rules
        p_biomass = g.layers[row_p, col_p, JaxLayers.BIOMASS]
        harvest = free & fishing & (p.cargo < cfg.poacher_max_cargo)
        cargo = jnp.where(harvest, jnp.minimum(cfg.poacher_max_cargo, p.cargo + p_biomass * dt), p.cargo)
        harvested = cargo - p.cargo

        # ---- Landing: a boat at its home port unloads its whole catch
        at_home = jnp.hypot(px - p.home_x, py - p.home_y) <= cfg.dock_radius_km
        landed_now = jnp.where(free & at_home & (cargo > 0.0), cargo, 0.0)
        cargo = cargo - landed_now

        # ---- Kinematics: Patrols
        a_q = actions[PATROL]
        q_heading = jnp.where(q.active, _wrap(a_q[:, 0]), q.heading)
        q_speed = jnp.where(q.active, jnp.clip(a_q[:, 1], 0.0, 1.0) * cfg.patrol_max_speed, 0.0)
        qx = q.x + jnp.sin(q_heading) * q_speed * dt
        qy = q.y + jnp.cos(q_heading) * q_speed * dt

        row_q, col_q, inb_q = _jax_cell_index(g, qx, qy)
        q_off = (~inb_q) | (g.layers[row_q, col_q, JaxLayers.HEIGHT] > 0.0)
        qx = jnp.where(q_off, q.x, qx)
        qy = jnp.where(q_off, q.y, qy)
        q_speed = jnp.where(q_off, 0.0, q_speed)
        q_active = q.active

        # ---- Stops and arrests
        dist = jnp.hypot(px[:, None] - qx[None, :], py[:, None] - qy[None, :])
        contact = (dist <= cfg.catch_radius_km) & free[:, None] & q_active[None, :]      # (N, M)
        has_fish = cargo > 0.0
        in_range = contact & has_fish[:, None] if cfg.catch_requires_cargo else contact
        caught_now = in_range.any(axis=1)
        by_patrol = jnp.argmax(in_range.astype(jnp.int32), axis=1)

        # Empty-hold stop: a patrol newly reaches a boat with no fish on board (counted once per encounter)
        was_close = jnp.hypot(p.x[:, None] - q.x[None, :], p.y[:, None] - q.y[None, :]) <= cfg.catch_radius_km
        if cfg.catch_requires_cargo:
            empty_stop = contact & ~has_fish[:, None] & ~was_close
        else:
            empty_stop = jnp.zeros_like(contact)
        empty_stops = empty_stop.sum(axis=0).astype(jnp.float32)                         # per patrol

        # Caught: catch seized, boat respawns at a random port, which becomes its new home port.
        # The patrol stays where it is.
        new_port = jax.random.randint(k_respawn, (cfg.num_poachers,), 0, g.ports_xy.shape[0])
        home_port = jnp.where(caught_now, new_port, p.home_port)
        home_x = jnp.where(caught_now, g.ports_xy[new_port, 0], p.home_x)
        home_y = jnp.where(caught_now, g.ports_xy[new_port, 1], p.home_y)
        px = jnp.where(caught_now, home_x, px)
        py = jnp.where(caught_now, home_y, py)
        p_speed = jnp.where(caught_now, 0.0, p_speed)
        fishing = jnp.where(caught_now, False, fishing)
        seized = jnp.where(caught_now, cargo, 0.0)          # fish on board when caught
        cargo = jnp.where(caught_now, 0.0, cargo)
        captures = p.captures + caught_now.astype(jnp.int32)
        detained = jnp.where(caught_now, cfg.detain_steps, jnp.maximum(p.detained - 1, 0))

        # ---- Economy System
        r_poacher = (cfg.reward_cargo * landed_now
                     + cfg.reward_harvest * harvested
                     - cfg.reward_caught * caught_now
                     - cfg.risk_r * cfg.reward_cargo * seized)
        counts = jnp.zeros(cfg.num_patrols).at[by_patrol].add(caught_now.astype(jnp.float32))
        landing_cost = cfg.patrol_landing_penalty * cfg.reward_cargo * landed_now.sum() / cfg.num_patrols
        r_patrol = (cfg.reward_apprehension * counts
                    - cfg.penalty_empty_stop * empty_stops
                    - landing_cost)                       # the landing penalty is shared by all patrols

        t = s.t + 1
        done = t >= cfg.max_steps

        new_state = EnvState(
            t=t,
            poachers=PoacherState(px, py, p_heading, p_speed, p_active, cargo, fishing, caught_now,
                                  home_port, home_x, home_y, captures, detained, p.landed + landed_now),
            patrols=PatrolState(qx, qy, q_heading, q_speed, q_active),
            key=key,
        )
        info = {"caught": caught_now, "landed": landed_now, "harvested": harvested, "empty_stops": empty_stops,
                "seized": seized}
        return new_state, {POACHER: r_poacher, PATROL: r_patrol}, done, info

    def _norm_xy(self, x, y):
        return (x - self.cx) / self.scale, (y - self.cy) / self.scale

    def _self_features(self, s: EnvState):
        """Outputs bare coordinate data directly derived from active engine states."""
        p, q, g = s.poachers, s.patrols, self.map_data
        px, py = self._norm_xy(p.x, p.y)
        qx, qy = self._norm_xy(q.x, q.y)

        row_p, col_p, _ = _jax_cell_index(g, p.x, p.y)
        p_biomass = g.layers[row_p, col_p, JaxLayers.BIOMASS]

        row_q, col_q, _ = _jax_cell_index(g, q.x, q.y)
        q_biomass = g.layers[row_q, col_q, JaxLayers.BIOMASS]

        p_feat = jnp.stack([px, py, jnp.sin(p.heading), jnp.cos(p.heading), p.speed / self.cfg.poacher_max_speed, p.active.astype(jnp.float32), p.cargo / self.cfg.poacher_max_cargo, p.fishing.astype(jnp.float32), p_biomass], axis=-1)
        q_feat = jnp.stack([qx, qy, jnp.sin(q.heading), jnp.cos(q.heading), q.speed / self.cfg.patrol_max_speed, q.active.astype(jnp.float32), q_biomass], axis=-1)
        return p_feat, q_feat
