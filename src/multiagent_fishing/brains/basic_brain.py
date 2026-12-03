# multiagent_fishing/brains/basic_brains.py
import math
import random
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from multiagent_fishing.brains.abstract_brain import AbstractBrain, BrainOutput
from multiagent_fishing.jax_sim.env import EnvConfig, EnvState
from multiagent_fishing.jax_sim.maps import JaxMap, JaxLayers, _jax_cell_index, jax_nav_to_specific_port
from multiagent_fishing.simulation.observation import Observation
from multiagent_fishing.simulation.vessels import Role
from multiagent_fishing.world import Layers

# ---------------------------------------------------------------------------
# Navigation helpers
# ---------------------------------------------------------------------------

# Angular offsets to try, smallest turn first: 0, +15, -15, +30, -30, ... 180
_OFFSETS = [0.0]
for _deg in range(15, 181, 15):
    _OFFSETS += [math.radians(_deg), -math.radians(_deg)]


def point_is_safe(map_data, x, y) -> bool:
    """True if the point is in bounds and is open water."""
    if not map_data.is_in_bounds(x, y):
        return False
    return float(map_data.sample_point((x, y))[Layers.HEIGHT]) <= 0.0


def path_is_safe(map_data, x, y, heading, distance_km, samples=5) -> bool:
    """Checks several points along a straight line from (x, y) along heading."""
    for i in range(1, samples + 1):
        d = distance_km * i / samples
        px = x + math.sin(heading) * d
        py = y + math.cos(heading) * d
        if not point_is_safe(map_data, px, py):
            return False
    return True


def bearing_to(x, y, tx, ty) -> float:
    """Heading in radians (0 = North, clockwise) from (x, y) to (tx, ty)."""
    return math.atan2(tx - x, ty - y)


def safe_heading(map_data, x, y, desired, lookahead_km):
    """Returns the safe heading closest to `desired`, or None if all are blocked."""
    for off in _OFFSETS:
        h = desired + off
        if path_is_safe(map_data, x, y, h, lookahead_km):
            return h
    return None


def port_heading(map_data, x, y, port_id):
    """
    Returns (heading_rad, path_distance_km) toward the port along water, using
    map_data.nav_to_port. Heading is None if there is no path or the position
    is out of bounds. Assumes world-frame (dir_x = east, dir_y = north).
    """
    dist, dx, dy = map_data.nav_to_port(port_id, (x, y))
    dist, dx, dy = float(dist), float(dx), float(dy)
    if math.hypot(dx, dy) < 1e-9:
        return None, dist
    return math.atan2(dx, dy), dist


# ---------------------------------------------------------------------------
# JAX navigation helpers (same logic as above, for many boats at once)
# ---------------------------------------------------------------------------
_JAX_OFFSETS = jnp.array(_OFFSETS)        # 0, +15, -15, +30, -30, ... degrees, smallest turn first


def jax_point_is_safe(g: JaxMap, x, y):
    """True where the point is in bounds and open water. Any shape."""
    row, col, inb = _jax_cell_index(g, x, y)
    return inb & (g.layers[row, col, JaxLayers.HEIGHT] <= 0.0)


def jax_path_is_safe(g: JaxMap, x, y, heading, distance_km, samples=5):
    """x, y: (A,); heading: (A, K). Checks `samples` points along each line. Returns (A, K)."""
    d = distance_km * jnp.arange(1, samples + 1) / samples                    # (S,)
    px = x[:, None, None] + jnp.sin(heading)[..., None] * d                  # (A, K, S)
    py = y[:, None, None] + jnp.cos(heading)[..., None] * d
    return jax_point_is_safe(g, px, py).all(axis=-1)


def jax_safe_heading(g: JaxMap, x, y, desired, lookahead_km):
    """Safe heading closest to `desired` for each boat.
    Returns (heading (A,), found (A,)); `found` is False where every direction is blocked."""
    cand = desired[:, None] + _JAX_OFFSETS[None, :]                          # (A, 25)
    ok = jax_path_is_safe(g, x, y, cand, lookahead_km)
    first = jnp.argmax(ok, axis=1)                                            # first safe = smallest turn
    heading = jnp.take_along_axis(cand, first[:, None], axis=1)[:, 0]
    return heading, ok.any(axis=1)


def jax_biomass(g: JaxMap, x, y):
    row, col, inb = _jax_cell_index(g, x, y)
    return jnp.where(inb, g.layers[row, col, JaxLayers.BIOMASS], 0.0)


# ---------------------------------------------------------------------------
# Brains
# ---------------------------------------------------------------------------

class BasicPoacherBrain(AbstractBrain):
    """
    - Not full: sample biomass in a ring around the ship and steer toward the
      richest safe direction. Deploy nets when local biomass is good enough
      (PoacherVessel caps speed while fishing).
    - Full: follow the port flow map home.
    Tunable via obs.params: fish_threshold, lookahead_km, home_lookahead_km,
    num_directions, home_radius_km.
    Requires vessel.home_port_id.
    """

    def __init__(self, jax_map: JaxMap = None, **settings):
        """jax_map is only needed for the JAX simulation (get_action_jax).
        settings (e.g. fish_threshold=0.4) override the JAX version's defaults;
        the pygame version keeps reading obs.params as before."""
        self.jax_map = jax_map
        self.settings = settings

    def get_action_jax(self, params: Any, state: EnvState, cfg: EnvConfig, rng: Array) -> BrainOutput:
        """Same strategy as get_action, for all fishing boats in one game at once.
        Full boats follow the flow map to their own home port (state.poachers.home_port)."""
        g = self.jax_map
        if g is None:
            raise ValueError("BasicPoacherBrain needs the map for JAX: BasicPoacherBrain(jax_map)")
        st = self.settings
        fish_threshold = st.get("fish_threshold", 0.3)
        lookahead = st.get("lookahead_km", 10.0)
        home_lookahead = st.get("home_lookahead_km", 5.0)
        num_dirs = st.get("num_directions", 16)
        home_radius = st.get("home_radius_km", 1.0)
        return_fraction = st.get("return_fraction", 0.5)

        p = state.poachers
        x, y, cur = p.x, p.y, p.heading
        n = x.shape[0]
        zeros, ones = jnp.zeros(n), jnp.ones(n)

        # --- Cargo full enough: follow the port flow map home, nets in ---
        nav = jax_nav_to_specific_port(g, p.home_port, x, y)       # (N, 3): path distance, dir_x, dir_y
        port_dist, pdx, pdy = nav[:, 0], nav[:, 1], nav[:, 2]
        has_dir = jnp.hypot(pdx, pdy) >= 1e-9
        # No water path: straight line home as a last resort
        fallback = jnp.arctan2(p.home_x - x, p.home_y - y)
        desired_home = jnp.where(has_dir, jnp.arctan2(pdx, pdy), fallback)
        h_home, ok_home = jax_safe_heading(g, x, y, desired_home, home_lookahead)
        docked = port_dist <= home_radius
        home_heading = jnp.where(docked | ~ok_home, cur, h_home)
        home_speed = jnp.where(docked | ~ok_home, 0.0, 1.0)

        # --- Looking for fish: sample biomass on a ring and pick the richest safe direction ---
        here = jax_biomass(g, x, y)
        dirs = 2 * jnp.pi * jnp.arange(num_dirs) / num_dirs                      # (D,)
        dirs_b = jnp.broadcast_to(dirs, (n, num_dirs))
        safe = jax_path_is_safe(g, x, y, dirs_b, lookahead)                        # (N, D)
        ex = x[:, None] + jnp.sin(dirs) * lookahead
        ey = y[:, None] + jnp.cos(dirs) * lookahead
        score = jax_biomass(g, ex, ey)
        diff = jnp.abs(jnp.mod(dirs[None, :] - cur[:, None] + jnp.pi, 2 * jnp.pi) - jnp.pi)
        score = score + jnp.where(diff < jnp.pi / num_dirs, 0.02, 0.0)            # stick to current heading
        score = jnp.where(safe, score, -1.0)
        best_i = jnp.argmax(score, axis=1)
        best_score = jnp.take_along_axis(score, best_i[:, None], axis=1)[:, 0]
        best_heading = dirs[best_i]
        boxed_in = ~safe.any(axis=1)

        fishing_here = here >= fish_threshold
        # Nets down: creep toward richer water if there is some nearby, otherwise stop
        fish_heading = jnp.where(best_score > here, best_heading, cur)
        fish_speed = jnp.where(best_score > here, 1.0, 0.0)
        # Cruising: head for the richest direction; if the field is flat, keep going straight (safely)
        h_straight, ok_straight = jax_safe_heading(g, x, y, cur, lookahead)
        cruise_heading = jnp.where(best_score <= here, jnp.where(ok_straight, h_straight, best_heading), best_heading)

        search_heading = jnp.where(boxed_in, cur, jnp.where(fishing_here, fish_heading, cruise_heading))
        search_speed = jnp.where(boxed_in, 0.0, jnp.where(fishing_here, fish_speed, 1.0))
        search_fish = jnp.where(~boxed_in & fishing_here, 1.0, 0.0)

        returning = p.cargo >= cfg.poacher_max_cargo * return_fraction
        heading = jnp.where(returning, home_heading, search_heading)
        speed = jnp.where(returning, home_speed, search_speed)
        fish = jnp.where(returning, 0.0, search_fish)
        action = jnp.stack([heading, speed, fish], axis=-1)
        return BrainOutput(action=action, log_prob=zeros)

    #follows fish gradient to try and find more fish
    #if it gets above some threshold it starts fishing
    #when its full it then returns to home port using port gradient

    def get_action(self, obs: Observation):
        vessel = obs.vessel_state
        map_data = obs.env.map_data
        p = obs.params

        fish_threshold = p.get("fish_threshold", 0.3)
        lookahead = p.get("lookahead_km", 10.0)
        home_lookahead = p.get("home_lookahead_km", 5.0)
        num_dirs = p.get("num_directions", 16)
        home_radius = p.get("home_radius_km", 1.0)
        return_fraction = p.get("return_fraction", 0.5)  # 1.0 = only return when full

        # --- Cargo full: follow the port flow map home, nets in ---
        if vessel.cargo >= vessel.max_cargo * return_fraction:
            desired, path_dist = port_heading(
                map_data, vessel.x, vessel.y, vessel.home_port_id
            )

            if path_dist <= home_radius:
                return (vessel.current_heading, 0.0, 0)  # docked

            if desired is None:
                # No water path (or out of bounds): straight line home as a last resort
                desired = bearing_to(vessel.x, vessel.y, vessel.home_x, vessel.home_y)

            heading = safe_heading(map_data, vessel.x, vessel.y, desired, home_lookahead)
            if heading is None:
                return (vessel.current_heading, 0.0, 0)
            return (heading, 1.0, 0)

        # --- Looking for fish ---
        here = float(map_data.sample_point((vessel.x, vessel.y))[Layers.BIOMASS])

        best_heading, best_score = None, -1.0
        for i in range(num_dirs):
            h = 2 * math.pi * i / num_dirs
            if not path_is_safe(map_data, vessel.x, vessel.y, h, lookahead):
                continue
            px = vessel.x + math.sin(h) * lookahead
            py = vessel.y + math.cos(h) * lookahead
            score = float(map_data.sample_point((px, py))[Layers.BIOMASS])
            # Small bonus for the current heading to reduce jitter
            diff = abs((h - vessel.current_heading + math.pi) % (2 * math.pi) - math.pi)
            if diff < math.pi / num_dirs:
                score += 0.02
            if score > best_score:
                best_heading, best_score = h, score

        # Boxed in on every side
        if best_heading is None:
            return (vessel.current_heading, 0.0, 0)

        if here >= fish_threshold:
            # Nets down. Only creep toward richer water if there is some nearby.
            if best_score > here:
                return (best_heading, 1.0, 1)
            return (vessel.current_heading, 0.0, 1)

        # Cruise toward the richest direction; if the field is flat, keep going straight.
        if best_score <= here:
            heading = safe_heading(
                map_data, vessel.x, vessel.y, vessel.current_heading, lookahead
            )
            if heading is None:
                heading = best_heading
        else:
            heading = best_heading
        return (heading, 1.0, 0)


class BasicPatrolBrain(AbstractBrain):
    """
    Patrol boats travel in a straight line at full speed.
    - If a poacher is detected in obs.visible_ships, they aggressively intercept it.
    - If land or out-of-bounds is detected ahead, they execute a physical 'bounce-off'
      reflection to choose a new valid heading and keep moving.
    """

    def get_action(self, obs: Observation):
        vessel = obs.vessel_state
        map_data = obs.env.map_data
        p = obs.params

        lookahead = p.get("lookahead_km", 20.0)
        
        # 1. --- RADAR INTERCEPTION LOGIC ---
        # Filter matching the specific Role Enum object structure
        visible_poachers = [
            s for s in obs.visible_ships 
            if s.role == Role.POACHER and getattr(s, "is_active", True) and not getattr(s, "is_caught", False)
        ]

        if visible_poachers:
            # Target the closest poacher from our local radar array
            closest_poacher = min(
                visible_poachers, 
                key=lambda s: math.hypot(s.x - vessel.x, s.y - vessel.y)
            )
            intercept_heading = bearing_to(vessel.x, vessel.y, closest_poacher.x, closest_poacher.y)
            
            # Reduce lookahead distance during active hot pursuit to allow shallow-water chases
            chase_lookahead = min(5.0, lookahead / 4.0)
            safe_intercept = safe_heading(map_data, vessel.x, vessel.y, intercept_heading, chase_lookahead)
            
            if safe_intercept is not None:
                return (safe_intercept, 1.0) # Full speed intercept split
                
        # 2. --- COLLISION & BOUNDARY REFLECTION (BOUNCE-OFF) ---
        if not path_is_safe(map_data, vessel.x, vessel.y, vessel.current_heading, lookahead):
            # Calculate a mirrored bounce-back reflection vector
            bounce_angle = (vessel.current_heading + math.pi) % (2 * math.pi)
            new_heading = safe_heading(map_data, vessel.x, vessel.y, bounce_angle, lookahead)
            
            if new_heading is not None:
                # Convert 10 degrees to radians and apply a random variance between -10° and +10°
                random_angle_variation = random.uniform(math.radians(-40), math.radians(40))
                final_heading = (new_heading + random_angle_variation) % (2 * math.pi)
                
                return (final_heading, 1.0)
            else:
                return (vessel.current_heading + 0.03, 0.1)  # Boxed-in state safeguard

        # 3. --- DEFAULT STATE: CRUISE STRAIGHT ---
        return (vessel.current_heading, 1.0)

    def __init__(self, jax_map: JaxMap = None, **settings):
        """jax_map is only needed for the JAX simulation (get_action_jax)."""
        self.jax_map = jax_map
        self.settings = settings

    def get_action_jax(self, params: Any, state: EnvState, cfg: EnvConfig, rng: Array) -> BrainOutput:
        """Same strategy as get_action, for all patrols in one game at once."""
        g = self.jax_map
        if g is None:
            raise ValueError("BasicPatrolBrain needs the map for JAX: BasicPatrolBrain(jax_map)")
        lookahead = self.settings.get("lookahead_km", 20.0)
        radar = self.settings.get("radar_radius_km", 50.0)    # Environment.get_observation default

        q, p = state.patrols, state.poachers
        x, y, cur = q.x, q.y, q.heading
        m = x.shape[0]

        # 1. --- Radar interception: chase the closest visible fishing boat ---
        d = jnp.hypot(p.x[None, :] - x[:, None], p.y[None, :] - y[:, None])        # (M, N)
        visible = (d <= radar) & p.active[None, :] & ~p.caught[None, :] & (p.detained == 0)[None, :]
        d_vis = jnp.where(visible, d, jnp.inf)
        target = jnp.argmin(d_vis, axis=1)
        sees_one = visible.any(axis=1)
        intercept = jnp.arctan2(p.x[target] - x, p.y[target] - y)
        chase_lookahead = min(5.0, lookahead / 4.0)
        h_chase, ok_chase = jax_safe_heading(g, x, y, intercept, chase_lookahead)
        chasing = sees_one & ok_chase

        # 2. --- Land or map edge ahead: bounce back with a random turn of up to +-40 degrees ---
        ahead_safe = jax_path_is_safe(g, x, y, cur[:, None], lookahead)[:, 0]
        h_bounce, ok_bounce = jax_safe_heading(g, x, y, jnp.mod(cur + jnp.pi, 2 * jnp.pi), lookahead)
        jitter = jax.random.uniform(rng, (m,), minval=-jnp.radians(40.0), maxval=jnp.radians(40.0))
        bounce_heading = jnp.where(ok_bounce, jnp.mod(h_bounce + jitter, 2 * jnp.pi), cur + 0.03)
        bounce_speed = jnp.where(ok_bounce, 1.0, 0.1)                             # boxed in: creep and turn

        # 3. --- Otherwise cruise straight at full speed ---
        heading = jnp.where(chasing, h_chase, jnp.where(ahead_safe, cur, bounce_heading))
        speed = jnp.where(chasing, 1.0, jnp.where(ahead_safe, 1.0, bounce_speed))
        return BrainOutput(action=jnp.stack([heading, speed], axis=-1), log_prob=jnp.zeros(m))