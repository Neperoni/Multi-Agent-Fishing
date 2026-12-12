"""
MARL fishing replay -> GIF renderer (no UI).

Usage:
    uv run tools/gif_jax_playback.py [store.npz] [out.gif]
"""
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # off-screen surface, no window

import numpy as np
import pygame
from PIL import Image

import multiagent_fishing as mf
from multiagent_fishing.rendering import MapViewerRenderer, Camera
from multiagent_fishing.rendering.renderer import PORT_COLOR
from multiagent_fishing.jax_sim.game_store import GameStore

# =========================================================================
# CONFIG
# =========================================================================
STORE_PATH = sys.argv[1] if len(sys.argv) > 1 else "datasets/jax_runs/generation_001.npz"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "replay.gif"
GAME_METRIC = "fish"
GAME_HOW = "median"

FILE_PATH = "datasets/gebco_2026_n55.0_s35.0_w-135.0_e-118.0.nc"
PORTS_PATH = "datasets/ports.json"
RESOLUTION = 1.0
COASTAL_SUBSET = {"lon_min": -126.0, "lon_max": -123.0, "lat_min": 42.0, "lat_max": 48.0}
BIOMASS_SEED = 42

FISHING_COLOR = (255, 204, 0)
PATROL_COLOR = (0, 255, 102)

BASE_FPS = 10.0          # game frames per second, same as the viewer at 1x
FRAME_STRIDE = 1         # render every Nth game frame
GIF_HEIGHT = 900         # px; width follows the map's aspect ratio
GIF_COLORS = 192         # palette size, 64-256
PALETTE_SAMPLES = 16     # frames sampled to build the shared palette
GIF_LOOP = 0             # 0 = loop forever


# =========================================================================
# REPLAY DATA
# =========================================================================
class ReplayLog:
    """Holds one game's frame arrays."""

    def __init__(self, store_path, metric, how):
        store = GameStore.load(store_path)
        (g,) = store.select(metric=metric, how=how)
        data = store.game_data(g)

        self.game_id = g
        self.frames = {k: np.asarray(v) for k, v in data["frames"].items()}
        self.n_steps = self.frames["poachers.x"].shape[0]
        self.n_poachers = self.frames["poachers.x"].shape[1]
        self.n_patrols = self.frames["patrols.x"].shape[1]
        self.t = self.frames.get("t")

        self.poacher_names = [f"POACHER {k + 1}" for k in range(self.n_poachers)]
        self.patrol_names = [f"PATROL {k + 1}" for k in range(self.n_patrols)]

    def time_at(self, i):
        return float(self.t[i]) if self.t is not None else float(i)


# =========================================================================
# VESSELS
# =========================================================================
def build_vessels(log):
    f = log.frames
    poachers, patrols = [], []

    for k in range(log.n_poachers):
        poachers.append(mf.simulation.PoacherVessel(
            name=log.poacher_names[k],
            start_x=float(f["poachers.x"][0, k]),
            start_y=float(f["poachers.y"][0, k]),
            home_port_id=None,
            start_heading=float(f["poachers.heading"][0, k]),
        ))

    for k in range(log.n_patrols):
        patrols.append(mf.simulation.PatrolVessel(
            name=log.patrol_names[k],
            start_x=float(f["patrols.x"][0, k]),
            start_y=float(f["patrols.y"][0, k]),
            start_heading=float(f["patrols.heading"][0, k]),
        ))

    boat_views = (
        [mf.rendering.BoatView(v, FISHING_COLOR, boat_size_px=12.0, compact_cargo=True)
         for v in poachers]
        + [mf.rendering.BoatView(v, PATROL_COLOR, boat_size_px=12.0) for v in patrols]
    )
    return poachers, patrols, boat_views


def apply_frame(log, poachers, patrols, i):
    """Copy the recorded state for frame i onto the vessel objects."""
    f = log.frames

    for k, v in enumerate(poachers):
        v.x = float(f["poachers.x"][i, k])
        v.y = float(f["poachers.y"][i, k])
        v.current_heading = float(f["poachers.heading"][i, k])
        v.current_speed = float(f["poachers.speed"][i, k])
        v.is_active = bool(f["poachers.active"][i, k])
        v.cargo = float(f["poachers.cargo"][i, k])
        v.is_caught = bool(f["poachers.caught"][i, k])
        v.is_fishing = bool(f["poachers.fishing"][i, k])

    for k, v in enumerate(patrols):
        v.x = float(f["patrols.x"][i, k])
        v.y = float(f["patrols.y"][i, k])
        v.current_heading = float(f["patrols.heading"][i, k])
        v.current_speed = float(f["patrols.speed"][i, k])
        v.is_active = bool(f["patrols.active"][i, k])


# =========================================================================
# PALETTE
# =========================================================================
def fixed_colors(boat_views):
    """Colors that must survive quantization exactly."""
    colors = [view.color for view in boat_views]     # hulls
    colors.append(PORT_COLOR)                        # port markers
    colors += [
        (200, 200, 255),  # cargo label tint (boat_view.py)
        (0, 0, 0),        # hull outline
        (255, 255, 255),  # scale bar and legend text
    ]
    return list(dict.fromkeys(tuple(c) for c in colors))  # dedupe, keep order


def build_palette(rgb_frames, boat_views, W, H):
    """One shared palette: fixed colors first, adaptive colors filling the rest."""
    step = max(1, len(rgb_frames) // PALETTE_SAMPLES)
    sample = rgb_frames[::step][:PALETTE_SAMPLES]

    montage = Image.new("RGB", (W, H * len(sample)))
    for k, im in enumerate(sample):
        montage.paste(im, (0, k * H))

    fixed = fixed_colors(boat_views)
    n_adaptive = GIF_COLORS - len(fixed)
    adaptive = montage.quantize(colors=n_adaptive, dither=Image.Dither.NONE)

    pal = [c for rgb in fixed for c in rgb]
    pal += adaptive.getpalette()[: n_adaptive * 3]
    pal += [0] * (768 - len(pal))  # pad to 256 entries

    palette_img = Image.new("P", (1, 1))
    palette_img.putpalette(pal)
    return palette_img


# =========================================================================
# GIF RENDERING
# =========================================================================
def make_surface_size(map_data):
    W = max(1, round(GIF_HEIGHT * map_data.width_km / map_data.height_km))
    return W, GIF_HEIGHT


def render_gif(log, poachers, patrols, boat_views, map_view, out_path, W, H):
    screen = pygame.display.set_mode((W, H))

    world_w, world_h = map_view.map_data.width_km, map_view.map_data.height_km
    cam = Camera(world_w, world_h)
    cam.fit(W, H)
    cam.scale = min(W / world_w, H / world_h)  # fill the frame, no margin
    cam.min_scale = cam.scale * 0.5
    renderer = MapViewerRenderer(cam, fishing_color=FISHING_COLOR, patrol_color=PATROL_COLOR)

    indices = list(range(0, log.n_steps, FRAME_STRIDE))
    duration_ms = max(20, int(round(1000 / (BASE_FPS / FRAME_STRIDE))))

    # Pass 1: render every frame as RGB
    rgb_frames = []
    for n, i in enumerate(indices):
        apply_frame(log, poachers, patrols, i)
        renderer.render(
            screen=screen,
            sim_time_hours=log.time_at(i),
            map_view=map_view,
            boat_views=boat_views,
            ui_messages=[],
            show_labels=True,
            is_paused=False,
            measuring=False,
            measure_start_screen=(0, 0),
            show_dashboard=False,
            show_port_labels=False,
        )
        rgb_frames.append(Image.frombytes("RGB", (W, H), pygame.image.tobytes(screen, "RGB")))
        if n % 50 == 0 or n == len(indices) - 1:
            print(f"  rendered {n + 1}/{len(indices)} frames")

    # Pass 2: shared palette, then quantize every frame to it
    palette_img = build_palette(rgb_frames, boat_views, W, H)
    frames = [im.quantize(palette=palette_img, dither=Image.Dither.NONE) for im in rgb_frames]
    del rgb_frames

    # Pass 3: write. Shared palette + disposal=1 lets Pillow store only changed regions.
    print(f"Writing {out_path} ({len(frames)} frames, {duration_ms} ms/frame)...")
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=GIF_LOOP,
        optimize=True,
        disposal=1,
    )
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"Done: {size_mb:.1f} MB")
    if size_mb > 20:
        print("Over 20 MB: raise FRAME_STRIDE, lower GIF_HEIGHT, or lower GIF_COLORS.")


def main():
    pygame.init()

    print("Loading map...")
    generator = mf.MapGenerator(FILE_PATH, ports_path=PORTS_PATH)
    map_data = generator.generate_map(RESOLUTION, COASTAL_SUBSET, biomass_seed=BIOMASS_SEED)

    W, H = make_surface_size(map_data)
    pygame.display.set_mode((W, H))  # must exist before MapView converts textures
    map_view = mf.rendering.MapView(map_data)

    print("Loading game log...")
    log = ReplayLog(STORE_PATH, GAME_METRIC, GAME_HOW)
    print(f"Game {log.game_id}: {log.n_steps} frames, "
          f"{log.n_poachers} poachers, {log.n_patrols} patrols")
    print(f"Surface: {W}x{H}")

    poachers, patrols, boat_views = build_vessels(log)
    render_gif(log, poachers, patrols, boat_views, map_view, OUT_PATH, W, H)

    pygame.quit()


if __name__ == "__main__":
    main()