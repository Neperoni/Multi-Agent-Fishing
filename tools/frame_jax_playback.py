"""
Render one frame of the fishing map with synthetic vessels, at high resolution.

Usage:
    uv run tools/frame_jax_playback.py [out.png]
"""
import math
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # off-screen surface, no window

import pygame
from PIL import Image
import multiagent_fishing as mf
from multiagent_fishing.rendering import MapViewerRenderer, Camera
from multiagent_fishing.rendering.renderer import PORT_COLOR  # noqa: F401 (kept for palette parity)

# =========================================================================
# CONFIG
# =========================================================================
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "frame.png"

FILE_PATH = "datasets/gebco_2026_n55.0_s35.0_w-135.0_e-118.0.nc"
PORTS_PATH = "datasets/ports.json"
RESOLUTION = 1.0
COASTAL_SUBSET = {"lon_min": -126.0, "lon_max": -123.0, "lat_min": 42.0, "lat_max": 48.0}
BIOMASS_SEED = 42

FISHING_COLOR = (255, 204, 0)
PATROL_COLOR = (0, 255, 102)

GIF_HEIGHT = 900
FRAME_HEIGHT = 900        # same as the GIF; change this to render larger
BOAT_SIZE_PX = 12.0       # boat size as in the GIF

# Synthetic fleet. Positions are fractions of the map (x: west to east, y: south to north).
# Headings are degrees clockwise from north. Speeds are km/h. Cargo is tonnes.
POACHERS = [
    # x_frac, y_frac, heading_deg, speed_kmh, cargo_t, fishing
    (0.20, 0.82, 0.0,    9.0,  12.5, True),
    (0.42, 0.66, 75.0,   6.0,  40.0, False),
    (0.60, 0.78, 160.0,  11.0,  3.2, True),
    (0.30, 0.42, 250.0,  4.5,  27.8, True),
    (0.58, 0.30, 310.0,  7.5,  55.0, False),
    (0.66, 0.52, 30.0,   8.0,   8.0, True),
]
PATROLS = [
    # x_frac, y_frac, heading_deg, speed_kmh
    (0.50, 0.90, 95.0, 22.0),
    (0.12, 0.55, 190.0, 18.0),
    (0.47, 0.12, 280.0, 25.0),
]


# =========================================================================
# VESSELS
# =========================================================================
def build_fleet(map_data):
    world_w, world_h = map_data.width_km, map_data.height_km
    poachers, patrols = [], []

    for k, (xf, yf, hdg, spd, cargo, fishing) in enumerate(POACHERS):
        v = mf.simulation.PoacherVessel(
            name=f"POACHER {k + 1}",
            start_x=xf * world_w,
            start_y=yf * world_h,
            home_port_id=None,
            start_heading=math.radians(hdg),
        )
        v.x, v.y = xf * world_w, yf * world_h
        v.current_heading = math.radians(hdg)
        v.current_speed = spd
        v.is_active = True
        v.cargo = cargo
        v.is_caught = False
        v.is_fishing = fishing
        poachers.append(v)

    for k, (xf, yf, hdg, spd) in enumerate(PATROLS):
        v = mf.simulation.PatrolVessel(
            name=f"PATROL {k + 1}",
            start_x=xf * world_w,
            start_y=yf * world_h,
            start_heading=math.radians(hdg),
        )
        v.x, v.y = xf * world_w, yf * world_h
        v.current_heading = math.radians(hdg)
        v.current_speed = spd
        v.is_active = True
        patrols.append(v)

    boat_views = (
        [mf.rendering.BoatView(v, FISHING_COLOR, boat_size_px=BOAT_SIZE_PX, compact_cargo=True)
         for v in poachers]
        + [mf.rendering.BoatView(v, PATROL_COLOR, boat_size_px=BOAT_SIZE_PX) for v in patrols]
    )
    return boat_views


# =========================================================================
# RENDER
# =========================================================================
SUPERSAMPLE = 2  # render at N times the target size, then downscale

def render_frame(map_view, boat_views, out_path):
    world_w, world_h = map_view.map_data.width_km, map_view.map_data.height_km
    W_out = max(1, round(FRAME_HEIGHT * world_w / world_h))
    H_out = FRAME_HEIGHT
    W, H = W_out * SUPERSAMPLE, H_out * SUPERSAMPLE

    screen = pygame.display.set_mode((W, H))

    cam = Camera(world_w, world_h)
    cam.fit(W, H)
    cam.scale = min(W / world_w, H / world_h)
    cam.min_scale = cam.scale * 0.5

    renderer = MapViewerRenderer(cam, fishing_color=FISHING_COLOR, patrol_color=PATROL_COLOR)
    renderer.render(
        screen=screen,
        sim_time_hours=0.0,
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

    big = Image.frombytes("RGB", (W, H), pygame.image.tobytes(screen, "RGB"))
    big.save(out_path)
    #out = big.resize((W_out, H_out), Image.Resampling.LANCZOS)
    #out.save(out_path)
    print(f"Saved {out_path} ({W_out}x{H_out}, rendered at {W}x{H})")
    
def main():
    pygame.init()

    print("Loading map...")
    generator = mf.MapGenerator(FILE_PATH, ports_path=PORTS_PATH)
    map_data = generator.generate_map(RESOLUTION, COASTAL_SUBSET, biomass_seed=BIOMASS_SEED)

    # Display must exist before MapView converts its textures
    pygame.display.set_mode((1, 1))
    map_view = mf.rendering.MapView(map_data)

    boat_views = build_fleet(map_data)
    render_frame(map_view, boat_views, OUT_PATH)

    pygame.quit()


if __name__ == "__main__":
    main()