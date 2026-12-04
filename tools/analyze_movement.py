"""
Analyse how the boats move in saved games and compare runs side by side.

Input: one or more games files saved by tools/evaluate.py --save, tools/train_ppo.py
or tools/jax_basic_replay.py (datasets/jax_runs/*.npz). Give each a short label.

Run from the repo root:
    uv run tools/analyze_movement.py basic=datasets/jax_runs/basic.npz \
        learned=datasets/jax_runs/eval_both_vs_both.npz
    uv run tools/analyze_movement.py scripted=datasets/jax_runs/basic.npz \
        "learned patrol"=datasets/jax_runs/eval_basic_vs_patrol3.npz --out analysis/patrols

Outputs (in --out, default analysis/):
    summary.csv        one row per run, every number below
    heatmaps.png       where each team spends its time (and where fishing boats fish)
    reaction.png       what fishing boats do in the steps around a patrol coming into view
    trips.png          trip length, distance from home and fish landed per trip
    clusters.csv       trip types found by k-means (emergent strategies)
    periodicity.png    do patrols repeat a fixed loop? (autocorrelation of each patrol's path)

Numbers in summary.csv (averaged over games unless noted):
    fish_landed, captures, first_capture_h      game results
    fishing_share                               share of boat-time spent fishing
    fishing_density                             fish density where boats fish (map units)
    fishing_dist_home_km                        how far from home boats fish
    fisher_near_home_share                      share of time within --near-km of home
    trips, fish_per_landing, trip_hours, trip_capture_rate
    react_speed_change                          km/h change in speed after a patrol comes into view
    react_fishing_change                        change in share of boats fishing after a patrol comes into view
    patrol_near_port_share                      share of patrol time within --near-km of a port
    patrol_coverage                             share of water visited by at least one patrol per game
    patrol_entropy                              how spread out patrol time is (0 = one spot, 1 = everywhere equally)
    patrol_spacing_km                           average distance between patrols
    patrol_to_fisher_km                         average distance from a patrol to its nearest fishing boat
    patrol_loop_strength                        highest autocorrelation of a patrol's distance from its start,
                                                after the curve first drops below zero, for loops up to 48 hours
                                                (near 1 = repeats a fixed loop, near 0 = no loop)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEP = "__"


# ---------------------------------------------------------------- loading
def load_store(path):
    """Read a games file (same format as jax_sim/game_store.py) without importing the package."""
    before, after, terrain = {}, {}, {}
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        done = f["done"].astype(bool)
        for key in f.files:
            if key in ("done", "meta_json"):
                continue
            group, name = key.split(SEP, 1)
            {"before": before, "after": after, "terrain": terrain}.get(group, {})[name] = f[key]
    return before, after, done, terrain, meta


def split_games(before, after, done):
    """Yields one dict per game: field -> (steps, ...) for the state at each step, and
    'after.<field>' for the state after each step."""
    T, E = done.shape
    for e in range(E):
        ends = np.flatnonzero(done[:, e])
        starts = np.r_[0, ends + 1]
        stops = np.r_[ends, T - 1]
        for s, t in zip(starts, stops):
            if t - s < 10:
                continue
            g = {k: v[s:t + 1, e] for k, v in before.items()}
            g.update({"after." + k: v[s:t + 1, e] for k, v in after.items()})
            yield g


class Grid:
    """Map grid. Works out which way the rows run by checking that boats sit on water."""

    def __init__(self, terrain, meta, sample_x, sample_y):
        self.cell = float(meta["grid"]["cell_km"])
        self.height = terrain.get("height")
        self.biomass = terrain.get("biomass")
        H, W = self.height.shape
        self.H, self.W = H, W
        self.w_km, self.h_km = W * self.cell, H * self.cell
        self.water = self.height <= 0
        best = None
        for flip in (False, True):
            r, c = self._index(sample_x, sample_y, flip)
            share = self.water[r, c].mean()
            if best is None or share > best[0]:
                best = (share, flip)
        self.water_share, self.flip = best

    def _index(self, x, y, flip):
        c = np.clip((np.asarray(x) / self.cell).astype(int), 0, self.W - 1)
        r = np.clip((np.asarray(y) / self.cell).astype(int), 0, self.H - 1)
        return (self.H - 1 - r if flip else r), c

    def index(self, x, y):
        return self._index(x, y, self.flip)

    def image(self, a):
        """Array in (row, col) order -> array to show with origin='lower' and y up."""
        return a[::-1] if self.flip else a


# ---------------------------------------------------------------- analysis
def nearest(ax, ay, bx, by, b_mask=None):
    """Distance from each a to the nearest b, per step. a: (T, A), b: (T, B)."""
    d = np.hypot(ax[:, :, None] - bx[:, None, :], ay[:, :, None] - by[:, None, :])
    if b_mask is not None:
        d = np.where(b_mask[:, None, :], d, np.inf)
    return d.min(axis=2)


def autocorr(x, max_lag):
    x = x - x.mean()
    v = (x * x).sum()
    if v <= 1e-9:
        return np.zeros(max_lag + 1)
    return np.array([(x[:len(x) - k] * x[k:]).sum() / v for k in range(max_lag + 1)])


def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return lab, centers


def analyse_run(label, path, args):
    before, after, done, terrain, meta = load_store(path)
    need = ["poachers.x", "poachers.y", "patrols.x", "patrols.y", "poachers.cargo", "poachers.fishing"]
    missing = [k for k in need if k not in before]
    if missing:
        raise SystemExit(f"{path}: missing fields {missing}")
    has_rules = "poachers.landed" in before and "poachers.home_x" in before
    if not has_rules:
        print(f"  note: {path} comes from an older version of the game; trip and home-port numbers are skipped")
    dt = float(meta.get("env_config", {}).get("dt", 0.25))

    games = list(split_games(before, after, done))
    if not games:
        raise SystemExit(f"{path}: no complete games found")
    grid = Grid(terrain, meta, before["poachers.x"].ravel()[::50], before["poachers.y"].ravel()[::50])

    # ports: every home port and patrol start position seen in the file
    pts = [np.c_[before["patrols.x"][0].ravel(), before["patrols.y"][0].ravel()]]
    if has_rules:
        pts.append(np.c_[before["poachers.home_x"].ravel(), before["poachers.home_y"].ravel()])
    ports = np.unique(np.round(np.concatenate(pts), 1), axis=0)

    bins = [np.arange(0, grid.h_km + args.bin_km, args.bin_km), np.arange(0, grid.w_km + args.bin_km, args.bin_km)]
    heat = {"fisher": 0, "fishing": 0, "patrol": 0}
    # water per heatmap bin, for patrol coverage
    rr, cc = np.nonzero(grid.water)
    wy = (grid.H - 1 - rr + 0.5) * grid.cell if grid.flip else (rr + 0.5) * grid.cell
    water_bins = np.histogram2d(wy, (cc + 0.5) * grid.cell, bins=bins)[0] > 0

    pre, post = args.window
    react = {k: [] for k in ("speed", "fishing", "dist", "cargo")}
    trips, per_game = [], []
    loop_peaks, ac_curves = [], []
    shortest = min(g["poachers.x"].shape[0] for g in games)
    max_lag = min(int(48 / dt), shortest // 2)                        # look for loops up to 48 hours long
    min_lag = int(2 / dt)

    for g in games:
        px, py, qx, qy = g["poachers.x"], g["poachers.y"], g["patrols.x"], g["patrols.y"]
        T, N = px.shape
        M = qx.shape[1]
        q_act = g.get("patrols.active", np.ones_like(qx, bool)).astype(bool)
        fishing = g["poachers.fishing"].astype(bool)
        speed = g.get("poachers.speed", np.zeros_like(px))
        cargo = g["poachers.cargo"]
        row = {}

        heat["fisher"] = heat["fisher"] + np.histogram2d(py.ravel(), px.ravel(), bins=bins)[0]
        heat["fishing"] = heat["fishing"] + np.histogram2d(py[fishing], px[fishing], bins=bins)[0]
        pv = np.histogram2d(qy[q_act], qx[q_act], bins=bins)[0]
        heat["patrol"] = heat["patrol"] + pv

        # game results
        if has_rules:
            landed_after = g["after.poachers.landed"]
            row["fish_landed"] = float(landed_after[-1].sum())
            caught = g["after.poachers.caught"].astype(bool)
            row["captures"] = float(caught.sum())
            first = np.flatnonzero(caught.any(axis=1))
            row["first_capture_h"] = float(first[0] * dt) if len(first) else np.nan

        # where and how fishing boats fish
        row["fishing_share"] = float(fishing.mean())
        r, c = grid.index(px, py)
        dens = grid.biomass[r, c] if grid.biomass is not None else np.zeros_like(px)
        row["fishing_density"] = float(dens[fishing].mean()) if fishing.any() else np.nan
        if has_rules:
            dhome = np.hypot(px - g["poachers.home_x"], py - g["poachers.home_y"])
            row["fishing_dist_home_km"] = float(dhome[fishing].mean()) if fishing.any() else np.nan
            row["fisher_near_home_share"] = float((dhome <= args.near_km).mean())

        # reaction to a patrol coming into view
        dq = nearest(px, py, qx, qy, q_act)                                   # (T, N)
        seen = (dq <= args.sight_km)
        onset = seen[1:] & ~seen[:-1]
        for t, i in zip(*np.nonzero(onset)):
            t = t + 1
            if t - pre < 0 or t + post >= T:
                continue
            sl = slice(t - pre, t + post + 1)
            react["speed"].append(speed[sl, i])
            react["fishing"].append(fishing[sl, i].astype(float))
            react["dist"].append(np.minimum(dq[sl, i], 3 * args.sight_km))
            react["cargo"].append(cargo[sl, i])

        # trips: from leaving port (game start, landing or capture) to the next landing or capture
        if has_rules:
            landed_step = landed_after - g["poachers.landed"]          # fish landed on each step
            caught = g["after.poachers.caught"].astype(bool)
            for i in range(N):
                start = 0
                for t in range(T):
                    end_kind = "landed" if landed_step[t, i] > 0 else ("caught" if caught[t, i] else None)
                    if end_kind is None:
                        continue
                    sl = slice(start, t + 1)
                    trips.append({
                        "outcome": end_kind,
                        "hours": (t + 1 - start) * dt,
                        "max_dist_km": float(np.hypot(px[sl, i] - g["poachers.home_x"][sl, i],
                                                      py[sl, i] - g["poachers.home_y"][sl, i]).max()),
                        "fish": float(landed_step[t, i]) if end_kind == "landed" else 0.0,
                        "fish_lost": float(cargo[t, i]) if end_kind == "caught" else 0.0,
                        "fishing_share": float(fishing[sl, i].mean()),
                        "times_seen": int(onset[max(start - 1, 0):t, i].sum()) if t > start else 0,
                    })
                    start = t + 1

        # patrols
        dport = nearest(qx, qy, np.broadcast_to(ports[:, 0], (T, len(ports))),
                        np.broadcast_to(ports[:, 1], (T, len(ports))))
        row["patrol_near_port_share"] = float((dport[q_act] <= args.near_km).mean())
        row["patrol_coverage"] = float(((pv > 0) & water_bins).sum() / max(water_bins.sum(), 1))
        if M > 1:
            dd = np.hypot(qx[:, :, None] - qx[:, None, :], qy[:, :, None] - qy[:, None, :])
            iu = np.triu_indices(M, 1)
            row["patrol_spacing_km"] = float(dd[:, iu[0], iu[1]].mean())
        p_act = g.get("poachers.active", np.ones_like(px, bool)).astype(bool)
        dpf = nearest(qx, qy, px, py, p_act)
        row["patrol_to_fisher_km"] = float(dpf[np.isfinite(dpf)].mean())
        for j in range(M):
            d0 = np.hypot(qx[:, j] - qx[0, j], qy[:, j] - qy[0, j])
            if max_lag > min_lag:
                ac = autocorr(d0, max_lag)
                ac_curves.append(ac)
                # loop strength: the highest peak after the curve first drops below zero
                # (before that, the curve is high only because positions change smoothly)
                below = np.flatnonzero(ac[min_lag:] < 0)
                loop_peaks.append(ac[min_lag + below[0]:].max() if len(below) else 0.0)
        per_game.append(row)

    # combine
    summary = {"run": label, "file": str(path), "games": len(games)}
    keys = sorted({k for r in per_game for k in r})
    for k in keys:
        vals = np.array([r.get(k, np.nan) for r in per_game], float)
        summary[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
    if trips:
        tr = trips
        summary["trips"] = len(tr) / len(games)
        landed = [t for t in tr if t["outcome"] == "landed"]
        summary["fish_per_landing"] = float(np.mean([t["fish"] for t in landed])) if landed else np.nan
        summary["trip_hours"] = float(np.mean([t["hours"] for t in tr]))
        summary["trip_capture_rate"] = float(np.mean([t["outcome"] == "caught" for t in tr]))
    if react["speed"]:
        sp, fi = np.array(react["speed"]), np.array(react["fishing"])
        b, a = slice(pre - 4, pre), slice(pre + 1, pre + 5)
        summary["react_speed_change"] = float(sp[:, a].mean() - sp[:, b].mean())
        summary["react_fishing_change"] = float(fi[:, a].mean() - fi[:, b].mean())
        summary["react_events"] = len(sp)
    p = heat["patrol"][water_bins]
    p = p[p > 0] / p.sum() if p.sum() else np.array([1.0])
    summary["patrol_entropy"] = float(-(p * np.log(p)).sum() / np.log(max(water_bins.sum(), 2)))
    summary["patrol_loop_strength"] = float(np.mean(loop_peaks)) if loop_peaks else np.nan

    return {
        "label": label, "summary": summary, "heat": heat, "bins": bins, "grid": grid, "ports": ports,
        "react": {k: np.array(v) for k, v in react.items()}, "trips": trips,
        "ac": np.array(ac_curves), "dt": dt, "min_lag": min_lag,
    }


# ---------------------------------------------------------------- plots
def plot_all(results, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    colors = ["#2a6fdb", "#e0692b", "#2e9e6a", "#8a4fd1", "#c23b5a", "#6b7a8f"]

    # heatmaps: one row per run
    cols = [("fisher", "Fishing boats: all time"), ("fishing", "Fishing boats: while fishing"),
            ("patrol", "Patrols")]
    n = len(results)
    g0 = results[0]["grid"]
    aspect = g0.h_km / g0.w_km
    fig, axes = plt.subplots(n, 3, figsize=(12, max(3.5, 4 * aspect) * n), squeeze=False)
    for i, res in enumerate(results):
        grid, bins = res["grid"], res["bins"]
        land = np.ma.masked_where(grid.water, np.ones_like(grid.height, float))
        for j, (key, title) in enumerate(cols):
            ax = axes[i, j]
            h = res["heat"][key]
            share = h / h.sum() if np.sum(h) else h
            ax.imshow(grid.image(land), origin="lower", extent=[0, grid.w_km, 0, grid.h_km],
                      cmap="Greys", vmin=0, vmax=2.5, interpolation="nearest")
            masked = np.ma.masked_where(share <= 0, share)
            if masked.count():
                ax.imshow(masked, origin="lower", extent=[bins[1][0], bins[1][-1], bins[0][0], bins[0][-1]],
                          cmap="magma_r", norm=LogNorm(vmin=max(masked.min(), 1e-5), vmax=masked.max()),
                          interpolation="nearest", alpha=0.9)
            if grid.biomass is not None:
                ax.contour(grid.image(np.where(grid.water, grid.biomass, np.nan)), levels=3, origin="lower",
                           extent=[0, grid.w_km, 0, grid.h_km], colors="#2e9e6a", linewidths=0.6, alpha=0.6)
            ax.scatter(res["ports"][:, 0], res["ports"][:, 1], s=14, marker="s", c="#2a6fdb",
                       edgecolors="white", linewidths=0.5, zorder=3)
            ax.set_title(f"{res['label']}: {title}", fontsize=9)
            ax.set_xlabel("km")
            if args.flip_y:
                ax.invert_yaxis()
    fig.suptitle("Where boats spend their time (darker = more time; green lines = fish density; blue squares = ports)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "heatmaps.png", dpi=150)
    plt.close(fig)

    # reaction to patrols
    pre, post = args.window
    lags = np.arange(-pre, post + 1) * results[0]["dt"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = [("speed", "Speed (km/h)"), ("fishing", "Share of boats fishing"),
              ("dist", "Distance to nearest patrol (km)")]
    for res, col in zip(results, colors):
        r = res["react"]
        if not len(r["speed"]):
            continue
        for ax, (k, title) in zip(axes, panels):
            ax.plot(lags, r[k].mean(0), color=col, lw=2, label=f"{res['label']} ({len(r[k])} events)")
    for ax, (k, title) in zip(axes, panels):
        ax.axvline(0, color="gray", ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("hours from patrol coming into view")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"What fishing boats do when a patrol comes within {args.sight_km:g} km", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "reaction.png", dpi=150)
    plt.close(fig)

    # trips
    if any(res["trips"] for res in results):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, (k, title) in zip(axes, [("hours", "Trip length (hours)"),
                                         ("max_dist_km", "Furthest distance from home (km)"),
                                         ("fish", "Fish landed per landing")]):
            data = []
            for res in results:
                v = [t[k] for t in res["trips"] if k != "fish" or t["outcome"] == "landed"]
                data.append(v)
            hi = max((np.percentile(v, 98) for v in data if v), default=1)
            for res, v, col in zip(results, data, colors):
                if v:
                    ax.hist(v, bins=30, range=(0, hi), density=True, histtype="step", lw=2, color=col,
                            label=res["label"])
            ax.set_title(title, fontsize=10)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "trips.png", dpi=150)
        plt.close(fig)

    # periodicity
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for res, col in zip(results, colors):
        if len(res["ac"]):
            lag_h = np.arange(res["ac"].shape[1]) * res["dt"]
            ax.plot(lag_h, res["ac"].mean(0), color=col, lw=2, label=res["label"])
    ax.axhline(0, color="gray", lw=1)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Patrol distance from start: a repeating peak means a fixed loop", fontsize=10)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "periodicity.png", dpi=150)
    plt.close(fig)


def cluster_trips(results, k, out):
    feats = ["hours", "max_dist_km", "fish", "fishing_share", "times_seen"]
    rows = [(res["label"], t) for res in results for t in res["trips"]]
    if len(rows) < k * 5:
        return None
    X = np.array([[t[f] for f in feats] for _, t in rows], float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    lab, _ = kmeans((X - mu) / sd, k)
    table = []
    for j in range(k):
        sel = lab == j
        entry = {"type": j + 1, "trips": int(sel.sum())}
        entry.update({f: round(float(X[sel, i].mean()), 2) for i, f in enumerate(feats)})
        entry["capture_rate"] = round(float(np.mean([rows[i][1]["outcome"] == "caught"
                                                     for i in np.flatnonzero(sel)])), 3)
        for res in results:
            mine = np.array([rows[i][0] == res["label"] for i in range(len(rows))])
            entry[f"share of {res['label']} trips"] = round(float((sel & mine).sum() / max(mine.sum(), 1)), 3)
        table.append(entry)
    with open(out / "clusters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return table


# ---------------------------------------------------------------- main
def main():
    a = argparse.ArgumentParser(description="Analyse boat movement in saved games.")
    a.add_argument("runs", nargs="+", help="label=path/to/games.npz (or just the path)")
    a.add_argument("--out", default="analysis", help="folder for the results")
    a.add_argument("--bin-km", type=float, default=5.0, help="heatmap cell size")
    a.add_argument("--near-km", type=float, default=10.0, help="'near a port' means within this distance")
    a.add_argument("--sight-km", type=float, default=10.0, help="fishing boats' sight range (ObsConfig)")
    a.add_argument("--window", type=int, nargs=2, default=[8, 16], metavar=("BEFORE", "AFTER"),
                   help="steps before and after a patrol comes into view")
    a.add_argument("--clusters", type=int, default=3, help="number of trip types for k-means (0 = off)")
    a.add_argument("--flip-y", action="store_true", help="flip the maps vertically if north is at the bottom")
    args = a.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in args.runs:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        print(f"Analysing {label}: {path}")
        res = analyse_run(label, Path(path), args)
        if res["grid"].water_share < 0.9:
            print(f"  warning: only {res['grid'].water_share:.0%} of boat positions land on water cells; "
                  "the map overlay may be misaligned")
        results.append(res)

    # summary table
    keys = []
    for r in results:
        keys += [k for k in r["summary"] if k not in keys]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([r["summary"] for r in results])

    show = [k for k in keys if k not in ("run", "file")]
    width = max(len(r["label"]) for r in results) + 2
    print("\n" + "".ljust(26) + "".join(r["label"].rjust(max(width, 12)) for r in results))
    for k in show:
        vals = []
        for r in results:
            v = r["summary"].get(k, np.nan)
            vals.append(("-" if v is None or (isinstance(v, float) and np.isnan(v)) else
                         f"{v:,.3f}" if isinstance(v, float) and abs(v) < 10 else f"{v:,.1f}").rjust(max(width, 12)))
        print(k.ljust(26) + "".join(vals))

    if args.clusters > 0:
        table = cluster_trips(results, args.clusters, out)
        if table:
            print(f"\nTrip types (k-means, k={args.clusters}); see clusters.csv")
            for t in table:
                shares = ", ".join(f"{k.replace('share of ', '')} {v:.0%}" for k, v in t.items() if k.startswith("share of"))
                print(f"  type {t['type']}: {t['hours']:.1f} h, up to {t['max_dist_km']:.0f} km from home, "
                      f"{t['fish']:.1f} fish landed, fishing {t['fishing_share']:.0%} of the time, "
                      f"caught {t['capture_rate']:.0%}  ({shares})")

    try:
        plot_all(results, args, out)
        print(f"\nCharts saved in {out}/: heatmaps.png, reaction.png, trips.png, periodicity.png")
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were made. Install it with: uv add matplotlib")
    print(f"Numbers saved in {out}/summary.csv")


if __name__ == "__main__":
    main()
