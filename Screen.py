"""
File: Screen.py
Description: Extremes-only screening of environment and system factors with the scripted baselines (no learning).
For each factor, the same worlds are run at its least and its most extreme level, everything else held at the
reference setting, and the paired differences are tested for EQUIVALENCE (two one-sided tests, TOST): a factor
whose 90 % CI of the paired difference lies inside the margin on every metric, for every baseline, is a
NON-FACTOR - the cheaper level is used from then on and the factor leaves the ablation. A factor whose CI excludes
zero beyond the margin is a FACTOR and goes into the learned-controller runs. Anything else is INCONCLUSIVE: add
worlds (--worlds) and rerun; finished worlds are kept.

Reference setting (the ablation's): 400 km^2, balanced fleet, 0 % shade (--foliage none), no satellite docks.
Use --area / --fleet to screen around another cell.

Factors (low extreme vs high extreme; edit FACTORS below to add one)
  shade      --foliage none           vs  --foliage dense
  docks      no satellite docks        vs  a dock on a regular 5 km grid (--dock-grid-km; 15 on 400 km^2)
  docks2     no satellite docks        vs  2 (the middle level; run with --factors docks2)
  plora      PLoRa range 2 km          vs  10 km
  intent     claims expire after 15 min vs 60 min
  altitude   UAVs at 30 m              vs  120 m      (optional; dropped from the reduced plan)
Baselines: greedy (true fleet AoI) and greedy_heard (UAV-local knowledge, the controller's information).

Margins (equivalence bounds on the mean paired difference, high - low)
  r_tgt ±1 % of the low level's mean     peak_aoi ±5 min     avg_aoi ±3 min
  ugv_out_min ±10 % of the low mean (at least ±10 UGV-minutes)

Outputs in --out: screen_runs.csv (one row per factor, level, baseline, world), screen_tost.csv (one row per
factor, baseline, metric) and the verdict per factor printed and in screen_verdict.csv.

Run
  python Screen.py --out screen_400 --workers 16                     # the four plan factors, 30 worlds each
  python Screen.py --out screen_400 --factors plora intent --worlds 36   # more worlds where it was inconclusive
  python Screen.py --out screen_400 --report
"""
import argparse
import contextlib
import io
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

WORLD_BASE = 3_000_000                       # disjoint from data (1,000+), pilot (500,000+) and controller worlds
FLEETS = {"density": ["--scale", "density"], "sqrt": ["--scale", "sqrt"],
          "balanced": ["--scale", "sqrt", "--ch-scale", "sqrt"]}
REFERENCE = ["--foliage", "none", "--satellite-docks", "0"]
FACTORS = {
    "shade": (["--foliage", "none"], ["--foliage", "dense"]),
    "docks": (["--satellite-docks", "0"], ["--dock-grid-km", "5"]),        # the grid spacing: --dock-grid-km
    "docks2": (["--satellite-docks", "0"], ["--satellite-docks", "2"]),     # the middle dock level (two outbuildings)
    "plora": (["--plora-m", "2000"], ["--plora-m", "10000"]),
    "intent": (["--intent-min", "15"], ["--intent-min", "60"]),
    "altitude": (["--uav-alt", "30"], ["--uav-alt", "120"]),     # not in the reduced plan; run with --factors altitude
}
DEFAULT_FACTORS = ["shade", "docks", "plora", "intent"]
# metric: (kind, bound) - "rel": bound x |mean at the low level|; "abs": bound in the metric's units
MARGINS = {"r_tgt": ("rel", 0.01), "peak_aoi": ("abs", 5.0), "avg_aoi": ("abs", 3.0), "ugv_out_min": ("rel", 0.10)}
FLOOR = {"ugv_out_min": 10.0}                # a relative margin never below this (UGV-minutes), for near-zero outage
KEEP = ["r_tgt", "r_chg", "peak_aoi", "avg_aoi", "deaths", "ugv_out_min", "ugv_drain_min", "sensor_out", "data_mb"]


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="screen_out")
    ap.add_argument("--area", type=float, default=400.0)
    ap.add_argument("--fleet", choices=tuple(FLEETS), default="balanced")
    ap.add_argument("--factors", nargs="+", choices=tuple(FACTORS), default=DEFAULT_FACTORS)
    ap.add_argument("--baselines", nargs="+", default=["greedy", "greedy_heard"])
    ap.add_argument("--worlds", type=int, default=30)
    ap.add_argument("--dock-grid-km", type=float, default=5.0,
                    help="grid spacing of the docks factor's high level (5 km = 15 docks on 400 km^2; use 3 on 36 km^2)")
    ap.add_argument("--alpha", type=float, default=0.05, help="each one-sided test; the CI shown is 1 - 2 alpha")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--report", action="store_true")
    a, rest = ap.parse_known_args(argv)
    a.world_args = rest
    FACTORS["docks"] = (FACTORS["docks"][0], ["--dock-grid-km", f"{a.dock_grid_km:g}"])
    return a


def world_ns(area, fleet, level_args, extra):
    import VAE_test as V
    b = V.parse(["collect", "--out", "__screen_no_folder__", "--area-km2", str(area)] + FLEETS[fleet]
                + REFERENCE + list(level_args) + list(extra))
    b.verbose = False
    b.chg_energy, b.oracle_intent = "raw", "fresh"
    return b


def run_one(job):
    factor, level, baseline, w, area, fleet, level_args, extra = job
    import torch
    torch.set_num_threads(1)
    import Ctrl_test as C
    b = world_ns(area, fleet, level_args, extra)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        out = C.run_world(WORLD_BASE + w, b, C.BaselineAgent(baseline))
    m = out["metrics"]
    return dict(factor=factor, level=level, baseline=baseline, world=w, area_km2=area, fleet=fleet,
                args=" ".join(level_args), **{k: float(m[k]) for k in KEEP if k in m}, run_s=time.time() - t0)


def append(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def tost(diff, bound, alpha):
    """Paired TOST on the mean difference: equivalent when the (1 - 2 alpha) CI lies inside [-bound, bound]."""
    from scipy import stats
    x = np.asarray(diff, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return dict(n=n, mean=np.nan, lo=np.nan, hi=np.nan, p_tost=np.nan, p_diff=np.nan)
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(n)
    if se == 0:
        se = 1e-12
    q = stats.t.ppf(1 - alpha, n - 1)
    p_lo = 1 - stats.t.cdf((m + bound) / se, n - 1)      # H0: diff <= -bound
    p_hi = stats.t.cdf((m - bound) / se, n - 1)          # H0: diff >= +bound
    p_diff = 2 * (1 - stats.t.cdf(abs(m) / se, n - 1))   # ordinary test of no difference
    return dict(n=n, mean=m, lo=m - q * se, hi=m + q * se, p_tost=max(p_lo, p_hi), p_diff=p_diff)


def report(a):
    path = os.path.join(a.out, "screen_runs.csv")
    if not os.path.exists(path):
        raise SystemExit(f"no {path} yet")
    d = pd.read_csv(path)
    rows = []
    for (factor, base), g in d.groupby(["factor", "baseline"], sort=False):
        lo, hi = g[g.level == "low"].set_index("world"), g[g.level == "high"].set_index("world")
        w = lo.index.intersection(hi.index)                # paired: the same worlds at both levels
        for k, (kind, bnd) in MARGINS.items():
            if k not in g.columns:
                continue
            base_mean = lo.loc[w, k].mean()
            bound = bnd * abs(base_mean) if kind == "rel" else bnd
            bound = max(bound, FLOOR.get(k, 1e-9))
            t = tost(hi.loc[w, k].values - lo.loc[w, k].values, bound, a.alpha)
            verdict = ("equivalent" if t["lo"] > -bound and t["hi"] < bound else
                       "different" if (t["lo"] > bound or t["hi"] < -bound) else
                       "shift" if t["p_diff"] < a.alpha else "inconclusive")
            rows.append(dict(factor=factor, baseline=base, metric=k, low_mean=base_mean, high_mean=hi.loc[w, k].mean(),
                             margin=bound, verdict=verdict, **t))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(a.out, "screen_tost.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s[["factor", "baseline", "metric", "n", "low_mean", "high_mean", "mean", "lo", "hi", "margin", "p_tost",
             "p_diff", "verdict"]].round(4).to_string(index=False))
    ver = []
    for f, g in s.groupby("factor", sort=False):
        v = ("NON-FACTOR (use the cheaper level)" if (g.verdict == "equivalent").all() else
             "FACTOR (into the controller runs)" if g.verdict.isin(["different", "shift"]).any() else
             "INCONCLUSIVE (add worlds)")
        n = int(g.n.min())
        ver.append(dict(factor=f, verdict=v, worlds=n, low=" ".join(FACTORS[f][0]), high=" ".join(FACTORS[f][1])))
    v = pd.DataFrame(ver)
    v.to_csv(os.path.join(a.out, "screen_verdict.csv"), index=False)
    print("\n" + v.to_string(index=False))
    print("\nequivalent: the 90 % CI of the paired difference lies inside the margin; different: outside it; "
          "shift: nonzero but not clearly past the margin (a real, maybe small, effect); inconclusive: neither",
          flush=True)


def main(argv=None):
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.report:
        report(a)
        return
    path = os.path.join(a.out, "screen_runs.csv")
    have = set()
    if os.path.exists(path):
        d = pd.read_csv(path)
        have = set(zip(d.factor, d.level, d.baseline, d.world))
    for f in a.factors:
        lo, hi = (vars(world_ns(a.area, a.fleet, FACTORS[f][i], a.world_args)) for i in (0, 1))
        if all(str(lo[k]) == str(hi[k]) for k in lo):
            print(f"note: {f}: both levels give the same world at {a.area:g} km^2 (e.g. a dock grid coarser than the "
                  "farm); its verdict will be trivially equivalent", flush=True)
    jobs = [(f, lev, bl, w, a.area, a.fleet, FACTORS[f][i], a.world_args)
            for f in a.factors for i, lev in enumerate(("low", "high")) for bl in a.baselines for w in range(a.worlds)
            if (f, lev, bl, w) not in have]
    print(f"screen: {len(jobs)} runs ({len(a.factors)} factors x 2 levels x {len(a.baselines)} baselines x "
          f"{a.worlds} worlds, minus finished) at {a.area:g} km^2 {a.fleet}, {a.workers} worker(s)", flush=True)
    import multiprocessing as mp
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for n, row in enumerate(ex.map(run_one, jobs), 1):
            append(path, row)
            print(f"[{n}/{len(jobs)}] {row['factor']} {row['level']} {row['baseline']} world {row['world']}: "
                  f"r_tgt {row['r_tgt']:.4f}  peak AoI {row['peak_aoi']:.0f}  UGV-out {row['ugv_out_min']:.0f}  "
                  f"({row['run_s']:.0f}s, {time.time() - t0:.0f}s total)", flush=True)
    report(a)


if __name__ == "__main__":
    main()
