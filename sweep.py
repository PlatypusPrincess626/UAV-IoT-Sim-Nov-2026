"""
File: sweep.py
Description: Runs the ablation plan (sweep_plan.py) step by step, resumably.

Every step is one command of the existing scripts. A finished step leaves a marker in <root>/.sweep/<id>.json and
is skipped next time; a step whose command changed (edited plan) runs again. The scripts themselves skip finished
work (episodes, fits, controllers, evaluated worlds), so rerunning a step that was cut off resumes it, and killing
the sweep at any point loses at most the step in progress's current unit.

A failed step is recorded and the steps that need it are skipped; independent steps go on (--stop-on-error stops
instead). Failed steps are tried again on the next sweep. Steps whose condition is not met (e.g. a PPO check for a
factor the screen called a non-factor) are listed, not run; they are checked again on the next sweep.

Run (from this folder; data and results go under --root)
  python sweep.py --root /home/exx/Documents/ablation --list                  # plan, status, hours
  python sweep.py --root /home/exx/Documents/ablation --workers 16            # run everything pending, in order
  python sweep.py --root ... --only screen.*                                  # only the screens
  python sweep.py --root ... --only dense.* bal400.ctrl --dry-run             # print the commands
  python sweep.py --root ... --redo dense.ctrl                                # forget a marker and run it again
  python sweep.py --root ... --collate                                        # gather every result into <root>/results
Logs: <root>/logs/<id>.log (also echoed to the terminal). Sweep history: <root>/logs/sweep.log.
"""
import argparse
import fnmatch
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder for every data set and result of the ablation")
    ap.add_argument("--plan", default=os.path.join(HERE, "sweep_plan.py"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", nargs="+", default=None, help="step ids or patterns (screen.* dense.ctrl ...)")
    ap.add_argument("--skip", nargs="+", default=[], help="step ids or patterns to leave out")
    ap.add_argument("--list", action="store_true", help="show the plan with each step's status and stop")
    ap.add_argument("--dry-run", action="store_true", help="print the commands that would run")
    ap.add_argument("--redo", nargs="+", default=[], help="forget these steps' markers first")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--collate", action="store_true", help="only gather the results into <root>/results")
    return ap.parse_args(argv)


def load_plan(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("sweep_plan", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids = [s["id"] for s in mod.STEPS]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"{path}: duplicate step ids {sorted(dup)}")
    for s in mod.STEPS:
        for d in s.get("after", []):
            if d not in ids:
                raise SystemExit(f"{path}: step {s['id']} waits for unknown step {d}")
    return mod


def render(step, plan, a):
    """Fill {root}, {workers}, {device} and the plan's VARS (which may themselves use them) into the command."""
    vals = dict(root=os.path.abspath(a.root), workers=a.workers, device=a.device)
    for k, v in plan.VARS.items():
        vals[k] = v.format(**vals)
    out = []
    for tok in step["cmd"]:
        f = tok.format(**vals)
        out += f.split() if tok != f and "{" in tok and any(f"{{{k}}}" in tok for k in plan.VARS) else [f]
        # a token holding a VAR may expand to several flags; any other token is kept whole (it may hold spaces)
    return out


def marker(a, sid):
    return os.path.join(a.root, ".sweep", sid + ".json")


def status(a, step, cmd):
    p = marker(a, step["id"])
    if not os.path.exists(p):
        return "pending"
    m = json.load(open(p))
    if m.get("cmd") != cmd:
        return "changed"
    return m.get("status", "?")


def selected(sid, a):
    if a.only and not any(fnmatch.fnmatch(sid, p) for p in a.only):
        return False
    return not any(fnmatch.fnmatch(sid, p) for p in a.skip)


def log(a, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(a.root, "logs", "sweep.log"), "a") as f:
        f.write(line + "\n")


def run_step(a, step, cmd):
    lp = os.path.join(a.root, "logs", step["id"] + ".log")
    t0 = time.time()
    with open(lp, "a") as lf:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {shlex.join(cmd)}\n")
        lf.flush()
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(f"[{step['id']}] {line}")
                sys.stdout.flush()
            rc = p.wait()
        except KeyboardInterrupt:
            p.terminate()
            p.wait()
            lf.write("\n===== interrupted\n")
            raise
    return rc, time.time() - t0


def cmd_list(a, plan):
    tot = left = 0.0
    print(f"{'step':24s} {'status':10s} {'hours':>6s}  note")
    for s in plan.STEPS:
        cmd = render(s, plan, a)
        st = status(a, s, cmd)
        if st != "done" and s.get("when"):
            ok, why = s["when"](a.root)
            st = st if ok else "waiting"
        h = float(s.get("hours", 0))
        tot += h
        left += h if st not in ("done",) else 0.0
        print(f"{s['id']:24s} {st:10s} {h:6.1f}  {s.get('note', '')}")
    print(f"\nabout {tot:.0f} machine-hours in the plan, {left:.0f} not done "
          f"(includes conditional steps that may never run)")


def collate(a):
    """One table per result type across every folder under root, each row tagged with its folder and the farm
    from its manifest. Comparisons are only ever made inside one folder (same data, same worlds); the farm columns
    are there so a plot never pairs results from different farms by accident."""
    import glob
    import pandas as pd
    out = os.path.join(a.root, "results")
    os.makedirs(out, exist_ok=True)
    kinds = {  # file each script writes: merged table in <root>/results
        "ctrl_summary.csv": "controller",              # Ctrl_test / Dreamer_test: mean over seeds per arm
        "ctrl_paired.csv": "controller_paired",        # paired differences between arms on the same worlds
        "ctrl_eval.csv": "controller_eval",            # one row per arm, seed and test world
        "ctrl_train.csv": "controller_train",          # learning curves and validation checkpoints
        "lyap_summary.csv": "lyap",                    # Lyap_test: dreams, memory content, certificates per arm
        "lyap_paired.csv": "lyap_paired",
        "lyap_runs.csv": "lyap_runs",                  # one row per arm and seed
        "memory_summary.csv": "mem",                   # Mem_test: memory on each V (PCA, VAE, DIAMOND, ...)
        "memory_paired.csv": "mem_paired",
        "summary_ch.csv": "v_token",                   # VAE_test: compression of the charger token
        "summary_map.csv": "v_map",                    # VAE_test: compression of the map
        "gaps.csv": "v_gaps",                          # best linear vs VAE
        "screen_tost.csv": "screen_tost",              # Screen: per factor, baseline and metric
        "screen_verdict.csv": "screen",
        "screen_runs.csv": "screen_runs",              # one row per factor, level, baseline and world
    }
    for fname, tag in kinds.items():
        rows = []
        for p in sorted(glob.glob(os.path.join(a.root, "**", fname), recursive=True)):
            if os.path.abspath(p).startswith(out + os.sep):
                continue
            try:
                d = pd.read_csv(p)
            except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
                print(f"collate: skipped {os.path.relpath(p, a.root)} ({type(e).__name__}: an empty or unreadable "
                      "file, e.g. a paired table from a folder with a single arm)", flush=True)
                continue
            if d.empty:
                continue
            tags = {"folder": os.path.relpath(os.path.dirname(p), a.root)}
            man = os.path.join(os.path.dirname(p), "manifest.json")
            if os.path.exists(man):
                m = json.load(open(man))
                for k in ("area_km2", "uavs", "satellite_docks", "shade", "chg_energy", "priv", "teacher_info",
                          "shield_info", "encoder", "learner", "ugv_penalty", "near_ch", "code"):
                    tags[k] = str(m.get(k)) if isinstance(m.get(k), list) else m.get(k)
            d = pd.concat([pd.DataFrame({k: [v] * len(d) for k, v in tags.items()}), d.reset_index(drop=True)], axis=1)
            rows.append(d)
        if rows:
            r = pd.concat(rows, ignore_index=True)
            r.to_csv(os.path.join(out, f"{tag}.csv"), index=False)
            print(f"collate: {tag}.csv  {len(r)} rows from {len(rows)} folder(s)", flush=True)
    codes = set()
    for p in glob.glob(os.path.join(a.root, "**", "manifest.json"), recursive=True):
        codes.add(json.load(open(p)).get("code"))
    if len(codes) > 1:
        print(f"note: controller folders were made with {len(codes)} code versions {sorted(c for c in codes if c)}; "
              "compare within a folder, and check the manifests before comparing across", flush=True)


def main(argv=None):
    a = parse(argv)
    a.root = os.path.abspath(a.root)
    for d in (".sweep", "logs"):
        os.makedirs(os.path.join(a.root, d), exist_ok=True)
    if a.collate:
        collate(a)
        return
    plan = load_plan(a.plan)
    for pat in a.redo:
        for s in plan.STEPS:
            if fnmatch.fnmatch(s["id"], pat) and os.path.exists(marker(a, s["id"])):
                os.remove(marker(a, s["id"]))
                print(f"redo: forgot {s['id']}", flush=True)
    if a.list:
        cmd_list(a, plan)
        return
    state = {}                                            # id -> done / failed / skipped / waiting
    for s in plan.STEPS:
        cmd = render(s, plan, a)
        st = status(a, s, cmd)
        if st == "done":
            state[s["id"]] = "done"
    log(a, f"sweep start: {sum(v == 'done' for v in state.values())}/{len(plan.STEPS)} steps already done")
    for s in plan.STEPS:
        sid = s["id"]
        if state.get(sid) == "done":
            continue
        cmd = render(s, plan, a)
        if not selected(sid, a):
            state[sid] = "unselected"
            continue
        blocked = [d for d in s.get("after", []) if state.get(d) != "done"]
        if blocked:
            state[sid] = "skipped"
            log(a, f"{sid}: waits for {', '.join(f'{d} ({state.get(d, 'not run')})' for d in blocked)}; skipped")
            continue
        if s.get("when"):
            ok, why = s["when"](a.root)
            if not ok:
                state[sid] = "waiting"
                log(a, f"{sid}: {why}; not run")
                continue
        if a.dry_run:
            print(f"{sid}:\n  {shlex.join(cmd)}", flush=True)
            state[sid] = "done"                           # so the dry run shows the steps after it too
            continue
        log(a, f"{sid}: start  ({s.get('note', '')})\n  {shlex.join(cmd)}")
        rc, dt = run_step(a, s, cmd)
        st = "done" if rc == 0 else "failed"
        json.dump(dict(id=sid, cmd=cmd, status=st, rc=rc, hours=dt / 3600, finished=time.strftime("%Y-%m-%d %H:%M:%S")),
                  open(marker(a, sid), "w"), indent=1)
        state[sid] = st
        log(a, f"{sid}: {st} (exit {rc}) after {dt / 3600:.2f} h")
        if st == "failed" and a.stop_on_error:
            log(a, "stopping (--stop-on-error)")
            break
    n = {k: sum(v == k for v in state.values()) for k in ("done", "failed", "skipped", "waiting")}
    log(a, "sweep end: " + ", ".join(f"{v} {k}" for k, v in n.items() if v))
    if not a.dry_run:
        try:
            collate(a)
        except Exception as e:                            # the runs are safe on disk; only the merged tables failed
            log(a, f"collate failed ({type(e).__name__}: {e}); rerun with --collate")


if __name__ == "__main__":
    main()
