"""
File: sweep_plan.py
Description: The reduced ablation as a list of steps for sweep.py. Edit here, not in sweep.py.

Each step is a dict:
  id       unique name (also the log file name); steps run in the order listed
  cmd      the command, as a list; {root}, {workers}, {device} and the names in VARS are filled in
  after    ids that must have finished first (a failed or skipped step skips the steps after it)
  when     optional function(root) -> (run?, reason): decides at run time (e.g. from a screen's verdict)
  hours    rough machine-hours on the 16-worker GPU machine, for --list
  note     one line shown by --list

Blocks (the plan doc's "Runs still required"; order = the doc's order):
  screen    scripted baselines at the factors' extremes, TOST verdicts (Screen.py)
  dense     400 km^2 constant density, charge-reward fix, 9 seeds none / LSTM / LREN
  bal400    400 km^2 balanced (the reference cell), 9 seeds none / LREN, 3 seeds LSTM, oracle
  bal120    120 km^2 balanced, same arms
  a36       36 km^2 (both fleet rules give 6 UAVs), same arms
  check     PPO checks, only for factors the screens call FACTOR
  offline   V and M offline tests at the reference cell: token size, latent bits, gamma
  sota      DreamerV3 RSSM (M arm + PPO on it), the whole DreamerV3 agent, DIAMOND as V

Seeds: 9 memory fits for 9 controller seeds (one each), as asked; --mem-seeds 3 would share 3 fits instead.
Every new collection is at 0 % shade (--foliage none), the ablation's reference. Earlier folders (default foliage,
raw charge reward) are not reused: they stay as the "before" points of the charge-reward fix.
"""

VARS = dict(
    # V and M: PCA token k16 + DCT map k32 (defaults), LREN recipe D
    FIXD="--lren-mse 10 --lren-select dream --lren-init slow --lren-dream 12 --lren-ema 6 12 36",
    LREN="lren@0.97g30",
    # C: candidate set auto, 600 PPO episodes, charge-reward fix, oracle claims expire like heard ones
    CTRL="--k-token 16 --near-ch auto --train-episodes 600 --chg-energy need --oracle-intent expire",
    SHADE="--foliage none",
    BAL="--scale sqrt --ch-scale sqrt",
    DENSE="--scale density",
)

CELLS = {  # id: (data folder under root, area, fleet flags, minibatch)
    "dense": ("ab_400_dense", 400, "{DENSE}", 2048),
    "bal400": ("ab_400_bal", 400, "{BAL}", 256),
    "bal120": ("ab_120_bal", 120, "{BAL}", 256),
    "a36": ("ab_36", 36, "", 256),
}
SEEDS_MAIN = 9                     # none and LREN
SEEDS_LSTM = {"dense": 9, "a36": 9}   # LSTM: 9 where memory helps (dense farm, 36 km^2), 3 elsewhere
SEEDS_ORACLE = 3


def _split(s):
    return s.split()


def cell_steps(cid):
    folder, area, fleet, mb = CELLS[cid]
    d = "{root}/" + folder
    world = f"--area-km2 {area} {fleet} {{SHADE}}"
    lstm = SEEDS_LSTM.get(cid, 3)
    ctrl = f"python Ctrl_test.py all --out {d} {{CTRL}} {{FIXD}} --minibatch {mb} --workers {{workers}} --device {{device}}"
    big = area >= 400
    return [
        dict(id=f"{cid}.collect", hours=6 if big else 2, note=f"collect {area} km^2 + V tests (PCA vs VAE)",
             cmd=_split(f"python VAE_test.py all --out {d} {world} --workers {{workers}}")),
        dict(id=f"{cid}.mem", after=[f"{cid}.collect"], hours=1, note="memory tests (Mem_test)",
             cmd=_split(f"python Mem_test.py all --out {d} --k-token 16 --device {{device}}")),
        dict(id=f"{cid}.lyap", after=[f"{cid}.collect"], hours=5 if big else 2,
             note="LSTM vs LREN-D: dreams, memory content, certificates (3 seeds)",
             cmd=_split(f"python Lyap_test.py all --out {d} --lyap-out {d}/lyap_fixD --k-token 16 --seeds 3 "
                        f"--arms lstm lren --gammas 30 {{FIXD}} --device {{device}}")),
        dict(id=f"{cid}.ctrl", after=[f"{cid}.collect"], hours=(30 if cid == "dense" else 8 if big else 4),
             note=f"PPO: none + LREN, {SEEDS_MAIN} seeds (9 memory fits)",
             cmd=_split(f"{ctrl} --seeds {SEEDS_MAIN} --memories none {{LREN}}")),
        dict(id=f"{cid}.ctrl_lstm", after=[f"{cid}.ctrl"], hours=(18 if cid == "dense" else 3 if big else 1),
             note=f"PPO: LSTM, {lstm} seeds",
             cmd=_split(f"{ctrl} --seeds {lstm} --memories lstm")),
        dict(id=f"{cid}.ctrl_oracle", after=[f"{cid}.ctrl"], hours=2 if big else 1,
             note=f"PPO upper bound: oracle+none, {SEEDS_ORACLE} seeds",
             cmd=_split(f"{ctrl} --seeds {SEEDS_ORACLE} --memories oracle+none")),
    ]


def screen_verdict(root, out, factor):
    import os
    import pandas as pd
    p = os.path.join(root, out, "screen_verdict.csv")
    if not os.path.exists(p):
        return None
    v = pd.read_csv(p)
    v = v[v.factor == factor]
    return None if v.empty else str(v.verdict.iloc[0])


def check_when(out, factor):
    def f(root):
        v = screen_verdict(root, out, factor)
        if v is None:
            return False, f"no screen verdict for {factor} yet"
        if v.startswith("NON-FACTOR"):
            return False, f"{factor} is a non-factor: no PPO check needed"
        if v.startswith("INCONCLUSIVE"):
            return False, f"{factor} screen inconclusive: rerun the screen with more --worlds first"
        return True, f"{factor} is a factor: PPO check at its high extreme"
    return f


SCREEN = "python Screen.py --out {root}/screen_%s --area %s --fleet %s --workers {workers}"
CHECKS = {  # factor: world flags of its high extreme (the reference cell otherwise)
    "shade": "--foliage dense",
    "docks": "--foliage none --dock-grid-km 5",
    "plora": "--foliage none --plora-m 10000",
    "intent": "--foliage none --intent-min 60",
}

STEPS = []
# 1. screens (no learning): the four plan factors at the reference cell, docks at every size, docks' middle level
STEPS += [
    dict(id="screen.400bal", hours=4, note="shade, docks (0 / 2 / grid), PLoRa, intent at 400 km^2 balanced (TOST)",
         cmd=_split(SCREEN % ("400", 400, "balanced") + " --factors shade docks docks2 plora intent")),
    dict(id="screen.400dense", hours=4, note="the same factors on the dense farm",
         cmd=_split(SCREEN % ("400dense", 400, "density") + " --factors shade docks docks2 plora intent")),
    dict(id="screen.120docks", hours=1, note="docks at 120 km^2",
         cmd=_split(SCREEN % ("120", 120, "balanced") + " --factors docks")),
    dict(id="screen.36docks", hours=0.5, note="docks at 36 km^2 (5 km grid = farmhouse only; uses a 3 km grid)",
         cmd=_split(SCREEN % ("36", 36, "balanced") + " --factors docks --dock-grid-km 3")),
    dict(id="screen.400bal_shade60", after=["screen.400bal"], hours=0.4,
         note="shade at 400 km^2 balanced was inconclusive at 30 worlds: 30 more (60 in all)",
         cmd=_split(SCREEN % ("400", 400, "balanced") + " --factors shade --worlds 60")),
]
# 2-5. core cells, in the doc's order
for c in ("dense", "bal400", "bal120", "a36"):
    STEPS += cell_steps(c)
# 6. PPO checks for factors the 400 km^2 screen calls FACTOR (none + LREN, 3 seeds, new collection)
for f, flags in CHECKS.items():
    d = "{root}/ab_400_bal_" + f
    STEPS += [
        dict(id=f"check.{f}.collect", after=["screen.400bal", "screen.400bal_shade60"],
             when=check_when("screen_400", f), hours=6,
             note=f"collect 400 km^2 balanced at {f}'s high extreme (only if {f} is a factor)",
             cmd=_split(f"python VAE_test.py collect --out {d} --area-km2 400 {{BAL}} {flags} --workers {{workers}}")),
        dict(id=f"check.{f}.ctrl", after=[f"check.{f}.collect"], when=check_when("screen_400", f), hours=5,
             note=f"PPO none + LREN, 3 seeds at {f}'s high extreme",
             cmd=_split(f"python Ctrl_test.py all --out {d} {{CTRL}} {{FIXD}} --minibatch 256 --workers {{workers}} "
                        f"--device {{device}} --seeds 3 --memories none {{LREN}}")),
    ]
# 7. V and M offline at the reference cell (reuse its collection)
R = "{root}/ab_400_bal"
DREAMER = ("--k-token 16 --near-ch auto --chg-energy need --reward-scale 100 --eval-policy sample "
           "--workers {workers} --device {device} --seeds 3")
LY = f"python Lyap_test.py all --out {R} --seeds 3 --arms lren --gammas 30 {{FIXD}} --device {{device}}"
STEPS += [
    dict(id="offline.k8", after=["bal400.collect"], hours=3, note="token k = 8",
         cmd=_split(f"{LY} --k-token 8 --lyap-out {R}/lyap_k8")),
    dict(id="offline.k32", after=["bal400.collect"], hours=3, note="token k = 32",
         cmd=_split(f"{LY} --k-token 32 --lyap-out {R}/lyap_k32")),
    dict(id="offline.bits32", after=["bal400.collect"], hours=3, note="float latents (no quantisation) vs 8-bit",
         cmd=_split(f"{LY} --k-token 16 --latent-bits 32 --lyap-out {R}/lyap_bits32")),
    dict(id="offline.bits4", after=["bal400.collect"], hours=3, note="4-bit latents (the cheap extreme)",
         cmd=_split(f"{LY} --k-token 16 --latent-bits 4 --lyap-out {R}/lyap_bits4")),
    dict(id="offline.gamma", after=["bal400.collect"], hours=4, note="certified gain gamma 10 vs 100",
         cmd=_split(f"python Lyap_test.py all --out {R} --seeds 3 --arms lren --gammas 10 100 {{FIXD}} "
                    f"--k-token 16 --lyap-out {R}/lyap_gamma --device {{device}}")),
]
# 8. SoTA world models at the reference cell
STEPS += [
    dict(id="sota.rssm", after=["bal400.collect"], hours=6,
         note="DreamerV3 RSSM as the M arm: dreams, memory content, 3 seeds (LSTM/LREN: bal400.lyap)",
         cmd=_split(f"python Lyap_test.py all --out {R} --seeds 3 --arms rssm --k-token 16 --lyap-out {R}/lyap_rssm "
                    f"--device {{device}}")),
    dict(id="sota.rssm_ctrl", after=["bal400.ctrl"], hours=6, note="PPO on the RSSM memory, 3 seeds (same folder as PPO)",
         cmd=_split(f"python Ctrl_test.py all --out {R} {{CTRL}} {{FIXD}} --minibatch 256 --workers {{workers}} "
                    f"--device {{device}} --seeds 3 --memories rssm")),
    dict(id="sota.dreamer_purge", after=["bal400.ctrl"], hours=0.0,
         note="remove the first DreamerV3 run (reward too small for its return normalisation; arm 'dreamerv3')",
         cmd=_split(f"python Dreamer_test.py purge --out {R} --arm-name dreamerv3")),
    dict(id="sota.dreamer", after=["sota.dreamer_purge"], hours=3,
         note="whole DreamerV3 agent from scratch (as published), reward scaled, 3 seeds (arm dreamerv3_s)",
         cmd=_split(f"python Dreamer_test.py all --out {R} {DREAMER} --dreamer-warm-start none --arm-name dreamerv3_s")),
    dict(id="sota.dreamer_ws", after=["sota.dreamer_purge"], hours=4,
         note="whole DreamerV3 agent with the PPO controllers' greedy warm start, 3 seeds (arm dreamerv3_ws)",
         cmd=_split(f"python Dreamer_test.py all --out {R} {DREAMER} --dreamer-warm-start greedy --arm-name dreamerv3_ws")),
    dict(id="sota.diamond", after=["bal400.collect"], hours=4, note="DIAMOND diffusion as the V arm (compression tests)",
         cmd=_split(f"python VAE_test.py run --out {R} --methods diamond --ch-budgets 8 16 32 --map-budgets 32 128 "
                    f"--seeds 3 --device {{device}}")),
    dict(id="sota.diamond_report", after=["sota.diamond"], hours=0.05,
         note="rebuild summary_ch/map.csv and report.png with DIAMOND's rows ('run' alone does not)",
         cmd=_split(f"python VAE_test.py report --out {R}")),
    dict(id="sota.diamond_mem", after=["sota.diamond", "bal400.mem"], hours=3,
         note="M on DIAMOND's latents vs PCA and VAE (Mem_test)",
         cmd=_split(f"python Mem_test.py all --out {R} --k-token 16 --diamond --device {{device}}")),
]


# 9. Balanced-farm follow-ups at the reference cell (400 km^2 balanced), LREN, 3 seeds each
def copy_models(dst, src=None):
    """Reuse a cell's fitted V, M and destination forecast (bal400.ctrl's by default) in another controller folder,
    so a controller-only change (penalty, candidate set, critic, teacher) does not refit the memories. Existing
    files are kept."""
    src = src or f"{R}/controller"
    return ["bash", "-c", f"mkdir -p {dst}/models && cp -n {src}/models/* {dst}/models/ && "
                          f"cp -n {src}/fit_config.json {dst}/ 2>/dev/null; true"]


def ema_improved(root):
    """Run PPO on the slower averages only if they improved the memory offline (charge R^2 +0.01, or the
    12-step dream error 5 % lower) against recipe D's averages."""
    import os
    import pandas as pd
    p_new = os.path.join(root, "ab_400_bal", "lyap_ema144", "lyap_summary.csv")
    p_old = os.path.join(root, "ab_400_bal", "lyap_fixD", "lyap_summary.csv")
    if not (os.path.exists(p_new) and os.path.exists(p_old)):
        return False, "offline test of the slower averages not finished"
    n = pd.read_csv(p_new).set_index("arm")
    o = pd.read_csv(p_old).set_index("arm")
    arm = "lren@0.97g30"
    if arm not in n.index or arm not in o.index:
        return False, "no LREN row to compare"
    d_r2 = float(n.loc[arm, "val_mem_soc_r2"] - o.loc[arm, "val_mem_soc_r2"])
    d_dream = float(n.loc[arm, "val_roll12_fvu"] / o.loc[arm, "val_roll12_fvu"] - 1)
    ok = d_r2 >= 0.01 or d_dream <= -0.05
    return ok, (f"slower averages: charge R^2 {d_r2:+.3f}, 12-step dream {100 * d_dream:+.1f} % vs recipe D; "
                + ("PPO on them" if ok else "no clear gain, PPO skipped"))


EMA_SLOW = "--lren-mse 10 --lren-select dream --lren-init slow --lren-dream 12 --lren-ema 6 12 36 72 144"
PPO_LREN = (f"python Ctrl_test.py all --out {R} {{CTRL}} {{FIXD}} --minibatch 256 --workers {{workers}} "
            f"--device {{device}} --seeds 3 --memories {{LREN}}")
for pen in ("0", "0.25", "0.5"):
    tag = "pen" + pen.replace(".", "")
    STEPS += [
        dict(id=f"bal400.{tag}.models", after=["bal400.ctrl"], hours=0.0, note="reuse the fitted V and M",
             cmd=copy_models(f"{R}/ctrl_{tag}")),
        dict(id=f"bal400.{tag}", after=[f"bal400.{tag}.models"], hours=5,
             note=f"routing vs outage trade-off: --ugv-penalty {pen} (1.0 = bal400.ctrl)",
             cmd=_split(f"{PPO_LREN} --ugv-penalty {pen} --ctrl-out {R}/ctrl_{tag}")),
    ]
STEPS += [
    dict(id="bal400.near16.models", after=["bal400.ctrl"], hours=0.0, note="reuse the fitted V and M",
         cmd=copy_models(f"{R}/ctrl_near16")),
    dict(id="bal400.near16", after=["bal400.near16.models"], hours=5,
         note="wider destination set: 16 nearest chargers (auto is about 11 here)",
         cmd=_split(f"{PPO_LREN} --near-ch 16 --ctrl-out {R}/ctrl_near16")),
    dict(id="offline.ema144", after=["bal400.collect"], hours=6,
         note="LREN with slower averages (6 12 36 72 144 steps) for long gaps between visits",
         cmd=_split(f"python Lyap_test.py all --out {R} --seeds 3 --arms lren --gammas 30 {EMA_SLOW} --k-token 16 "
                    f"--lyap-out {R}/lyap_ema144 --device {{device}}")),
    dict(id="bal400.ema144", after=["offline.ema144", "bal400.ctrl"], when=ema_improved, hours=8,
         note="PPO on the slower-average LREN (only if it improved offline)",
         cmd=_split(f"python Ctrl_test.py all --out {R} {{CTRL}} {EMA_SLOW} --minibatch 256 --workers {{workers}} "
                    f"--device {{device}} --seeds 3 --memories {{LREN}} --ctrl-out {R}/ctrl_ema144")),
]


# 10. Is PPO the limit? (LREN, 3 seeds, at the reference cell and on the dense farm; memories reused)
#   privactor  the policy also sees the simulator's true AoI and destinations (greedy's information; NOT deployable):
#              reaching greedy (0.232 balanced) means the gap is information, not the learner
#   mappo      centralized critic (MAPPO-style): only the value heads see that information, during training;
#              the deployed policy is unchanged. The standard fix for many agents learning at once
#   fullteach  warm start from a full-information greedy teacher, then PPO ("learning by cheating"); deployable
D = "{root}/ab_400_dense"
LEARNER = {"privactor": "--priv actor", "mappo": "--priv critic", "fullteach": "--teacher-info full"}
for cell, data, mb, h in (("bal400", R, 256, 4), ("dense", D, 2048, 6)):
    for tag, flags in LEARNER.items():
        out = f"{data}/ctrl_{tag}"
        STEPS += [
            dict(id=f"{cell}.{tag}.models", after=[f"{cell}.ctrl"], hours=0.0, note="reuse the fitted V and M",
                 cmd=copy_models(out, f"{data}/controller")),
            dict(id=f"{cell}.{tag}", after=[f"{cell}.{tag}.models"], hours=h,
                 note={"privactor": "PPO with greedy's information in the policy (upper bound, not deployable)",
                       "mappo": "PPO with a centralized critic (deployable policy)",
                       "fullteach": "PPO warm-started from a full-information teacher (deployable policy)"}[tag],
                 cmd=_split(f"python Ctrl_test.py all --out {data} {{CTRL}} {{FIXD}} --minibatch {mb} "
                            f"--workers {{workers}} --device {{device}} --seeds 3 --memories {{LREN}} {flags} "
                            f"--ctrl-out {out}")),
        ]


# 11. Follow-ups to section 10 (LREN, 3 seeds, memories reused)
#   Balanced: the privileged actor already saw true AoI, UGV charge and every UAV's true destination and still
#   stopped at 0.226, while the oracle arm reached 0.230. The oracle arm also gives the shield and charger diversion
#   (devices_uav.known_charge) every UGV's true charge; the controller arms do not. --shield-info true gives every
#   policy in the run (greedy and the other baselines included) that alone, to see whether the remaining gap sits
#   in the low-level charging rules rather than in the destination policy.
#   Dense: privactor (which already warm-starts from the full-information teacher) and fullteach started far below
#   plain PPO after the warm start (0.316 / 0.310 vs 0.396) and were still rising at 600 episodes; rerun them for
#   1200 episodes so the upper bound and the deployable variant have time to converge.
FOLLOW = [
    ("bal400", R, 256, 5, "shield", "--shield-info true",
     "true UGV charge for the shield and diversion only, every policy in the run (diagnostic)"),
    ("bal400", R, 256, 5, "privshield", "--priv actor --shield-info true",
     "privileged actor plus true UGV charge for the shield (upper bound, not deployable)"),
    ("dense", D, 2048, 12, "privactor1200", "--priv actor --train-episodes 1200",
     "privileged actor with full-information warm start, 1200 episodes (upper bound, not deployable)"),
    ("dense", D, 2048, 12, "fullteach1200", "--teacher-info full --train-episodes 1200",
     "full-information teacher warm start, 1200 episodes (deployable policy)"),
]
for cell, data, mb, h, tag, flags, note in FOLLOW:
    out = f"{data}/ctrl_{tag}"
    STEPS += [
        dict(id=f"{cell}.{tag}.models", after=[f"{cell}.ctrl"], hours=0.0, note="reuse the fitted V and M",
             cmd=copy_models(out, f"{data}/controller")),
        dict(id=f"{cell}.{tag}", after=[f"{cell}.{tag}.models"], hours=h, note=note,
             cmd=_split(f"python Ctrl_test.py all --out {data} {{CTRL}} {{FIXD}} --minibatch {mb} "
                        f"--workers {{workers}} --device {{device}} --seeds 3 --memories {{LREN}} {flags} "
                        f"--ctrl-out {out}")),
    ]


# 12. Other learners, smoke tests first (LREN, 1 seed, 120 episodes, 10 evaluation worlds, memories reused)
#   attn  attention encoder with PPO: chargers pool over the 8 nearest other UAVs (this UAV's own record of them),
#         one transformer block over the chargers, the current charger attends to the rest (--encoder attn)
#   ddqn  Double DQN on the published network (Q heads), replay, soft target, epsilon-greedy, teacher
#         demonstrations in the replay (DQfD) (--learner ddqn)
#   Smoke tests only say whether each trains and roughly where it lands against plain PPO's curve at 120 episodes;
#   the full 3-seed runs are added once these look sane.
SMOKE = "--seeds 1 --train-episodes 120 --val-every 60 --eval-worlds 10"
NEWLEARN = {"attn": "--encoder attn", "ddqn": "--learner ddqn",
            # second DDQN smoke: teacher decisions kept for the whole run (25 % of each minibatch), margin 1.0,
            # 2000 warm-start updates (the first kept them only in the 50k replay, where dense episodes evict them)
            "ddqn2": "--learner ddqn"}
for cell, data, mb, h in (("bal400", R, 256, 1), ("dense", D, 2048, 2)):
    for tag, flags in NEWLEARN.items():
        out = f"{data}/ctrl_smoke_{tag}"
        STEPS += [
            dict(id=f"smoke.{cell}.{tag}.models", after=[f"{cell}.ctrl"], hours=0.0, note="reuse the fitted V and M",
                 cmd=copy_models(out, f"{data}/controller")),
            dict(id=f"smoke.{cell}.{tag}", after=[f"smoke.{cell}.{tag}.models"], hours=h,
                 note=f"smoke test: {tag} ({flags}), 1 seed, 120 episodes",
                 cmd=_split(f"python Ctrl_test.py all --out {data} {{CTRL}} {{FIXD}} --minibatch {mb} "
                            f"--workers {{workers}} --device {{device}} --memories {{LREN}} {flags} {SMOKE} "
                            f"--ctrl-out {out}")),
        ]


# 13. Attention encoder, full test (LREN, 3 seeds, 600 episodes, memories reused)
#   attn          the attention encoder (8 nearest teammates), as plain PPO's arms, on both farms; the dense run
#                 waits for its smoke test to pass
#   Only where it beats plain LREN PPO in that cell (paired runs on the same evaluation worlds; gain at least
#   max(0.002, its own 95 % CI)), two ablations say where the gain comes from:
#   attn_noteam   attention over the chargers only (--attn-peers -1): is it the teammates or the charger attention?
#   attn_p16      16 nearest teammates instead of 8 (dense farm only, 66 teammates there): does it want more?
def attn_gain(cell_dir, cell_name):
    def check(root):
        import os
        import pandas as pd
        a_p = os.path.join(root, cell_dir, "ctrl_attn", "ctrl_summary.csv")
        b_p = os.path.join(root, cell_dir, "controller", "ctrl_summary.csv")
        if not (os.path.exists(a_p) and os.path.exists(b_p)):
            return False, f"{cell_name}.attn not finished"
        arm = "lren@0.97g30"
        a, b = pd.read_csv(a_p), pd.read_csv(b_p)
        a, b = a[a.arm == arm], b[b.arm == arm]
        if a.empty or b.empty:
            return False, "no LREN row to compare"
        gain = float(a.r_tgt.iloc[0] - b.r_tgt.iloc[0])
        need = max(0.002, float(a.r_tgt_ci95.iloc[0]))
        ok = gain >= need
        return ok, (f"attention encoder vs plain PPO r_tgt {gain:+.4f} (needs +{need:.4f}); "
                    + ("ablations run" if ok else "no clear gain, ablations skipped"))
    return check


ATTN = [("bal400", R, "ab_400_bal", 256, 6, "bal400.ctrl"), ("dense", D, "ab_400_dense", 2048, 12, "smoke.dense.attn")]
for cell, data, cdir, mb, h, gate in ATTN:
    runs = [("attn", "--encoder attn", None, "attention encoder (8 nearest teammates)")]
    runs.append(("attn_noteam", "--encoder attn --attn-peers -1", attn_gain(cdir, cell),
                 "ablation: attention over the chargers only, no teammates"))
    if cell == "dense":
        runs.append(("attn_p16", "--encoder attn --attn-peers 16", attn_gain(cdir, cell),
                     "ablation: 16 nearest teammates"))
    for tag, flags, when, note in runs:
        out = f"{data}/ctrl_{tag}"
        after = [gate] if tag == "attn" else [f"{cell}.attn"]
        step = dict(id=f"{cell}.{tag}", after=[f"{cell}.{tag}.models"], hours=h, note=note,
                    cmd=_split(f"python Ctrl_test.py all --out {data} {{CTRL}} {{FIXD}} --minibatch {mb} "
                               f"--workers {{workers}} --device {{device}} --seeds 3 --memories {{LREN}} {flags} "
                               f"--ctrl-out {out}"))
        if when is not None:
            step["when"] = when
        STEPS += [dict(id=f"{cell}.{tag}.models", after=after, hours=0.0, note="reuse the fitted V and M",
                       cmd=copy_models(out, f"{data}/controller")), step]


# ==============================================================================================
# 14. Non-world-model comparisons (state-of-the-art alternatives), 400 km^2 balanced and dense fleets
#   whittle   Whittle-index scheduler (Kadota et al., IEEE/ACM ToN 2018), privileged and on local knowledge:
#             a non-learning AoI scheduler; evaluated only (30 worlds), beside greedy, in its own folder
#   rppo      end-to-end recurrent PPO (Ni et al., ICML 2022; rMAPPO): no world model at all, raw token
#             features + heard claims, a GRU over each UAV's decisions; 3 seeds
#   qmix      QMIX value decomposition (Rashid et al., ICML 2018 / JMLR 2020) on the same world model as the
#             published controller, team routing reward; 3 seeds
#   grutok    diagnostic for the rppo result: the same GRU controller on the 16 B PCA token (no REN memory), so
#             recurrence is tested without the uncompressed raw features; 3 seeds
#   grulren   candidate recipe: the GRU controller on top of the certified REN memory (V + M + recurrent C); the
#             certificates on M are unchanged; 3 seeds
# Each is a single comparison arm, not an ablation family: no follow-up steps depend on them.
# ==============================================================================================
NONWM = [("bal400", R, 256, "bal400.ctrl", (0.3, 6, 7)), ("dense", D, 2048, "dense.ctrl", (1, 12, 14))]
for cell, data, mb, gate, (h_wh, h_rppo, h_qmix) in NONWM:
    base = (f"--out {data} {{CTRL}} {{FIXD}} --minibatch {mb} --workers {{workers}} --device {{device}}")
    wh = f"{data}/ctrl_whittle"
    STEPS += [
        dict(id=f"{cell}.whittle.dir", after=[gate], hours=0.0, note="folder for the scheduler baselines",
             cmd=copy_models(wh, f"{data}/controller")),
        dict(id=f"{cell}.whittle", after=[f"{cell}.whittle.dir"], hours=h_wh,
             note="Whittle-index scheduler (privileged and local) beside greedy, 30 test worlds",
             cmd=_split(f"python Ctrl_test.py eval {base} --seeds 0 --memories none "
                        f"--baselines greedy greedy_heard whittle whittle_heard --ctrl-out {wh}")),
        dict(id=f"{cell}.whittle.report", after=[f"{cell}.whittle"], hours=0.0, note="summary of the scheduler run",
             cmd=_split(f"python Ctrl_test.py report {base} --seeds 0 --memories none --ctrl-out {wh}")),
    ]
    for tag, flags, h, note in (
            ("rppo", "--memories raw --encoder gru", h_rppo,
             "end-to-end recurrent PPO, no world model (raw features + GRU over decisions), 3 seeds"),
            ("qmix", "--memories {LREN} --learner qmix", h_qmix,
             "QMIX value decomposition on the certified world model, 3 seeds"),
            ("grutok", "--memories none --encoder gru", h_rppo,
             "diagnostic: GRU controller on the 16 B token, no REN memory (recurrence without M), 3 seeds"),
            ("grulren", "--memories {LREN} --encoder gru", h_rppo,
             "candidate: GRU controller on top of the certified REN memory (V + M + recurrent C), 3 seeds")):
        out = f"{data}/ctrl_{tag}"
        STEPS += [
            dict(id=f"{cell}.{tag}.models", after=[gate], hours=0.0, note="reuse the fitted V and M",
                 cmd=copy_models(out, f"{data}/controller")),
            dict(id=f"{cell}.{tag}", after=[f"{cell}.{tag}.models"], hours=h, note=note,
                 cmd=_split(f"python Ctrl_test.py all {base} --seeds 3 {flags} --ctrl-out {out}")),
        ]
