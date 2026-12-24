"""
File: Dreamer_test.py
Description: The whole DreamerV3 agent (Hafner et al., Nature 2025) on the controller's task, as the second SoTA
comparison: its own world model (RSSM, rssm.py) learned from the agent's experience, and an actor-critic trained
only in imagination. Same farms, same UAV-local information, same training/validation/test worlds and metrics as
Ctrl_test.py; results go to the same ctrl_eval.csv (arm "dreamerv3", charging "binary") so Ctrl_test.py report
lists them next to PPO + {none, LSTM, LREN}.

What the agent sees and does (the controller's decision, nothing more)
  observation  at each decision of a UAV (docked, nothing to sweep): for its N nearest allowed destinations
               (--cands, by distance from where it is), the frozen V token and map latent the controller uses
               ([z, z_map], from Ctrl_test.py's vision.pkl; no M: the RSSM is DreamerV3's memory), the forecast
               share of other UAVs heading there, and the distance; plus its battery and the time of day. Padded
               rows are masked.
  action       one of N x 2: destination candidate and charge-or-leave (binary charging, as the controllers)
  reward       between consecutive decisions of that UAV, the controller's difference credit (d_tgt + d_chg,
               minus --ugv-penalty x minutes on a drained UGV), discounted per minute, (1 - gamma) scaled, as PPO's
               returns in Ctrl_test.advantages; the per-decision discount gamma^minutes is DreamerV3's continue target
               (0 at the end of the day or when the UAV dies)
  sharing      all UAVs act with one agent (as the PPO controller); each UAV keeps its own RSSM state

DreamerV3 parts kept: RSSM with categorical latents and unimix, KL balancing and free bits, symlog observations,
two-hot symlog reward and critic heads, continue head, imagination horizon 15, lambda-returns (0.95), percentile
return normalisation (5-95 %, EMA 0.99, floor 1), REINFORCE actor with entropy 3e-4, slow critic (EMA 0.02) with
regulariser, replay ratio. Added for a fair comparison (both flags): the PPO controllers' greedy warm start
(--dreamer-warm-start greedy, the same teacher and worlds; none = from scratch) and a reward scale (--reward-scale)
so returns reach the size DreamerV3's return normalisation assumes. Not kept: the official JAX code base (not installable on the machine's CUDA stack as is),
the CNN encoder (the observation is a vector), multi-GPU. Sizes are flags.

Run
  python Dreamer_test.py all --out vae_400_bal --seeds 3 --workers 16      # needs Ctrl_test.py's fit (vision.pkl, dest.pt)
  python Dreamer_test.py eval --out vae_400_bal --seeds 3
"""
import argparse
import contextlib
import io
import math
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import Ctrl_test as C
import rssm as RS

ARM, CHARGING = "dreamerv3", "binary"
TRAIN_OFFSET = 60_000


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("train", "eval", "all", "purge"),
                    help="purge: delete every saved agent and result row of the arm --arm-name (e.g. an old run)")
    ap.add_argument("--arm-name", default="dreamerv3", help="arm label in ctrl_eval.csv and the agent files")
    ap.add_argument("--episodes", type=int, default=600, help="training episodes (the PPO controllers' budget)")
    ap.add_argument("--episodes-per-iter", type=int, default=12)
    ap.add_argument("--cands", type=int, default=12, help="destination candidates in the observation (nearest allowed)")
    ap.add_argument("--units", type=int, default=256, help="MLP width")
    ap.add_argument("--deter", type=int, default=256)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--classes", type=int, default=16)
    ap.add_argument("--wm-lr", type=float, default=1e-4)
    ap.add_argument("--ac-lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--entropy", type=float, default=3e-4)
    ap.add_argument("--train-ratio", type=float, default=32.0,
                    help="replayed decisions per new decision (DreamerV3's replay ratio)")
    ap.add_argument("--max-updates-per-iter", type=int, default=400)
    ap.add_argument("--replay-size", type=int, default=200_000, help="decisions kept in replay (oldest dropped)")
    ap.add_argument("--reward-scale", type=float, default=100.0,
                    help="multiplies the per-decision reward. DreamerV3 normalises returns by max(1, P95 - P5): with "
                         "this task's small rewards (difference credit, about 0.01 per decision at 20 UAVs) the floor of "
                         "1 shrank every advantage 20-100x and the actor barely learned. 100 = 1 / (1 - gamma): the "
                         "discounted sum of the per-minute reward over the interval, as PPO's returns before scaling")
    ap.add_argument("--dreamer-warm-start", choices=("greedy", "none"), default="greedy",
                    help="greedy = the PPO controllers' warm start: --bc-episodes episodes acted by the same greedy "
                         "teacher fill the replay, then --bc-updates updates train the world model and clone the "
                         "teacher into the actor before imagination training. none = from scratch (as published)")
    ap.add_argument("--bc-updates", type=int, default=2000)
    ap.add_argument("--bc-lr", type=float, default=3e-4, help="actor learning rate while cloning the teacher")
    ap.add_argument("--eval-policy", choices=("sample", "mode"), default="sample",
                    help="evaluation and validation actions: sample the policy (seeded per world, as DreamerV3 "
                         "evaluates) or take its most likely action")
    a, rest = ap.parse_known_args(argv)
    ca, b = C.parse(["eval"] + rest)
    for k, v in vars(ca).items():
        if not hasattr(a, k):
            setattr(a, k, v)
    if a.quick:
        a.episodes, a.episodes_per_iter, a.batch, a.seq_len, a.max_updates_per_iter, a.bc_updates = 4, 2, 4, 8, 5, 5
    a.charges = C.CHARGE_SETS[CHARGING]
    return a, b


# ==============================================================================================
# Networks
# ==============================================================================================
class Dreamer(nn.Module):
    def __init__(s, obs_dim, N, nC, units, deter, groups, classes):
        super().__init__()
        s.N, s.nC, s.nA = N, nC, N * nC
        s.enc = RS.mlp(obs_dim, units, units, 2)
        s.rssm = RS.RSSMCore(units, s.nA, deter, groups, classes, units)
        F = s.rssm.feat_dim
        s.dec = RS.mlp(F, obs_dim, units, 2)
        s.rew = RS.TwoHot(F, units)
        s.cont = RS.mlp(F, 1, units, 2)
        s.maskh = RS.mlp(F, N, units, 2)
        s.actor = RS.mlp(F, s.nA, units, 2)
        s.critic = RS.TwoHot(F, units)
        s.slow = RS.TwoHot(F, units)
        s.slow.load_state_dict(s.critic.state_dict())

    def wm_params(s):
        return [p for m in (s.enc, s.rssm, s.dec, s.rew, s.cont, s.maskh) for p in m.parameters()]

    def feat(s, h, st):
        return torch.cat([h, st], -1)

    def policy(s, f, mask):
        """mask (B, N) destinations -> (B, N * nC) action mask (charge choices share the destination's mask)."""
        lg = s.actor(f)
        m = mask.repeat_interleave(s.nC, -1) if mask.shape[-1] == s.N else mask
        return torch.distributions.Categorical(logits=lg.masked_fill(~m, -1e9))


def make_obs(F, mask_k, here, xy, dim, soc, t, T, N):
    """(K, dc) controller features -> fixed obs over the N nearest allowed destinations. Returns obs, valid (N,),
    and the charger index of each candidate (-1 = padding)."""
    idx = np.where(mask_k)[0]
    d = np.hypot(xy[idx, 0] - xy[here, 0], xy[idx, 1] - xy[here, 1])
    idx = idx[np.argsort(d)][:N]
    dc = F.shape[1]
    rows = np.zeros((N, dc + 1), np.float32)
    rows[:len(idx), :dc] = F[idx]
    rows[:len(idx), dc] = np.sort(d)[:len(idx)] / dim
    valid = np.zeros(N, bool)
    valid[:len(idx)] = True
    cand = np.full(N, -1)
    cand[:len(idx)] = idx
    obs = np.concatenate([rows.ravel(), [soc / 100.0, t / T]]).astype(np.float32)
    return obs, valid, cand


class DreamerAgent(C.TeacherAgent):
    """Acts through the controller's interface (same commitment and announcement), with DreamerV3's policy on the
    posterior of its RSSM. Each UAV keeps its own RSSM state between its decisions."""

    def __init__(s, net, wm, charges, sample, dest, near, N, teach=False, teacher_soc=40.0):
        super().__init__(wm, charges, teacher_soc, dest, near)
        s.sample, s.dnet, s.N, s.teach = sample, net, N, teach

    def start(s, chs, uavs, is_base, t_ref, know):
        super().start(chs, uavs, is_base, t_ref, know)
        dev = torch.device("cpu")
        s.h = {i: s.dnet.rssm.initial(1, dev) for i in range(len(uavs))}
        s.prev = {i: torch.zeros(1, s.dnet.nA) for i in range(len(uavs))}
        s.st = {}                                          # each UAV's last stochastic state (after its first decision)
        s.drecs = []

    def act(s, state):
        u = s.uav
        here = u.target.cluster_num
        com = s.commit.get(id(u))
        if com is not None and com["here"] is u.target:
            return com["dest"]
        t0 = time.perf_counter()
        i = s.uavs.index(u)
        F, mask = s.features(i, here)
        if not mask.any():
            return here
        T = s.wm.T if hasattr(s.wm, "T") else 720
        obs, valid, cand = make_obs(F, mask, here, s.xy, s.wm.dim, u.state[0][2], s.t_ref[0], T, s.N)
        with torch.no_grad():
            h = s.dnet.rssm.img_step(s.h[i], s.st[i], s.prev[i]) if i in s.st else s.h[i]
            e = s.dnet.enc(RS.symlog(torch.from_numpy(obs)[None]))
            st = s.dnet.rssm.sample(s.dnet.rssm.post(h, e), "mode" if s.sample == "mode" else "sample")
            pd_ = s.dnet.policy(s.dnet.feat(h, st), torch.from_numpy(valid)[None])
            act = int(pd_.probs.argmax()) if s.sample == "mode" else int(pd_.sample())
        if s.teach:                                        # warm start: the greedy teacher acts, its choice is recorded
            d = C.TeacherAgent.act(s, state)
            c = s.records[-1]["c"]
            k = np.where(cand == d)[0]
            k = int(k[0]) if len(k) else int(np.argmin(np.where(cand >= 0, np.hypot(*(s.xy[np.maximum(cand, 0)] - s.xy[d]).T), np.inf)))
            act = k * s.dnet.nC + c
        s.h[i], s.st[i] = h, st
        s.prev[i] = Fn.one_hot(torch.tensor([act]), s.dnet.nA).float()
        s.drecs.append(dict(uav=i, t=s.t_ref[0], obs=obs, valid=valid, a=act))
        if s.teach:
            s.dec_time += time.perf_counter() - t0
            return d
        k, c = divmod(act, s.dnet.nC)
        d = int(cand[k]) if cand[k] >= 0 else int(cand[0])
        s.dec_time += time.perf_counter() - t0
        return s.commit_to(u, i, here, F, mask, d, c, 0.0, 0.0, np.zeros(2))


def sequences(ep, recs, a):
    """Per UAV: obs_k, valid_k, previous action, reward and discount of the interval that ended at k (DreamerV3's
    layout: reward and continue belong to the step they lead into), plus a terminal entry after the last decision."""
    g = a.gamma
    T = len(ep["r_tgt"])
    out = []
    for u in sorted({r["uav"] for r in recs}):
        rs = sorted([r for r in recs if r["uav"] == u], key=lambda r: r["t"])
        end_u = min(int(ep["died_at"][u]) + 1, T)
        n = len(rs)
        obs = np.stack([r["obs"] for r in rs] + [rs[-1]["obs"]])
        valid = np.stack([r["valid"] for r in rs] + [rs[-1]["valid"]])
        act = np.array([r["a"] for r in rs])
        prev = np.concatenate([[-1], act])
        rew, cont = np.zeros(n + 1, np.float32), np.ones(n + 1, np.float32)
        for k, r in enumerate(rs):
            t0 = r["t"]
            t1 = rs[k + 1]["t"] if k + 1 < n else end_u
            w = g ** np.arange(max(t1 - t0, 0))
            rr = ep["d_tgt"][u, t0:t1] + ep["d_chg"][u, t0:t1] - a.ugv_penalty * ep["drain"][u, t0:t1]
            rew[k + 1] = a.reward_scale * (1 - g) * float((w * rr).sum())
            cont[k + 1] = g ** (t1 - t0) if k + 1 < n else 0.0
        out.append(dict(obs=obs, valid=valid, prev=prev, rew=rew, cont=cont))
    return out


# ==============================================================================================
# Workers
# ==============================================================================================
_W = {}


def _init(ctrl_out, b, a_small, obs_dim):
    torch.set_num_threads(1)
    vis = pickle.load(open(os.path.join(ctrl_out, "models", "vision.pkl"), "rb"))
    wm = C.OnlineWM(vis, None, None, 0)
    dd = torch.load(os.path.join(ctrl_out, "models", "dest.pt"), weights_only=False)
    dest = C.DestNet(dd["f"])
    dest.load_state_dict(dd["state"])
    dest.eval()
    net = Dreamer(obs_dim, a_small.cands, 2, a_small.units, a_small.deter, a_small.groups, a_small.classes)
    _W.update(b=b, a=a_small, wm=wm, dest=dest, net=net)


def _episode(job):
    world, w, mode = job                       # mode: "train" (sampled), "teach" (greedy teacher acts), "sample"/"mode"
    a = _W["a"]
    _W["net"].load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    _W["net"].eval()
    agent = DreamerAgent(_W["net"], _W["wm"], C.CHARGE_SETS[CHARGING], "mode" if mode == "mode" else "sample",
                         _W["dest"], a.near_ch, a.cands, teach=(mode == "teach"), teacher_soc=a.teacher_soc)
    torch.manual_seed(world)
    with contextlib.redirect_stdout(io.StringIO()):
        out = C.run_world(world, _W["b"], agent, _W["wm"])
    out["world"] = world
    out["seqs"] = sequences(out, agent.drecs, a) if agent.drecs else []
    for k in ("records", "r_chg_tr", "r_chg"):
        out.pop(k, None)
    return out


def obs_dim(a):
    vis = pickle.load(open(os.path.join(a.ctrl_out, "models", "vision.pkl"), "rb"))
    dc = vis["k_token"] + vis["k_map"] + 1
    return a.cands * (dc + 1) + 2


def pool(a, b):
    import multiprocessing as mp
    small = argparse.Namespace(cands=a.cands, units=a.units, deter=a.deter, groups=a.groups, classes=a.classes,
                               near_ch=a.near_ch, gamma=a.gamma, ugv_penalty=a.ugv_penalty,
                               reward_scale=a.reward_scale, teacher_soc=a.teacher_soc)
    return ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                               initargs=(a.ctrl_out, b, small, obs_dim(a)))


def weights(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


# ==============================================================================================
# Learning
# ==============================================================================================
class Learner:
    def __init__(s, a, od, dev):
        s.a, s.dev = a, dev
        s.net = Dreamer(od, a.cands, 2, a.units, a.deter, a.groups, a.classes).to(dev)
        s.owm = torch.optim.Adam(s.net.wm_params(), lr=a.wm_lr, eps=1e-8)
        s.oa = torch.optim.Adam(s.net.actor.parameters(), lr=a.ac_lr, eps=1e-5)
        s.oc = torch.optim.Adam(s.net.critic.parameters(), lr=a.ac_lr, eps=1e-5)
        s.obc = torch.optim.Adam(s.net.actor.parameters(), lr=a.bc_lr, eps=1e-5)
        s.replay, s.scale, s.updates = [], 1.0, 0

    def batch(s):
        a, B, L = s.a, s.a.batch, s.a.seq_len
        od = s.replay[0]["obs"].shape[1]
        O = np.zeros((B, L, od), np.float32)
        Vd = np.zeros((B, L, a.cands), bool)
        P = np.zeros((B, L), np.int64)
        R, Cn, M = np.zeros((B, L), np.float32), np.zeros((B, L), np.float32), np.zeros((B, L), np.float32)
        for j in range(B):
            sq = s.replay[random.randrange(len(s.replay))]
            n = len(sq["obs"])
            st = random.randrange(max(n - L, 0) + 1)
            sl = slice(st, min(st + L, n))
            m = sl.stop - sl.start
            O[j, :m], Vd[j, :m], P[j, :m] = sq["obs"][sl], sq["valid"][sl], sq["prev"][sl]
            R[j, :m], Cn[j, :m], M[j, :m] = sq["rew"][sl], sq["cont"][sl], 1.0
            if st > 0:
                P[j, 0] = -1                                   # a chunk starts from the initial state
        t = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=s.dev)
        return t(O), t(Vd, torch.bool), t(P, torch.int64), t(R), t(Cn), t(M)

    def update(s, bc=False):
        """One DreamerV3 update. bc=True (warm start): world model as usual, the actor cloned from the recorded
        (teacher) actions on the posterior states instead of the imagination loss; the critic learns as usual."""
        a, net = s.a, s.net
        O, Vd, P, R, Cn, M = s.batch()
        B, L, _ = O.shape
        # ---- world model ----
        e = net.enc(RS.symlog(O))
        h = net.rssm.initial(B, s.dev)
        st = torch.zeros(B, net.rssm.S, device=s.dev)
        hs, ss, posts, priors = [], [], [], []
        for t in range(L):
            if t > 0:
                pa = Fn.one_hot(P[:, t].clamp(min=0), net.nA).float() * (P[:, t] >= 0).float()[:, None]
                h = net.rssm.img_step(h, st, pa)
            pr = net.rssm.prior(h)
            po = net.rssm.post(h, e[:, t])
            st = net.rssm.sample(po)
            hs.append(h), ss.append(st), posts.append(po), priors.append(pr)
        Hh, Ss = torch.stack(hs, 1), torch.stack(ss, 1)
        f = net.feat(Hh, Ss)
        w = M
        kl, kl_v = net.rssm.kl(torch.stack(posts, 1)[w > 0], torch.stack(priors, 1)[w > 0])
        rec = (((net.dec(f) - RS.symlog(O)) ** 2).mean(-1) * w).sum() / w.sum()
        rl = net.rew.loss(net.rew(f)[w > 0], R[w > 0])
        cl = Fn.binary_cross_entropy_with_logits(net.cont(f).squeeze(-1)[w > 0], Cn[w > 0])
        ml = Fn.binary_cross_entropy_with_logits(net.maskh(f)[w > 0], Vd[w > 0].float())
        wl = rec + rl + cl + ml + kl
        s.owm.zero_grad()
        wl.backward()
        nn.utils.clip_grad_norm_(net.wm_params(), 1000.0)
        s.owm.step()
        # ---- imagination from every posterior state ----
        sel = w.flatten() > 0
        h = Hh.detach().flatten(0, 1)[sel]
        st = Ss.detach().flatten(0, 1)[sel]
        mask0 = Vd.flatten(0, 1)[sel]
        feats, logps, ents, rews, conts = [net.feat(h, st)], [], [], [], []
        for k in range(a.horizon):
            fcur = feats[-1]
            if k == 0:
                mk = mask0
            else:
                with torch.no_grad():
                    mk = net.maskh(fcur) > 0
                mk[~mk.any(1), 0] = True
            pd_ = net.policy(fcur.detach(), mk)
            act = pd_.sample()
            logps.append(pd_.log_prob(act))
            ents.append(pd_.entropy())
            with torch.no_grad():
                h = net.rssm.img_step(h, st, Fn.one_hot(act, net.nA).float())
                st = net.rssm.sample(net.rssm.prior(h))
                fn = net.feat(h, st)
                rews.append(net.rew.mean(net.rew(fn)))
                conts.append(torch.sigmoid(net.cont(fn)).squeeze(-1))
            feats.append(fn)
        Fs = torch.stack(feats, 0).detach()                       # (H + 1, n, F)
        with torch.no_grad():
            v = net.slow.mean(net.slow(Fs))
            Rw, Cw = torch.stack(rews), torch.stack(conts)
            ret = [v[-1]]
            for k in reversed(range(a.horizon)):
                ret.append(Rw[k] + Cw[k] * ((1 - a.lam) * v[k + 1] + a.lam * ret[-1]))
            ret = torch.stack(ret[::-1][:-1], 0)                   # (H, n)
            weight = torch.cumprod(torch.cat([torch.ones_like(Cw[:1]), Cw[:-1]], 0), 0)
            lo, hi = torch.quantile(ret.flatten(), 0.05), torch.quantile(ret.flatten(), 0.95)
            s.scale = 0.99 * s.scale + 0.01 * float(hi - lo)
            adv = (ret - v[:-1]) / max(1.0, s.scale)
        if bc:
            act_t = torch.cat([P[:, 1:], torch.full_like(P[:, :1], -1)], 1).flatten()[sel]   # action taken at step t
            ok = act_t >= 0
            pd0 = net.policy(net.feat(Hh.detach().flatten(0, 1)[sel], Ss.detach().flatten(0, 1)[sel]), mask0)
            al = -pd0.log_prob(act_t.clamp(min=0))[ok].mean() if ok.any() else torch.zeros((), device=s.dev)
        else:
            al = -(weight * (torch.stack(logps) * adv + a.entropy * torch.stack(ents))).mean()
        opt = s.obc if bc else s.oa
        opt.zero_grad()
        al.backward()
        nn.utils.clip_grad_norm_(net.actor.parameters(), 100.0)
        opt.step()
        cl_ = net.critic(Fs[:-1])
        vl = net.critic.loss(cl_, ret) + net.critic.loss(cl_, net.slow.mean(net.slow(Fs[:-1])).detach())
        s.oc.zero_grad()
        vl.backward()
        nn.utils.clip_grad_norm_(net.critic.parameters(), 100.0)
        s.oc.step()
        with torch.no_grad():
            for p, q in zip(net.slow.parameters(), net.critic.parameters()):
                p.mul_(0.98).add_(0.02 * q)
        s.updates += 1
        return float(wl.detach()), float(kl_v), float(al.detach()), float(vl.detach())

    def state(s):
        # the replay is not checkpointed (it can reach GBs); a resumed run refills it from new episodes
        return dict(net=s.net.state_dict(), owm=s.owm.state_dict(), oa=s.oa.state_dict(), oc=s.oc.state_dict(),
                    scale=s.scale, updates=s.updates)

    def load(s, d):
        s.net.load_state_dict(d["net"])
        s.owm.load_state_dict(d["owm"]), s.oa.load_state_dict(d["oa"]), s.oc.load_state_dict(d["oc"])
        s.scale, s.updates = d["scale"], d["updates"]


def train_one(a, b, seed):
    cdir = os.path.join(a.ctrl_out, "ctrl")
    os.makedirs(cdir, exist_ok=True)
    tag = C.arm_tag(a.arm_name, CHARGING, seed)
    final, ckpt = os.path.join(cdir, tag + ".pt"), os.path.join(cdir, "ckpt_" + tag + ".pt")
    if os.path.exists(final):
        return
    C.V.resolve_device(b)
    dev = torch.device(b.device)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    Lr = Learner(a, obs_dim(a), dev)
    done, best = 0, dict(score=-1.0, net=None, episodes=0)
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        Lr.load(c["learner"])
        done, best = c["episodes"], c["best"]
        print(f"dreamerv3 seed {seed}: resuming after {done} episodes", flush=True)
    log = os.path.join(a.ctrl_out, "ctrl_train.csv")
    vworlds = [C.VAL_WORLD_BASE + i for i in range(a.val_worlds)]
    print(f"dreamerv3 seed {seed}: {sum(p.numel() for p in Lr.net.parameters()):,} weights "
          f"(actor {sum(p.numel() for p in Lr.net.actor.parameters()):,}), obs {obs_dim(a)}, "
          f"{a.cands} x 2 actions", flush=True)
    with pool(a, b) as ex:
        def validate():
            outs = list(ex.map(_episode, [(w, weights(Lr.net), a.eval_policy) for w in vworlds]))
            return float(np.mean([o["metrics"]["r_tgt"] for o in outs]))
        if a.dreamer_warm_start == "greedy" and done == 0 and not Lr.replay:
            t0 = time.time()
            worlds = [C.train_base(seed) + 90_000 + i for i in range(a.bc_episodes)]   # PPO's warm-start worlds
            outs = list(ex.map(_episode, [(w, weights(Lr.net), "teach") for w in worlds]))
            for o in outs:
                Lr.replay += o["seqs"]
            Lr.net.train()
            st = [Lr.update(bc=True) for _ in range(a.bc_updates)]
            Lr.net.eval()
            score = validate()
            wl, klv, al, vl = np.nanmean(np.array(st[-max(1, len(st) // 10):], float), 0)     # last tenth
            print(f"dreamerv3 seed {seed}: warm start on {len(outs)} teacher episodes (teacher r_tgt "
                  f"{np.mean([o['metrics']['r_tgt'] for o in outs]):.3f}), {a.bc_updates} updates, clone loss {al:.3f}, "
                  f"validation {score:.3f} ({time.time() - t0:.0f}s)", flush=True)
            best = dict(score=score, net=weights(Lr.net), episodes=0)
        while done < a.episodes:
            t0 = time.time()
            n = min(a.episodes_per_iter, a.episodes - done)
            worlds = [C.train_base(seed) + TRAIN_OFFSET + done + i for i in range(n)]
            outs = list(ex.map(_episode, [(w, weights(Lr.net), "train") for w in worlds]))
            new = 0
            for o in outs:
                Lr.replay += o["seqs"]
                new += sum(len(q["obs"]) for q in o["seqs"])
            held = sum(len(q["obs"]) for q in Lr.replay)
            while held > a.replay_size and len(Lr.replay) > 1:
                held -= len(Lr.replay.pop(0)["obs"])
            Lr.net.train()
            nup = int(min(a.max_updates_per_iter, max(1, round(new * a.train_ratio / (a.batch * a.seq_len)))))
            st = [Lr.update() for _ in range(nup)] if Lr.replay else [(np.nan,) * 4]
            Lr.net.eval()
            wl, klv, al, vl = np.nanmean(np.array(st, float), 0)
            prev, done = done, done + n
            m = pd.DataFrame([o["metrics"] for o in outs]).mean(numeric_only=True)
            row = dict(arm=a.arm_name, charging=CHARGING, seed=seed, episodes=done, decisions=new, wm_loss=wl, kl=klv,
                       actor_loss=al, value_loss=vl, updates=nup, seconds=time.time() - t0,
                       **{k: m[k] for k in ("r_tgt", "r_chg", "peak_aoi", "deaths", "charge_min")})
            note = ""
            if done // a.val_every > prev // a.val_every or done >= a.episodes:
                score = validate()
                row.update(val_r_tgt=score, best=score > best["score"])
                if score > best["score"]:
                    best = dict(score=score, net=weights(Lr.net), episodes=done)
                note = f"  validation {score:.3f} (best {best['score']:.3f} at {best['episodes']})"
            C.L.append(log, row)
            print(f"dreamerv3 seed {seed}: {done}/{a.episodes} episodes  r_tgt {m['r_tgt']:.3f}  peak AoI "
                  f"{m['peak_aoi']:.0f}  charge {m['charge_min']:.1f} min  wm {wl:.3f} (KL {klv:.2f})  {nup} updates  "
                  f"({time.time() - t0:.0f}s){note}", flush=True)
            torch.save(dict(learner=Lr.state(), episodes=done, best=best), ckpt)
    keep = best["net"] if best["net"] is not None else weights(Lr.net)
    torch.save(dict(net=keep, seed=seed, best_episodes=best["episodes"], val_r_tgt=best["score"]), final)
    os.remove(ckpt)
    print(f"dreamerv3 seed {seed}: kept the agent from episode {best['episodes']} (validation r_tgt "
          f"{best['score']:.3f})", flush=True)


def cmd_eval(a, b):
    path = os.path.join(a.ctrl_out, "ctrl_eval.csv")
    have = set()
    if os.path.exists(path):
        d = pd.read_csv(path)
        have = set(zip(d.arm, d.charging, d.seed, d.world))
    worlds = [C.EVAL_WORLD_BASE + i for i in range(a.eval_worlds)]
    for seed in range(a.seeds):
        missing = [w for w in worlds if (a.arm_name, CHARGING, seed, w) not in have]
        f = os.path.join(a.ctrl_out, "ctrl", C.arm_tag(a.arm_name, CHARGING, seed) + ".pt")
        if not missing:
            continue
        if not os.path.exists(f):
            print(f"eval: no trained DreamerV3 for seed {seed}; skipped", flush=True)
            continue
        w = torch.load(f, weights_only=False)["net"]
        with pool(a, b) as ex:
            outs = list(ex.map(_episode, [(wd, w, a.eval_policy) for wd in missing]))
        for o in outs:
            C.L.append(path, dict(arm=a.arm_name, charging=CHARGING, seed=seed, world=o["world"], **o["metrics"]))
        m = pd.DataFrame([o["metrics"] for o in outs]).mean(numeric_only=True)
        print(f"eval dreamerv3 seed {seed}: r_tgt {m['r_tgt']:.3f}  peak AoI {m['peak_aoi']:.0f}  deaths "
              f"{m['deaths']:.2f}  UGV-out {m['ugv_out_min']:.0f} min  {m['ms_decision']:.2f} ms/decision", flush=True)


def purge(a):
    """Remove one arm's agents and rows (ctrl_eval.csv, ctrl_train.csv); safe to repeat."""
    import glob
    n = 0
    for f in glob.glob(os.path.join(a.ctrl_out, "ctrl", f"*{a.arm_name}__{CHARGING}__s*.pt")):
        os.remove(f)
        n += 1
    for name in ("ctrl_eval.csv", "ctrl_train.csv"):
        p = os.path.join(a.ctrl_out, name)
        if os.path.exists(p):
            d = pd.read_csv(p)
            keep = d[d.arm != a.arm_name]
            if len(keep) != len(d):
                keep.to_csv(p, index=False)
                n += len(d) - len(keep)
    print(f"purge {a.arm_name}: removed {n} file(s) and row(s) from {a.ctrl_out}", flush=True)


def main(argv=None):
    a, b = parse(argv)
    if a.command == "purge":
        purge(a)
        return
    if not os.path.exists(os.path.join(a.ctrl_out, "models", "vision.pkl")):
        raise SystemExit(f"{a.ctrl_out}/models: run Ctrl_test.py fit (or all) first; DreamerV3 uses its frozen V "
                         "and destination forecast")
    if a.command in ("train", "all"):
        for seed in range(a.seeds):
            train_one(a, b, seed)
    if a.command in ("eval", "all"):
        cmd_eval(a, b)
        C.cmd_report(a, b)


if __name__ == "__main__":
    main()
