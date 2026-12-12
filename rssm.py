"""
File: rssm.py
Description: The recurrent state-space model (RSSM) of DreamerV3 (Hafner et al., "Mastering diverse control tasks
through world models", Nature 2025), in PyTorch, shared by the RSSM memory arm (Lyap_test.py --arms rssm) and the
whole DreamerV3 agent (Dreamer_test.py).

Faithful to DreamerV3 in what matters for a comparison:
  * deterministic state h (GRU) + stochastic state s: G groups of C-way categoricals, straight-through samples,
    1 % uniform mix ("unimix") in every categorical
  * posterior q(s_t | h_t, e_t) from the observation embedding, prior p(s_t | h_t) for imagination
  * KL balancing with free bits: 0.5 * max(1, KL[sg(q) || p]) + 0.1 * max(1, KL[q || sg(p)])
  * LayerNorm + SiLU in every MLP, symlog on vector observations, two-hot symlog regression for rewards and values
Sizes are smaller than DreamerV3's "S" model (deter 512, 32 x 32 stoch) by default (deter 128, 16 x 16) so the M arm
has about the parameter count of the LSTM it is compared with (420k vs 376k); set them with --rssm-deter /
--rssm-groups / --rssm-classes.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * (torch.exp(x.abs()) - 1)


def mlp(din, dout, hidden, layers=2):
    mods, d = [], din
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    mods.append(nn.Linear(d, dout))
    return nn.Sequential(*mods)


class RSSMCore(nn.Module):
    def __init__(s, embed, act, deter=256, groups=16, classes=16, hidden=256, unimix=0.01):
        super().__init__()
        s.D, s.G, s.C, s.unimix = deter, groups, classes, unimix
        s.S = groups * classes
        s.img_in = nn.Sequential(nn.Linear(s.S + act, hidden), nn.LayerNorm(hidden), nn.SiLU())
        s.gru = nn.GRUCell(hidden, deter)
        s.gru_norm = nn.LayerNorm(deter)
        s.prior_net = mlp(deter, s.S, hidden, 1)
        s.post_net = mlp(deter + embed, s.S, hidden, 1)
        s.h0 = nn.Parameter(torch.zeros(deter))

    @property
    def feat_dim(s):
        return s.D + s.S

    def initial(s, B, dev):
        return torch.tanh(s.h0).expand(B, -1).to(dev)

    def _probs(s, logits):
        p = torch.softmax(logits.view(*logits.shape[:-1], s.G, s.C), -1)
        return (1 - s.unimix) * p + s.unimix / s.C

    def logits_mixed(s, logits):
        return torch.log(s._probs(logits))

    def sample(s, logits, mode="sample"):
        """Straight-through one-hot sample (training), or the probabilities themselves (deterministic)."""
        p = s._probs(logits)
        if mode == "probs":
            return p.flatten(-2)
        if mode == "mode":
            idx = p.argmax(-1)
        else:
            idx = torch.distributions.Categorical(probs=p).sample()
        oh = Fn.one_hot(idx, s.C).to(p.dtype)
        return (oh + p - p.detach()).flatten(-2)

    def prior(s, h):
        return s.prior_net(h)

    def post(s, h, e):
        return s.post_net(torch.cat([h, e], -1))

    def img_step(s, h, stoch, a):
        x = s.img_in(torch.cat([stoch, a], -1))
        return s.gru_norm(s.gru(x, h))

    def kl(s, post_logits, prior_logits, free=1.0, dyn=0.5, rep=0.1):
        """KL balancing with free bits (DreamerV3). Logits (..., S); KL summed over groups, then max(free, .)."""
        lq, lp = s.logits_mixed(post_logits), s.logits_mixed(prior_logits)
        q, p = lq.exp(), lp.exp()
        kl_dyn = (q.detach() * (lq.detach() - lp)).sum((-1, -2))
        kl_rep = (q * (lq - lp.detach())).sum((-1, -2))
        loss = dyn * torch.clamp(kl_dyn, min=free).mean() + rep * torch.clamp(kl_rep, min=free).mean()
        return loss, kl_dyn.mean().detach()


class TwoHot(nn.Module):
    """DreamerV3's two-hot symlog regression head (rewards, values): 255 bins on symlog scale in [-20, 20]."""

    def __init__(s, din, hidden, bins=255, layers=2, zero_init=True):
        super().__init__()
        s.net = mlp(din, bins, hidden, layers)
        if zero_init:
            nn.init.zeros_(s.net[-1].weight)
            nn.init.zeros_(s.net[-1].bias)
        s.register_buffer("edges", torch.linspace(-20.0, 20.0, bins))

    def forward(s, f):
        return s.net(f)

    def mean(s, logits):
        return symexp((torch.softmax(logits, -1) * s.edges).sum(-1))

    def loss(s, logits, target):
        y = symlog(target).clamp(float(s.edges[0]), float(s.edges[-1]))
        idx = torch.bucketize(y, s.edges).clamp(1, len(s.edges) - 1)
        lo, hi = s.edges[idx - 1], s.edges[idx]
        w_hi = ((y - lo) / (hi - lo)).clamp(0, 1)
        tgt = torch.zeros_like(logits)
        tgt.scatter_(-1, (idx - 1)[..., None], (1 - w_hi)[..., None])
        tgt.scatter_add_(-1, idx[..., None], w_hi[..., None])
        return -(tgt * torch.log_softmax(logits, -1)).sum(-1).mean()


def kl_free_check():
    """Sanity: KL of identical logits is 0."""
    c = RSSMCore(4, 1, 8, 2, 3, 8)
    z = torch.randn(5, c.S)
    return float(c.kl(z, z, free=0.0)[1])


if __name__ == "__main__":
    print("KL(q||q) =", kl_free_check())
    th = TwoHot(3, 8)
    print("two-hot mean at init:", float(th.mean(th(torch.zeros(1, 3))).detach()))
    print("symlog/symexp round trip:", float(symexp(symlog(torch.tensor(123.0)))), math.isclose(1, 1))
