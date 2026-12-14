"""Offline, frozen-QKV probe. Flatten layer and query head into H.
Shapes: q [N,H,2,D], k/v [N,H,K,D], delta [N,2,K].
K covers history only in the offline cache. Native p,z must use ALL legal keys.
"""
import math
import hashlib
import torch
from torch import nn

REPOOL_STABLE_DENOM = 0.1


def swap_clock(cid, s, a, b, pos, ids, times, seed=17):
    """Single state, unpadded H, response coordinates. No targets used.
    Cyclic random derangement within each eligible group, EOS fixed.
    """
    assert len(pos) == len(times) == len(ids)
    assert len(set(pos)) == len(pos) and len(set(times)) == len(times)
    assert all(1 <= t <= s for t in times)
    groups = {}
    for j, (x, tok) in enumerate(zip(pos, ids)):
        assert tok not in (151669, 151643)
        if tok == 151645:
            continue
        g = (15 <= tok <= 24, abs(x-a) <= 8, abs(x-b) <= 8)
        groups.setdefault(g, []).append(j)
    out = list(times)
    for g, group in groups.items():
        ix = sorted(group, key=lambda j: hashlib.sha256(
            f"{seed}|{cid}|{s}|{g}|{pos[j]}".encode()).digest())
        for j, src in zip(ix, ix[1:]+ix[:1]):
            out[j] = times[src]
    return out


def score_terms(q, k, delta, inv_freq, scale):
    """Split-half rotation, key time minus query time, using native frequencies.
    q,k after QK norm, before spatial RoPE, KV heads expanded to query heads.
    Compute during extraction, not per probe step. Chunk K/H when necessary.
    """
    q, k = q.float(), k.float()
    assert q.size(-1) == k.size(-1) == 2*inv_freq.numel()
    a,b = q.chunk(2, -1)
    c,d = k.chunk(2, -1)
    ang = delta.float()[:,None,:,:,None] * inv_freq.to(q).flatten()
    dot = a.unsqueeze(-2)*c.unsqueeze(-3) + b.unsqueeze(-2)*d.unsqueeze(-3)
    cross = b.unsqueeze(-2)*c.unsqueeze(-3) - a.unsqueeze(-2)*d.unsqueeze(-3)
    r = ((ang.cos()-1)*dot + ang.sin()*cross).sum(-1)*scale
    return dot.sum(-1)*scale, r


def repool(p, z, v, delta, valid, base_scores=None, outside_z=None, outside_mass=None):
    """Exact softmax update for H-only perturbations, including outside-H mass.
    p [N,H,2,K] is native FULL softmax sliced to H. z [N,H,2,D] is native
    full attention output before o_proj. v [N,H,K,D]. valid [N,K].
    Padding must be finite zeros. K padded to at least one.
    """
    ok = valid[:,None,None,:].bool()
    if base_scores is not None:
        base=base_scores.float()
        delta=(base+delta.float())-base
    if outside_z is not None or outside_mass is not None:
        if outside_z is None or outside_mass is None:
            raise ValueError("outside_z and outside_mass must be supplied together")
    dw = p.float().masked_fill(~ok,0) * torch.expm1(delta.float().masked_fill(~ok,0))
    den = 1 + dw.sum(-1,keepdim=True)
    if outside_z is None:
        if (den <= 1e-5).any() or not torch.isfinite(den).all():
            raise FloatingPointError("use direct full softmax, check scale and cache")
        return (z.float() + dw @ v.float()) / den
    use_stable=den.squeeze(-1)<REPOOL_STABLE_DENOM
    regular=(z.float()+dw@v.float())/den.clamp_min(1e-12)
    # Stable complement form avoids subtracting nearly all history mass from z0
    # when a negative update makes the normalization denominator small.
    hweight=p.to(torch.float64).masked_fill(~ok,0)*torch.exp(delta.to(torch.float64).masked_fill(~ok,0))
    stable_den=outside_mass.to(torch.float64)+hweight.sum(-1)
    if (stable_den<=1e-12).any() or not torch.isfinite(stable_den).all():
        raise FloatingPointError("direct full softmax required for an unstable complement denominator")
    stable=(outside_z.to(torch.float64)+hweight@v.to(torch.float64))/stable_den.unsqueeze(-1)
    return torch.where(use_stable.unsqueeze(-1),stable.to(z.dtype),regular.to(z.dtype))


class Probe(nn.Module):
    """One model per label. Hidden and XUH normalizers fitted on TRAIN only.
    x is standardized X,U,H6. Use TRAIN-fitted per-head RMS for zscale.
    """
    def __init__(self, heads, d, mode, xdim=28):
        super().__init__()
        assert mode in ('S','B','G','R','RS')
        self.mode = mode
        self.raw = nn.Parameter(torch.zeros(heads))
        self.read = nn.Sequential(nn.Linear(2*heads*d+xdim,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self, x, z, p, v, valid, dt, content, rope, shuffled, zscale, base_scores=None, outside_z=None, outside_mass=None):
        # dt: actual coordinate gap [N,2,K], non-H padding zero.
        # All arms use identical true aggregate H6 in x.
        age = torch.log1p(dt.float().abs())[:,None] / math.log(257)
        base = {'S':torch.zeros_like(rope), 'B':age, 'G':age*content,
                'R':rope, 'RS':shuffled}[self.mode]
        delta = self.raw.tanh()[None,:,None,None]*base.float()
        new_z = repool(p,z,v,delta,valid,base_scores,outside_z,outside_mass)
        h = (new_z / zscale.reshape(1,-1,1,1).clamp_min(1e-6)).flatten(1)
        return self.read(torch.cat([x.float(),h],1)).squeeze(-1)


def paired_bce(q, y, ref, candidate, seed=20261213, reps=5000):
    """Aligned rows. Input probabilities. Positive means candidate wins.
    Resample questions, keeping all states. Point estimate is state-weighted.
    """
    import numpy as np
    q,y,ref,candidate = [np.asarray(a) for a in (q,y,ref,candidate)]
    assert q.ndim==1 and q.shape==y.shape==ref.shape==candidate.shape and len(y)
    assert np.isin(y,[0,1]).all()
    def loss(p):
        assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
        u = np.clip(p,1e-7,1-1e-7)
        return -y*np.log(u)-(1-y)*np.log1p(-u)
    diff = loss(ref)-loss(candidate)
    _,idx = np.unique(q,return_inverse=True)
    n = np.bincount(idx)
    sums = np.bincount(idx,weights=diff)
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(n),size=(reps,len(n)))
    vals = sums[sample].sum(1) / n[sample].sum(1)
    return float(diff.mean()), np.quantile(vals,[.025,.975]).tolist()
