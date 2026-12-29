"""Read-only CER-P1 training observations. No evaluator or data provider is used."""
import numpy as np
import torch

from models.cer_joint_train import L1, L2
from utils.cer_proxy_device import host
from utils.cer_proxy_torch_candidates import _response_std, rank_audit


def _quantiles(values):
    if not values.numel():
        return None
    p = values.new_tensor([.1, .5, .9, .95, .99, 1.])
    return dict(zip(("p10", "p50", "p90", "p95", "p99", "max"), host(torch.quantile(values, p)).tolist()))


@torch.no_grad()
def rank_report(U):
    """Use the same FP64 rank thresholds and CUDA SVD driver as Stage I."""
    info = rank_audit(U)
    lo, hi = info["singular"][0], info["singular"][-1]
    info["condition"] = hi / lo if info["rank"] == min(U.shape) else None
    return info


def _ce_gradients(U, W, x, y, means):
    """Exact class-balanced full CE derivatives at a fixed state, excluding penalties."""
    h, k = len(means), len(W)
    labels = torch.arange(k, device=x.device)
    target = (y[:, None] == labels).double()
    count = target.sum(0)
    z = x @ U.T
    # A complete class has mass 1/k, even with unequal populations.
    err = ((z @ W.T).softmax(1) - target) / (k * count.index_select(0, y)[:, None])
    gn, un = err.T @ z, (err @ W).T @ x
    if not h:
        return torch.zeros_like(gn), gn, torch.zeros_like(un), un
    z = means @ U.T
    err = ((z @ W.T).softmax(1) - torch.eye(k, device=x.device, dtype=x.dtype)[:h]) / k
    return err.T @ z, gn, (err @ W).T @ means, un


def _sources(go, gn):
    a, b, c, dot = host(torch.stack((go.norm(), gn.norm(), (go+gn).norm(), (go*gn).sum()))).tolist()
    return dict(history_fro=a, current_fro=b, ce_fro=c,
                cosine=dot/(a*b) if a and b else None,
                cancellation=1-c/(a+b) if a+b else None)


def _head_signal(g, zero):
    """Contrast is an L1 descent certificate only on columns zero in this row block."""
    common = g.mean(0)
    centered = g - common
    total, shared, different, above = host(torch.stack((
        g.norm(), common.norm() * len(g)**.5, centered.norm(), (g.abs() > L1).double().sum()
    ))).tolist()
    result = dict(fro=total, common_fro=shared, centered_fro=different, above_l1=int(above),
                  centered_energy=(different/total)**2 if total else None,
                  abs_over_l1=_quantiles(g.abs()/L1))
    if len(g) > 1:
        rho = (g.amax(0) - g.amin(0))/(2*L1)
        valid, improving = host(torch.stack((zero.sum(), (zero & (rho > 1)).sum()))).tolist()
        result.update(contrast_over_2l1=_quantiles(rho), zero_columns=valid,
                      zero_contrast_above=improving)
    return result


@torch.no_grad()
def gradient_report(U, W, x, y, means):
    """Separate supervision sources from target row groups on the newly added columns."""
    h = len(means)
    start = 10*h
    go, gn, uo, un = _ce_gradients(U, W, x, y, means)
    report = dict(head=_sources(go, gn), cbl=_sources(uo, un),
                  w_grad=float(host((go + gn + L2*W).norm())),
                  added_cbl=_sources(uo[start:], un[start:]))
    for name, rows in (("old", slice(0, h)), ("new", slice(h, None))):
        w = W[rows, start:]
        if not len(w):
            continue
        a, b = go[rows, start:], gn[rows, start:]
        zero = (w == 0).all(0)
        report[name] = dict(_sources(a, b), history=_head_signal(a, zero),
                            current=_head_signal(b, zero), smooth=_head_signal(a+b+L2*w, zero))
    return report


def _angle(a, b):
    # Unit vectors. The half-angle identity stays accurate for small rotations.
    return torch.rad2deg(2 * torch.atan2((a-b).norm(dim=1), (a+b).norm(dim=1)))


def _boundaries(previous, now, h):
    """Normals of all unordered decision planes in the same frozen visual space."""
    i, j = torch.triu_indices(len(now), len(now), 1, device=now.device)
    a = previous.index_select(0, i) - previous.index_select(0, j)
    b = now.index_select(0, i) - now.index_select(0, j)
    n0, n1 = a.norm(dim=1), b.norm(dim=1)
    valid = (n0 > 1e-12) & (n1 > 1e-12)
    angle = _angle(a/n0.clamp_min(1e-12)[:, None], b/n1.clamp_min(1e-12)[:, None])
    delta = (a-b).norm(dim=1)
    groups = dict(all=i >= 0, oo=j < h, no=(i < h) & (j >= h), nn=i >= h)
    rows = []
    for mask in groups.values():
        keep = mask & valid
        rows.append(torch.stack((mask.sum().double(), keep.sum().double(), (keep*angle).sum(),
                                 (keep*angle).amax(), (mask*delta).sum())))
    result = {}
    for name, (total, live, deg, peak, shift) in zip(groups, host(torch.stack(rows)).tolist()):
        result[name] = dict(pairs=int(total), degenerate=int(total-live),
                            mean_deg=deg/live if live else None, max_deg=peak if live else None,
                            mean_delta=shift/total if total else None)
    return result


def _response(U, W, x, y, means):
    """Margin quantiles on current images and on historical P1 means, kept distinct."""
    h = len(means)
    z = x @ U.T
    std = _response_std(z)
    s = z @ W.T
    true = s.gather(1, y[:, None]).flatten()
    reply = dict(added_std=_quantiles(std[10*h:]), inherited_std=_quantiles(std[:10*h]))
    if len(W)-h > 1:
        others = s.scatter(1, y[:, None], -torch.inf)
        reply["current_nn"] = _quantiles(true-others[:, h:].amax(1))
    if h:
        reply["current_no"] = _quantiles(true-s[:, :h].amax(1))
        scores = (means @ U.T) @ W.T
        true = scores.diagonal()
        reply["means_on"] = _quantiles(true-scores[:, h:].amax(1))
        if h > 1:
            mask = torch.eye(h, device=x.device, dtype=torch.bool)
            reply["means_oo"] = _quantiles(true-scores[:, :h].masked_fill(mask, -torch.inf).amax(1))
    return reply


class Tracker:
    """A single task. Time is the 1-based head update index across both Adam blocks."""

    def __init__(self, U, W, n_old):
        self.h = n_old
        self.added = slice(10*n_old, None)
        self.origin = U.detach().clone()
        self.steps = 0
        self.data = {}
        self.events = []
        self.event_moments = []
        if n_old:
            part = W[:, self.added]
            if not part.numel() or bool(part.any()):
                raise ValueError("expected zero-initialized new columns")
            for key in ("first_active_step", "last_active_step", "last_closed_step", "active_steps",
                        "opened", "closed", "zero_steps", "momentum_above", "threshold_mismatch"):
                self.data[key] = torch.zeros_like(part, dtype=torch.long)
            self.data["peak_abs_weight"] = torch.zeros_like(part)
            self.data["last_preclose_weight"] = torch.zeros_like(part)

    def begin(self, U, W):
        self.prev_u, self.prev_w = U.detach().clone(), W.detach().clone()
        self.ratios = []
        self.moments = []
        self.changes = []

    @torch.no_grad()
    def step(self, before_W, after_W, opt_w):
        self.steps += 1
        if not self.h:
            return
        w, updated = before_W[:, self.added], after_W[:, self.added]
        zero, active = w == 0, updated != 0
        opened, closed = zero & active, ~zero & ~active
        # The head accumulator is read *after* step; use Adam's local clock, not self.steps.
        m_hat = opt_w.m[0, :, self.added] / (1-.9**opt_w.n)
        self.moments.append(m_hat)
        mag = m_hat.abs()
        above = zero & (mag > L1)
        self.ratios.append((mag/L1).masked_fill(~zero, -1.))
        self.changes.append(opened.to(torch.int8)-closed.to(torch.int8))
        d = self.data
        d["first_active_step"].masked_fill_(active & (d["first_active_step"] == 0), self.steps)
        d["last_active_step"].masked_fill_(active, self.steps)
        d["last_closed_step"].masked_fill_(closed, self.steps)
        d["last_preclose_weight"] = torch.where(closed, w, d["last_preclose_weight"])
        d["peak_abs_weight"] = torch.maximum(d["peak_abs_weight"], updated.abs())
        d["active_steps"].add_(active)
        d["opened"].add_(opened)
        d["closed"].add_(closed)
        d["zero_steps"].add_(zero)
        d["momentum_above"].add_(above)
        d["threshold_mismatch"].add_(above ^ opened)
        d["final_active"] = active

    def _links(self):
        # One compact transfer per epoch. Event coordinates index the full W matrix.
        change = torch.stack(self.changes)
        self.changes.clear()
        step, row, col = change.nonzero().unbind(1)
        events = torch.stack((step+self.steps-len(change)+1, row, col+10*self.h,
                              change[step, row, col].long()), dim=1)
        self.events.append(host(events.int()))
        self.event_moments.append(host(torch.stack(self.moments)[step, row, col]))
        self.moments.clear()
        # Only zero-state coordinates are eligible for the opening criterion.
        ratios = torch.stack(self.ratios)
        self.ratios.clear()
        out = {}
        for name, sl in (("old", slice(0, self.h)), ("new", slice(self.h, None))):
            v = ratios[:, sl]
            observed = v[v >= 0]
            d = self.data
            keys = ("opened", "closed", "zero_steps", "momentum_above", "threshold_mismatch", "final_active")
            counts = [d[k][sl].sum() for k in keys]
            counts.append((d["active_steps"][sl] != 0).sum())
            values = host(torch.stack(counts)).tolist()
            rec = dict(zip(keys, values[:-1], strict=True))
            ever = values[-1]
            if rec["opened"]-rec["closed"] != rec["final_active"]:
                raise ArithmeticError("inconsistent link lifetime")
            rec.update(ever_active=ever, retention=rec["final_active"]/ever if ever else None,
                       zero_above_rate=rec["momentum_above"]/rec["zero_steps"] if rec["zero_steps"] else None,
                       epoch_zero_observations=observed.numel(), epoch_abs_m_over_l1=_quantiles(observed))
            out[name] = rec
        return out

    @torch.no_grad()
    def epoch(self, U, W, T, x, y, means, *, detail):
        angle = _angle(self.prev_u, U)
        vals = host(torch.stack(((self.prev_u-U).norm(), (self.prev_w-W).norm(),
                                 angle.mean(), angle.amax(), _angle(self.origin, U).mean(),
                                 _angle(T, U).mean()))).tolist()
        move = dict(zip(("u_fro", "w_fro", "axis_deg_mean", "axis_deg_max",
                         "axis_deg_from_start", "axis_deg_from_text"), vals))
        move["boundary"] = _boundaries(self.prev_w @ self.prev_u, W @ U, self.h)
        out = dict(steps=self.steps, movement=move, links=self._links() if self.h else None)
        if detail:
            out.update(gradients=gradient_report(U, W, x, y, means), response=_response(U, W, x, y, means))
        return out

    def arrays(self):
        data = {key: host(value).copy() for key, value in self.data.items()}
        if self.events:
            data["events"] = np.concatenate(self.events)
            data["event_m_hat"] = np.concatenate(self.event_moments)
        return data
