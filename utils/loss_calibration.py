import math
import os

import numpy as np
import torch
from torch import nn


class LossCalibration(nn.Module):
    amplitude = 2.0
    tau = 1.0

    def __init__(self, *, top5=False, bidirectional=False):
        super().__init__()
        if top5 and bidirectional:
            raise ValueError("Top5 and bidirectional calibration are mutually exclusive")
        self.bidirectional = bidirectional
        self.r = 5 if top5 else 1
        if top5:
            self.environment = {key: os.environ.get(key) for key in
                                ("CLG_LOSS_CALIBRATION", "CLG_LOSS_CALIBRATION_TOP5")}
        self.weights = nn.Parameter(torch.zeros(3))
        if bidirectional:
            self.theta = nn.Parameter(torch.zeros(2))

    def _group_evidence(self, logits):
        m = min(self.r, logits.shape[1])
        if m == 1:
            evidence = logits.amax(1)
            return evidence, evidence[:, None]
        values = logits.topk(m, dim=1).values
        center = values[:, :1].detach()
        relative = (values - center) / self.tau
        evidence = center[:, 0] + self.tau * (relative.logsumexp(1) - math.log(m))
        return evidence, values

    @staticmethod
    def _concentration(logits):
        n = logits.shape[1]
        if n == 1:
            return torch.ones_like(logits[:, 0])
        p_max = logits.softmax(1).amax(1)
        return (n * p_max - 1) / (n - 1)

    @staticmethod
    def _shift(logits, known, delta):
        half = delta[:, None] / 2
        return torch.cat((logits[:, :known] + half, logits[:, known:] - half), dim=1)

    def forward(self, logits, known, *, return_stats=False):
        if known == 0:
            result = (logits, logits.new_zeros(len(logits)))
            return (*result, None) if return_stats else result
        old, old_values = self._group_evidence(logits[:, :known])
        new, new_values = self._group_evidence(logits[:, known:])
        w_old, w_new, bias = self.weights.unbind()
        u = w_old * old + w_new * new + bias
        if self.bidirectional:
            # Only the original amax branch sends calibration gradients to the classifier.
            with torch.no_grad():
                c_old = self._concentration(logits[:, :known])
                c_new = self._concentration(logits[:, known:])
                phi1 = c_old - c_new
                phi2 = torch.tanh((old - new) / 2) * (1 - (c_old + c_new) / 2)
            residual = self.theta[0] * phi1 + self.theta[1] * phi2
            delta = self.amplitude * torch.tanh(u + residual)
        else:
            delta = self.amplitude * torch.tanh(u)
        adjusted = self._shift(logits, known, delta)
        if not return_stats:
            return adjusted, delta
        stats = dict(u=u, delta=delta, S_old=old, S_new=new)
        if self.bidirectional:
            delta_v2 = self.amplitude * torch.tanh(u)
            stats.update(C_old=c_old, C_new=c_new, phi1=phi1, phi2=phi2, r=residual,
                         delta_v2=delta_v2, v2_logits=self._shift(logits, known, delta_v2))
            return adjusted, delta, stats
        for group, values, evidence in (("old", old_values, old), ("new", new_values, new)):
            probabilities = (values / self.tau).softmax(1)
            stats[f"C_{group}"] = values[:, 0] - evidence
            stats[f"p1_{group}"] = probabilities[:, 0]
            stats[f"neff_{group}"] = probabilities.square().sum(1).reciprocal()
            stats[f"R_{group}"] = values[:, 0] - values[:, -1]
        return adjusted, delta, stats

    def task_diagnostics(self, batches, labels, delta, known, total):
        values = {"delta": delta}
        if known:
            for key in batches[0]:
                values[key] = np.concatenate([batch[key] for batch in batches])
            values["D"] = values["S_old"] - values["S_new"]
        slices = {}
        for name, mask in (("all", np.ones(len(labels), dtype=bool)),
                           ("true_old", labels < known), ("true_new", labels >= known)):
            n = int(mask.sum())
            saturated = int((np.abs(delta[mask]) >= 0.99 * self.amplitude).sum())
            slices[name] = dict(N=n, saturated_count=saturated,
                                saturation_rate=saturated / n if n else None,
                                distributions={key: _distribution(column[mask]) if n else None
                                               for key, column in values.items()})
        return dict(r=self.r, tau=self.tau, A=self.amplitude, mode="top5", env=self.environment,
                    bypassed=known == 0, n_old=known, n_new=total-known,
                    m_old=min(self.r, known) if known else None,
                    m_new=min(self.r, total-known) if known else None,
                    parameters=dict(zip(("w_old", "w_new", "b"), self.weights.detach().cpu().tolist())),
                    slices=slices)


def _distribution(values):
    values = values.astype(np.float64, copy=False)
    p05, p50, p95 = np.percentile(values, [5, 50, 95]).tolist()
    return dict(N=len(values), mean=float(values.mean()), std=float(values.std()),
                min=float(values.min()), P05=p05, P50=p50, P95=p95, max=float(values.max()))


def configured_calibration(device):
    flag = os.environ.get("CLG_LOSS_CALIBRATION", "0")
    if flag == "0":
        return None
    if flag != "1":
        raise ValueError("CLG_LOSS_CALIBRATION must be 0 or 1")
    if os.environ.get("CLG_CALIBRATION_DIR") or os.environ.get("CLG_CALIBRATION_MODE"):
        raise ValueError("Unset CLG_CALIBRATION_DIR and CLG_CALIBRATION_MODE for loss calibration")
    top5 = os.environ.get("CLG_LOSS_CALIBRATION_TOP5", "0")
    if top5 not in ("0", "1"):
        raise ValueError("CLG_LOSS_CALIBRATION_TOP5 must be 0 or 1")
    bidirectional = os.environ.get("CLG_LOSS_CALIBRATION_BIDIRECTIONAL", "0")
    if bidirectional not in ("0", "1"):
        raise ValueError("CLG_LOSS_CALIBRATION_BIDIRECTIONAL must be 0 or 1")
    return LossCalibration(top5=top5 == "1", bidirectional=bidirectional == "1").to(device)


def prediction_metrics(pred, labels, known):
    old = labels < known
    pred_old = pred < known
    correct = pred == labels
    return dict(old_accuracy_pct=float(100 * correct[old].mean()) if old.any() else None,
                new_accuracy_pct=float(100 * correct[~old].mean()),
                old_to_new=int((old & ~pred_old).sum()), new_to_old=int((~old & pred_old).sum()),
                old_to_wrong_old=int((old & pred_old & ~correct).sum()),
                new_to_wrong_new=int((~old & ~pred_old & ~correct).sum()))


def within_group_errors(logits, labels, known):
    """Count samples whose true class scores below another class in its own group."""
    true_score = logits.gather(1, labels[:, None]).squeeze(1)
    old = labels < known
    old_errors = (logits[old, :known].amax(1) > true_score[old]).sum().item() if known else 0
    new_errors = (logits[~old, known:].amax(1) > true_score[~old]).sum().item()
    return old_errors, new_errors
