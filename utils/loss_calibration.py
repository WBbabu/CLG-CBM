import torch
from torch import nn


class LossCalibration(nn.Module):
    """A'-DRC with detached group concentration features."""

    amplitude = 2.0

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(3))
        self.theta = nn.Parameter(torch.zeros(2))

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
        old = logits[:, :known].amax(1)
        new = logits[:, known:].amax(1)
        w_old, w_new, bias = self.weights.unbind()
        u = w_old * old + w_new * new + bias
        # Only the original amax branch sends calibration gradients to the classifier.
        with torch.no_grad():
            c_old = self._concentration(logits[:, :known])
            c_new = self._concentration(logits[:, known:])
            phi1 = c_old - c_new
            phi2 = torch.tanh((old - new) / 2) * (1 - (c_old + c_new) / 2)
        residual = self.theta[0] * phi1 + self.theta[1] * phi2
        delta = self.amplitude * torch.tanh(u + residual)
        adjusted = self._shift(logits, known, delta)
        if not return_stats:
            return adjusted, delta

        delta_v2 = self.amplitude * torch.tanh(u)
        stats = dict(u=u, delta=delta, S_old=old, S_new=new,
                     C_old=c_old, C_new=c_new, phi1=phi1, phi2=phi2, r=residual,
                     delta_v2=delta_v2, v2_logits=self._shift(logits, known, delta_v2))
        return adjusted, delta, stats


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
