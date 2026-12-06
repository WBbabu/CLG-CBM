import os

import torch
from torch import nn


class LossCalibration(nn.Module):
    amplitude = 2.0

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(3))

    def forward(self, logits, known):
        if known == 0:
            return logits, logits.new_zeros(len(logits))
        old, new = logits[:, :known], logits[:, known:]
        w_old, w_new, bias = self.weights.unbind()
        delta = self.amplitude * torch.tanh(w_old * old.amax(1) + w_new * new.amax(1) + bias)
        half = delta[:, None] / 2
        return torch.cat((old + half, new - half), dim=1), delta


def configured_calibration(device):
    flag = os.environ.get("CLG_LOSS_CALIBRATION", "0")
    if flag == "0":
        return None
    if flag != "1":
        raise ValueError("CLG_LOSS_CALIBRATION must be 0 or 1")
    if os.environ.get("CLG_CALIBRATION_DIR") or os.environ.get("CLG_CALIBRATION_MODE"):
        raise ValueError("Unset CLG_CALIBRATION_DIR and CLG_CALIBRATION_MODE for loss calibration")
    return LossCalibration().to(device)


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
