"""Training-only snapshot selection. No image, score or evaluation input is retained."""
import numpy as np
import torch

from utils.cer_proxy_device import host


class Probes:
    """Bound GPU snapshot storage by one epoch.

    Optimization replaces U and W out of place. References are valid through
    the epoch. Window peaks and exact final closures share one host
    checkpoint per distinct still-relevant update.
    """

    def __init__(self, n_old):
        self.n = n_old
        self.step_number = 0
        self.pending = []
        self.best = {}
        self.last = {}
        self.closed_at = None

    def observe(self, U, W, updated):
        self.step_number += 1
        block = W[:self.n, 10*self.n:] != 0
        self.active = updated[:self.n, 10*self.n:] != 0
        closes = block & ~self.active
        counts = torch.stack((block.sum(), closes.sum()))
        self.pending.append((self.step_number, U, W, closes, counts))

    def finish_epoch(self, epoch):
        # Separate the first epoch and the optimizer restart from their neighbors.
        window = next((i for i in (1, 2, 5, 15, 30, 31, 40, 60, 90, 120) if epoch <= i), "tail")
        stats = host(torch.stack([s[-1] for s in self.pending]))
        saved = {}

        def snapshot(pos):
            step, u, w, _, _ = self.pending[pos]
            if step not in saved:
                saved[step] = dict(step=step, epoch=epoch, U=torch.from_numpy(host(u)),
                                   W=torch.from_numpy(host(w)))
            return saved[step]

        for col, kind in enumerate(("active", "closing")):
            pos = int(stats[:, col].argmax())
            count = int(stats[pos, col])
            key = f"{kind}-{window}"
            if not count or (key in self.best and count <= self.best[key]["count"]):
                continue
            self.best[key] = dict(**snapshot(pos), kind=kind, count=count,
                                  closing=host(self.pending[pos][3]) if col else None)
        # A reopened edge cancels its saved closure. Keep the final transition
        # of this epoch only for edges that have returned to zero.
        if self.closed_at is None:
            self.closed_at = np.zeros(tuple(self.active.shape), dtype=np.int64)
        if stats[:, 1].any() or self.last:
            masks = torch.stack([s[3] for s in self.pending])
            steps = torch.arange(self.pending[0][0], self.step_number+1, device=masks.device)
            latest = host((masks * steps[:, None, None]).amax(0).masked_fill(self.active, -1))
            changed = latest != 0
            self.closed_at[changed] = latest[changed].clip(min=0)
            needed = set(map(int, np.unique(self.closed_at))) - {0}
            for step in self.last.keys() - needed:
                del self.last[step]
            for pos, (step, *_) in enumerate(self.pending):
                if step in needed:
                    self.last[step] = snapshot(pos)
        self.pending.clear()

    def finish(self):
        result = dict(self.best)
        peaks = {snap["step"] for snap in result.values() if snap["kind"] == "closing"}
        for step, state in self.last.items():
            if step not in peaks:
                mask = self.closed_at == step
                result[f"last-{step}"] = dict(**state, kind="last", closing=mask, count=int(mask.sum()))
        return result
