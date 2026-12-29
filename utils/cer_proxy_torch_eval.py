"""Sealed-only tensor evaluation. Model rows use incremental indices, ties use CIFAR IDs."""
import numpy as np
import torch

from utils import cer_proxy_device as dev
from utils.cer_snapshot import read


KINDS = np.array(["ok", "OO", "ON", "NO", "NN", "base"], dtype="<U5")


def join(parts):
    ids, x, y = zip(*parts)
    return np.concatenate(ids), torch.cat(x), torch.cat(y)


def _finish(data):
    """Transfer one packed scalar vector rather than synchronizing each counter."""
    leaves = []

    def collect(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)
        elif torch.is_tensor(obj):
            leaves.append(obj)

    collect(data)
    it = iter(dev.host(torch.stack(leaves).double()))

    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        if torch.is_tensor(obj):
            return float(next(it)) if obj.is_floating_point() else int(next(it))
        return obj

    return convert(data)


def _winner(scores, order):
    return order[scores.index_select(1, order).argmax(1)]


def _true(scores, y):
    return scores.gather(1, y[:, None]).flatten()


def _ce(scores, y):
    return scores.logsumexp(1) - _true(scores, y)


def _percent(ok):
    return 100 * ok.double().mean()


def _predict(scores, ctx):
    ids, y, labels, names, order, n, cut = ctx
    win = _winner(scores, order)
    right = y == win
    typ = 1 + 2*(y >= n).long() + (win >= n).long() if n else torch.full_like(y, 5)
    kind = typ.masked_fill(right, 0)
    truth = labels[y]
    true = _true(scores, y)
    rivals = scores.scatter(1, y[:, None], -torch.inf)
    blocked = (rivals > true[:, None]) | ((rivals == true[:, None]) & (labels < truth[:, None]))
    ce = _ce(scores, y)
    record = dict(sample_id=ids, true_class=truth, pred_class=labels[win], true_score=true,
                  top1_margin=true-rivals.amax(1), blocking_count=blocked.sum(1), error_type=kind, ce=ce)
    mask = y[:, None] == torch.arange(len(names), device=y.device)
    acc = 100.*(mask & right[:, None]).sum(0).double()/mask.sum(0)
    info = dict(accuracy=_percent(right), n=len(y), correct=right.sum(),
                class_accuracy=dict(zip(map(str, names), acc.unbind())),
                errors={str(KINDS[i]): (kind == i).sum() for i in (range(1, 5) if n else [5])},
                old_ce=ce[:cut].mean() if n else None, new_ce=ce[cut:].mean(), old=None, new=None)
    if n:
        for name, rows, cols in (("old", slice(None, cut), slice(None, n)),
                                 ("new", slice(cut, None), slice(n, None))):
            span = scores[:, cols]
            within = labels[cols][_winner(span, labels[cols].argsort())]
            record["pred_"+name+"_only"] = within
            record["max_"+name+"_score"] = span.amax(1)
            record[name+"_blocking_count"] = blocked[:, cols].sum(1)
            ok = within[rows] == truth[rows]
            info[name] = dict(accuracy=_percent(right[rows]), within=_percent(ok),
                              recoverable_pp=_percent(ok & ~right[rows]),
                              correct=right[rows].sum(), n=len(ok))
    return record, info


def _pair(a, b, mask=None):
    if mask is None:
        mask = torch.ones_like(a)
    gain, loss = (mask & ~a & b).sum(), (mask & a & ~b).sum()
    return dict(rescued=gain, damaged=loss, net=gain-loss, n=mask.sum())


def _groups(a, b, cut):
    parts = {"all": _pair(a, b)}
    if cut:
        parts.update(old=_pair(a[:cut], b[:cut]), new=_pair(a[cut:], b[cut:]))
    return parts


def _pairs(before, after, birth, sizes):
    cut = sum(sizes)
    a, b = before["error_type"], after["error_type"]
    prev, now = a == 0, b == 0
    parts = _groups(prev, now, cut)
    for key, mask in (("birth_error", ~birth), ("birth_correct", birth)):
        parts[key] = _pair(prev[:cut], now[:cut], mask[:cut])
    parts["direct"] = {str(KINDS[k]): ((a == k) & now).sum() - (prev & (b == k)).sum()
                       for k in range(1, 5)}
    wrong = ~prev & ~now
    changed = wrong & (before["pred_class"] != after["pred_class"])
    parts.update(wrong_to_wrong=changed.sum(), wrong_type_change=(wrong & (a != b)).sum(),
                 wrong_same_type_change=(changed & (a == b)).sum())
    cohorts, start = [], 0
    for size in sizes:
        sl = slice(start, start+size)
        change = now[sl].long() - prev[sl].long()
        cohorts.append(dict(n=size, holdout_ce_gain=(before["ce"][sl]-after["ce"][sl]).mean(),
                            old_net=change.sum(), birth_repair=(change * ~birth[sl]).sum(),
                            birth_retention=(change * birth[sl]).sum()))
        start += size
    return parts, cohorts


def _responses(scores, y, order, opposite, n):
    true = _true(scores, y)
    rivals = scores.scatter(1, y[:, None], -torch.inf)
    den = scores.logsumexp(1)
    pred = _winner(scores, order)
    return dict(ce=den-true, true=true, centered_true=true-scores.mean(1),
                margin=true-rivals.amax(1), cross_margin=true-scores[:, opposite].amax(1),
                other_mass=(scores[:, opposite].logsumexp(1)-den).exp(),
                wrong=pred != y, cross=(pred < n) != (y < n))


def _group(base, actual, removed, inserted, y, order, opposite, n):
    before = _responses(base, y, order, opposite, n)
    after = _responses(actual, y, order, opposite, n)
    delta = {k: after[k]-before[k] for k in ("ce", "true", "centered_true", "margin",
                                            "cross_margin", "other_mass")}
    out = {k: v.mean() for k, v in delta.items()}
    out.update(n=len(y), increases={k: (v > 0).sum() for k, v in delta.items()},
               decreases={k: (v < 0).sum() for k, v in delta.items()})
    for k in ("wrong", "cross"):
        out[k] = dict(before=before[k].sum(), after=after[k].sum(),
                      gains=(before[k] & ~after[k]).sum(), losses=(~before[k] & after[k]).sum())

    def change(scores):
        return (_ce(scores, y)-before["ce"]).mean()

    deletion = change(base-removed)
    direct = change(base-removed+inserted)
    rest = change(actual-inserted+removed)
    out["path"] = dict(delete=deletion, insert=direct-deletion, refit=out["ce"]-direct,
                       column_first=direct, refit_first=rest, column_last=out["ce"]-rest,
                       interaction=out["ce"]-direct-rest)
    old = change(torch.cat((actual[:, :n], base[:, n:]), dim=1))
    new = change(torch.cat((base[:, :n], actual[:, n:]), dim=1))
    out["rows"] = dict(old=old, new=new, interaction=out["ce"]-old-new)
    return out


def _column(model, slot, x):
    return (x @ model["U"][slot])[:, None] * model["W"][:, slot]


def _effect(keep, swap, slot, x, ctx, base, actual):
    _, y, _, _, order, n, cut = ctx
    ids, other = keep["active"], swap["active"]
    rewire = len(other) == len(ids)-1
    if (slot is None or not 0 <= slot < len(ids) or not np.array_equal(
            np.delete(ids, slot), other if rewire else np.delete(other, slot))):
        raise ValueError("intervention requires one named slot")
    remove = _column(keep, slot, x)
    insert = torch.zeros_like(base) if rewire else _column(swap, slot, x)
    return {name: _group(base[rows], actual[rows], remove[rows], insert[rows], y[rows],
                         order, cols, n)
            for name, rows, cols in (("old", slice(None, cut), slice(n, None)),
                                     ("new", slice(cut, None), slice(None, n)))}


def _masked(scores, drop, ctx, pred):
    _, y, _, _, order, n, cut = ctx
    out = {}
    for mode, cols in (("old_rows", slice(None, n)), ("new_rows", slice(n, None)),
                       ("all_rows", slice(None))):
        masked = scores.clone()
        masked[:, cols] -= drop[:, cols]
        out[mode] = _groups(_winner(masked, order) == y, pred["error_type"] == 0, cut)
    return out


def _context(meta, batches):
    ids, x, y = join(batches)
    names = meta["classes"]
    labels = dev.tensor(names, x.device, torch.long)
    cut = len(y)-len(batches[-1][2])
    n = int(batches[-1][2].min())
    if (len(set(names)) != len(names) or len(ids) != len(y) or len(set(ids)) != len(ids)
            or not bool(((y < n) == (torch.arange(len(y), device=y.device) < cut)).all())
            or not bool(((y >= 0) & (y < len(names))).all())):
        raise ValueError("invalid or unpaired audit rows")
    return x, (ids, y, labels, names, labels.argsort(), n, cut)


def _head(folder, point, x, ctx):
    model = dev.load_model(folder, point, x.device)
    scores = (x @ model["U"].T) @ model["W"].T
    if scores.shape != (len(x), len(ctx[3])) or not bool(torch.isfinite(scores).all()):
        raise ValueError("invalid model scores")
    return model, scores


def training_effects(folder, batches, result):
    meta = read(folder / "trace.json")
    x, ctx = _context(meta, batches)
    bases = {}
    for row in meta["probes"]:
        point, spec = row["point"], row["spec"]
        key = row["epoch"], row["budget"]
        model, scores = _head(folder, point, x, ctx)
        if spec["kind"] == "keep":
            bases[key] = model, scores
        else:
            keep, base = bases[key]
            result[point]["effect"] = _finish(_effect(keep, model, spec["slot"], x, ctx, base, scores))


def _save_pred(out, point, pred):
    record = {k: dev.host(v) for k, v in pred.items()}
    record["error_type"] = KINDS[record["error_type"]]
    np.savez_compressed(out / (point+".npz"), **record)


def _percentages(parts):
    for pair in parts.values():
        if isinstance(pair, dict) and "net" in pair:
            pair["delta_pp"] = 100.*pair["net"]/pair["n"] if pair["n"] else None


def holdout_stage(folder, out, batches, previous_birth):
    meta = read(folder / "trace.json")
    x, ctx = _context(meta, batches)
    ids, y, _, _, _, n, cut = ctx

    def evaluate(point):
        model, scores = _head(folder, point, x, ctx)
        pred, stat = _predict(scores, ctx)
        _save_pred(out, point, pred)
        return model, scores, pred, stat

    _, _, final, info = evaluate("final")
    current = final["error_type"] == 0
    if previous_birth.shape != (cut,) or previous_birth.dtype != torch.bool:
        raise ValueError("unaligned historical cohort")
    birth = torch.cat([previous_birth, current[cut:]])
    if n:
        info["birth"] = dict(n=cut, recovered=(~birth[:cut] & current[:cut]).sum(),
                             damaged=(birth[:cut] & ~current[:cut]).sum())
    result = dict(final=_finish(info), probes={}, input_hash=dev.fingerprint(ids, x, y))
    if (folder / "models" / "extended.npz").is_file():
        _, _, other, stat = evaluate("extended")
        result["extended"] = _finish(dict(metrics=stat, pair=_groups(current, other["error_type"] == 0, cut)))
        _percentages(result["extended"]["pair"])
    bases = {}
    sizes = [len(part[0]) for part in batches[:-1]]
    for row in meta["probes"]:
        point, spec = row["point"], row["spec"]
        model, scores, pred, stat = evaluate(point)
        key = row["epoch"], row["budget"]
        if spec["kind"] == "keep":
            bases[key] = model, scores, pred
        keep, base, before = bases[key]
        stat["pair"], stat["cohorts"] = _pairs(before, pred, birth, sizes)
        if spec["kind"] in ("swap", "reset"):
            stat["mask"] = _masked(scores, _column(model, spec["slot"], x), ctx, pred)
        if spec["kind"] != "keep":
            stat["effect"] = _effect(keep, model, spec["slot"], x, ctx, base, scores)
        stat = _finish(stat)
        _percentages(stat["pair"])
        for group in stat.get("mask", {}).values():
            _percentages(group)
        pair = stat["pair"]
        for field, stratum in (("old_net","old"), ("birth_repair","birth_error"),
                               ("birth_retention","birth_correct")):
            if sum(r[field] for r in stat["cohorts"]) != pair[stratum]["net"]:
                raise ArithmeticError("cohort net counts do not add up")
        if (pair["old"]["net"] != pair["birth_error"]["net"] + pair["birth_correct"]["net"]
                or pair["wrong_to_wrong"] != pair["wrong_type_change"] + pair["wrong_same_type_change"]):
            raise ArithmeticError("inconsistent paired effects")
        result["probes"][point] = stat
    np.save(out / "birth.npy", dev.host(birth), allow_pickle=False)
    return result, birth
