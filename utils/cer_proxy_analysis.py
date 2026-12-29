"""Post-lock paired comparisons. No optimizer or data-provider dependencies."""
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr

from utils.cer_proxy_io import ARMS
from utils.cer_proxy_panel import matched


def mean(values):
    numbers = [v for v in values if v is not None]
    return float(np.mean(numbers)) if numbers else None


def tol(value):
    return 1e-8 * max(1., abs(value))


def rank_stats(actual, estimated, keep_risk, proxy_keep):
    """Each vector starts with the keep action. Stable ordering breaks all ties."""
    truth, pred = np.array(actual), np.array(estimated)
    if (truth.shape != pred.shape or truth.ndim != 1 or truth[0] != 0. or pred[0] != 0.
            or not np.isfinite([truth, pred]).all()):
        raise ValueError("unpaired gain vectors")
    eps, tau = tol(keep_risk), tol(proxy_keep)
    best = int(np.flatnonzero(pred >= pred.max()-tau)[0])
    span = float(np.ptp(truth))
    regret = float(truth.max()-truth[best])
    a, p = truth[1:], pred[1:]
    positive = p > tau
    reversed_sign = (a < -eps) & positive
    k = min(3, len(a))
    hit = None
    if k:
        true_top, pred_top = (np.argsort(-v, kind="stable")[:k] for v in (a, p))
        hit = len(set(true_top) & set(pred_top)) / k
    rho = None
    if len(a) > 1 and np.ptp(a) > eps and np.ptp(p) > tau:
        rho = float(spearmanr(a, p)[0])
    return dict(n=len(a), span=span, index=best, regret=regret,
                normalized=regret / span if span >= 10*eps else None,
                selected_gain=float(truth[best]), mae=mean(abs(p-a)),
                rmse=float(np.sqrt(np.mean((p-a)**2))) if k else None,
                positive=int(positive.sum()), reverse=int(reversed_sign.sum()),
                missed=int(((a > eps) & ~positive).sum()), ties=int((abs(p) <= tau).sum()),
                true_ties=int((abs(a) <= eps).sum()), spearman=rho, top3=hit)


def decompose(keep, other):
    """Two exact paths. Delta alone cancels unless clipping acts differently."""
    def gains(name):
        return keep["arms"][name]-other["arms"][name]
    baseline = gains("P2")
    raw = gains("P3") - baseline
    bound = gains("D") - baseline
    conditional = gains("P4") - gains("D")
    cut = gains("P4") - gains("P3")
    if not np.isclose(raw, keep["l"]-other["l"], atol=1e-9, rtol=1e-9):
        raise ArithmeticError("slope is inconsistent with finite CE change")
    if not np.isclose(keep["delta"], other["delta"], atol=1e-12, rtol=0.):
        raise ArithmeticError("changing birth gap")
    return dict(branch=keep["branch"] + "/" + other["branch"],
                d_branch=keep["d_branch"] + "/" + other["d_branch"],
                slope_raw=raw, clipping=cut, gap_clipped=bound, slope_given_bound=conditional,
                slope_clip_interaction=conditional-raw,
                lower=keep["lower"]-other["upper"], upper=keep["upper"]-other["lower"])


def opportunity(points, truth, arms):
    """How much room was there to improve on P2? Never used for selection."""
    order = sorted(points, key=lambda p: truth[p]["value"])
    best = order[0]
    eps = tol(truth[points[0]]["value"])
    hit = {a: r["regret"] <= eps for a, r in arms.items()}
    p2 = arms["P2"]["pick"]
    gap = {a: truth[best]["arms"][a] - truth[p2]["arms"][a] for a in ("P2", "P4")}
    return dict(swaps=len(points)-1, oracle=best, hit=hit,
                top_gap=truth[order[1]]["value"]-truth[best]["value"] if len(order)>1 else None,
                profitable=truth[points[0]]["value"]-truth[best]["value"] > eps,
                p2_miss=not hit["P2"], changed=p2 != arms["P4"]["pick"],
                recovered=not hit["P2"] and hit["P4"], damaged=hit["P2"] and not hit["P4"],
                p2_gap=gap["P2"], closed=gap["P2"]-gap["P4"], remaining=gap["P4"],
                p4_tolerance=tol(truth[points[0]]["arms"]["P4"]))


def opportunity_summary(items):
    nonempty = [x for x in items if x["swaps"]]
    return dict(pools=len(items), empty=len(items)-len(nonempty), nonempty=len(nonempty),
                multi=sum(x["swaps"] >= 2 for x in items),
                counts=dict(Counter(x["swaps"] for x in items)),
                hits_nonempty={a: sum(x["hit"][a] for x in nonempty) for a in ARMS},
                **{k: sum(x[k] for x in items)
                   for k in ("profitable", "p2_miss", "changed", "recovered", "damaged")})


def compare_set(rows, truth, held):
    names = [r["point"] for r in rows]
    if rows[0]["spec"]["kind"] != "keep":
        raise ValueError("missing matched keep")
    base = held[names[0]]
    reference = truth[names[0]]
    true_gain = [reference["value"]-truth[p]["value"] for p in names]
    held_gain = [base["old_ce"]-held[p]["old_ce"] for p in names]
    held_net = [held[p]["pair"]["old"]["net"] for p in names]
    train_eps = tol(reference["value"])
    held_eps = tol(base["old_ce"])

    def rank(tr, gains, birth=None):
        result = {}
        for name in ARMS:
            risk = tr[0]["arms"][name]
            pred = [risk - v["arms"][name] for v in tr]
            stats = rank_stats(gains, pred, tr[0]["value"], risk)
            pick = names[stats.pop("index")]
            pair = held[pick]["pair"]
            full = dict(holdout_ce_gain=base["old_ce"]-held[pick]["old_ce"],
                        old_net=pair["old"]["net"], birth_repair=pair["birth_error"]["net"],
                        birth_retention=pair["birth_correct"]["net"])
            scope = dict(full, old_scope="all_old")
            if birth is not None:
                scope = dict(held[pick]["cohorts"][birth], old_scope="birth",
                             global_at_pick=full, birth=birth)
                scope["holdout_n"] = scope.pop("n")
            result[name] = dict(stats, **scope, pick=pick, abstain=pick == names[0],
                                new_ce_gain=base["new_ce"]-held[pick]["new_ce"],
                                new_scope="current", new_net=pair["new"]["net"],
                                no_delta=held[pick]["errors"]["NO"]-base["errors"]["NO"])
        return result

    all_rows = [truth[p] for p in names]
    cohorts = []
    for b in range(len(reference["cohorts"])):
        values = [v["cohorts"][b] for v in all_rows]
        gains = [values[0]["value"]-v["value"] for v in values]
        cohorts.append(dict(birth=b, arms=rank(values, gains, b),
                            transitions=[decompose(values[0], v) for v in values[1:]]))
    bridge = dict(training_better=sum(a > train_eps for a in true_gain),
                  train_to_holdout=sum(a > train_eps and b < -held_eps for a, b in zip(true_gain, held_gain)),
                  holdout_better=sum(b > held_eps for b in held_gain),
                  ce_to_accuracy=sum(b > held_eps and k < 0 for b, k in zip(held_gain, held_net)))
    arms = rank(all_rows, true_gain)
    return dict(points=names, arms=arms, cohorts=cohorts, bridge=bridge,
                opportunity=opportunity(names, truth, arms),
                keep_feasible=rows[0]["feasible"])


def budget_check(short, long, truth, held):
    """Pair restricted sets before ranking. No short-horizon winner conditioning."""
    s = {r["spec"]["key"]: r["point"] for r in short}
    groups = [r for r in long if r["spec"]["kind"] in ("swap", "keep")]
    keys = [r["spec"]["key"] for r in groups]
    l = {r["spec"]["key"]: r["point"] for r in long}
    if not set(l).issubset(s) or len(keys) != 5 or keys[0] != "keep":
        raise ValueError("broken 5/20 pairing")

    def gains(points, arm):
        def risk(key):
            if arm == "truth":
                return truth[points[key]]["value"]
            if arm == "holdout":
                return held[points[key]]["old_ce"]
            return truth[points[key]]["arms"][arm]
        return risk("keep"), [risk("keep")-risk(k) for k in keys]

    early, g5 = gains(s, "truth")
    late, g20 = gains(l, "truth")
    n, flips = 0, 0
    for u, v in zip(g5[1:], g20[1:]):
        if abs(u) > tol(early) and abs(v) > tol(late):
            n += 1
            flips += int(u*v < 0)
    checks = {}
    for name in ("truth", "holdout", *ARMS):
        v5, p5 = gains(s, name)
        v20, p20 = gains(l, name)
        checks[name] = dict(early_to_late=rank_stats(g20, p5, late, v5),
                            late_to_late=rank_stats(g20, p20, late, v20),
                            stability=rank_stats(p20, p5, v20, v5))
    return dict(keys=keys, nonzero=n, flips=flips, true5=g5, true20=g20, checks=checks,
                controls={key: [truth[m["keep"]]["value"]-truth[m[key]]["value"] for m in (s, l)]
                          for key in l if "reset" in key or "rewire" in key})


def paired_times(probes, truth):
    """Same random terms, slots and batches at all four checkpoints."""
    panel = defaultdict(dict)
    for r in probes:
        spec = r["spec"]
        if r["budget"] != 5 or spec.get("proposal") != "random":
            continue
        epoch = r["epoch"]
        keep, swap = truth[f"e{epoch}-h5-keep"], truth[r["point"]]
        gains = {a: keep["arms"][a]-swap["arms"][a] for a in ARMS}
        panel[spec["slot"], spec["word"]][epoch] = dict(gains, truth=keep["value"]-swap["value"])
    if len(panel) != 4 or any(set(v) != {5, 15, 25, 90} for v in panel.values()):
        raise ValueError("unmatched random panel across epochs")
    return [dict(slot=j, word=k, gains=v) for (j,k), v in panel.items()]


def outcomes(rows, truth, held):
    """Equal-budget, within-snapshot gains. Positive gains mean lower risk."""
    base, = (r for r in rows if r["spec"]["kind"] == "keep")
    k = base["point"]
    result = []
    for row in rows:
        p = row["point"]
        old = truth[k]["value"] - truth[p]["value"]
        new = base["fit"]["current_ce"] - row["fit"]["current_ce"]
        old_h = held[k]["old_ce"] - held[p]["old_ce"]
        new_h = held[k]["new_ce"] - held[p]["new_ce"]
        result.append(dict(point=p, spec=row["spec"], guard=row["guard"], feasible=row["feasible"],
                           train_old=old, train_new=new, train_both=old > 0 and new > 0,
                           held_old=old_h, held_new=new_h, held_both=old_h > 0 and new_h > 0,
                           objective_gain=base["fit"]["objective"]-row["fit"]["objective"],
                           train_net=row["guard"]["correct"]-base["guard"]["correct"],
                           train_no_delta=row["guard"]["no"]-base["guard"]["no"],
                           held_pair=held[p]["pair"]))
    return result


def stage_summary(trace, truth, held, decisions):
    probes = trace["probes"]
    if set(truth) != set(held) or set(held) != {r["point"] for r in probes}:
        raise ValueError("score coverage mismatch")
    groups = defaultdict(list)
    for r in probes:
        groups[r["epoch"], r["budget"]].append(r)
    results, extension = [], []
    for (epoch, budget), rows in groups.items():
        pool = [r for r in rows if r["spec"]["kind"] in ("keep", "swap")]
        if budget == 20:
            extension.append(budget_check(groups[epoch, 5], rows, truth, held))
        elif len(pool) != 9:
            raise ValueError("wrong ordinary proposal count")
        raw = compare_set(pool, truth, held)
        guarded = compare_set([pool[0]]+[r for r in pool[1:] if r["feasible"]], truth, held)
        for a in ARMS:
            if decisions[a][pool[0]["point"]] != dict(raw=raw["arms"][a]["pick"],
                                                      guarded=guarded["arms"][a]["pick"]):
                raise ArithmeticError("a post-lock selection differs from its blind decision")
        controls = []
        for row in pool[1:]:
            pos = row["spec"]["position"]
            reset, rewire = (next(r["point"] for r in rows if r["spec"]["position"] == pos
                                  and r["spec"]["kind"] == kind) for kind in ("reset","rewire"))
            swap = row["point"]
            controls.append(dict(point=swap, reset=reset, rewire=rewire,
                                 vs_keep=truth[pool[0]["point"]]["value"]-truth[swap]["value"],
                                 vs_reset=truth[reset]["value"]-truth[swap]["value"],
                                 vs_rewire=truth[rewire]["value"]-truth[swap]["value"]))
        splits = {method: compare_set([pool[0]]+[r for r in pool[1:] if r["spec"]["proposal"] == method],
                                      truth, held)["arms"] for method in ("gradient", "random")}
        result = dict(epoch=epoch, budget=budget, raw=raw, guarded=guarded["arms"],
                      guarded_opportunity=guarded["opportunity"],
                      matches=matched(rows, truth, trace["stage"]), outcomes=outcomes(rows, truth, held),
                      by_source=splits, controls=controls)
        results.append(result)
    return dict(t=trace["stage"], sets=results, extension=extension, panel=paired_times(probes, truth),
                proposals=trace["panels"])


def aggregate(rows):
    if not rows:
        raise ValueError("no proxy sets")
    result = {}
    for name in ARMS:
        group = [row[name] for row in rows]
        positive = sum(r["positive"] for r in group)
        reverse = sum(r["reverse"] for r in group)
        n = sum(r["n"] for r in group)
        stats = {f: mean(r[f] for r in group)
                 for f in ("mae", "rmse", "normalized", "regret", "spearman", "top3",
                           "selected_gain", "holdout_ce_gain", "new_ce_gain", "abstain")}
        counts = {f: sum(r[f] for r in group)
                  for f in ("new_net", "old_net", "birth_repair", "birth_retention", "no_delta")}
        result[name] = dict(stats, **counts, sets=len(group), n=n, positive=positive, reverse=reverse,
                            reverse_rate=reverse/positive if positive else None,
                            coverage=positive/n if n else None,
                            informative=sum(r["normalized"] is not None and r["n"] == 8 for r in group))
    return result


def trajectory(protocol, results, stages):
    finals = [r["final"] for r in results]
    carrier = dict(A_avg=mean(r["accuracy"] for r in finals),
                   A_inc=mean(r["accuracy"] for r in finals[1:]),
                   Old=mean(r["old"]["accuracy"] for r in finals[1:]),
                   New=mean(r["new"]["accuracy"] for r in finals[1:]),
                   Last=finals[-1]["accuracy"], final_birth=finals[-1]["birth"])
    carrier["errors"] = {k: sum(r["errors"][k] for r in finals[1:]) for k in ("OO","ON","NO","NN")}
    carrier["within"] = {k: mean(r[k]["within"] for r in finals[1:]) for k in ("old","new")}
    sets = [s for stage in stages for s in stage["sets"] if s["budget"] == 5]
    if len(sets) != len(stages)*4:
        raise ValueError("missing decision point")
    by_time = {str(e): aggregate([s["raw"]["arms"] for s in sets if s["epoch"] == e])
               for e in protocol["times"]}
    decisions = [s for s in sets if s["epoch"] != 90]
    by_age, transitions = defaultdict(list), []
    for stage in stages:
        for s in stage["sets"]:
            if s["budget"] != 5 or s["epoch"] == 90:
                continue
            for c in s["raw"]["cohorts"]:
                by_age[stage["t"]-c["birth"]].append(c["arms"])
                transitions.extend(c["transitions"])
    ages = {str(age): aggregate(group) for age, group in by_age.items()}
    if len(stages) > 1:
        ages["remote"] = aggregate([r for a, group in by_age.items() if a > 1 for r in group])
    extras = [item for stage in stages for item in stage["extension"]]
    branch = dict(pairs=dict(Counter(p["branch"] for p in transitions)),
                  excluding_zero=mean(p["lower"] > 0 or p["upper"] < 0 for p in transitions),
                  mean_abs={k: mean(abs(p[k]) for p in transitions) for k in
                            ("slope_raw", "clipping", "gap_clipped", "slope_given_bound",
                             "slope_clip_interaction")})
    bridge = ("training_better", "train_to_holdout", "holdout_better", "ce_to_accuracy")
    return dict(plan=protocol["plan"], carrier=carrier, stages=stages, by_time=by_time,
                overall=aggregate([s["raw"]["arms"] for s in decisions]),
                guarded=aggregate([s["guarded"] for s in decisions]),
                opportunity=dict(raw=opportunity_summary([s["raw"]["opportunity"] for s in decisions]),
                                 guarded=opportunity_summary([s["guarded_opportunity"] for s in decisions])),
                by_age=ages, age_scope=dict(old="local_birth", new="current_per_birth_action"),
                clipping=branch,
                bridge={k: sum(s["raw"]["bridge"][k] for s in decisions) for k in bridge},
                extension=dict(sets=len(extras), flips=sum(r["flips"] for r in extras),
                               nonzero=sum(r["nonzero"] for r in extras),
                               early_oracle_regret=mean(r["checks"]["truth"]["early_to_late"]["normalized"]
                                                        for r in extras)))


def compare(summaries):
    """Engineering gates on three matched long trajectories. The short run is descriptive."""
    by_plan = {s["plan"]: s for s in summaries}
    if len(summaries) != 4 or set(by_plan) != {"long1993", "long1994", "long1995", "short1993"}:
        raise ValueError("compare requires the four predeclared T0 simulations")
    if any(s["protocol"] != summaries[0]["protocol"] for s in summaries):
        raise ValueError("protocols differ between trajectories")
    longs = [s for key, s in by_plan.items() if key.startswith("long")]
    checks = []
    for s in longs:
        a = s["overall"]
        p, g, c = a["P2"], a["P3"], a["P4"]
        valid = all(a[k]["informative"] >= 12 and a[k]["positive"] >= 20
                    for k in ("P2", "P3", "P4", "D", "Q"))
        valid &= all(p[k] is not None and p[k] > 1e-8 for k in ("mae", "normalized"))
        slope = (valid and g["mae"] <= .9*p["mae"] and g["normalized"] <= p["normalized"])
        bounded = (valid and c["normalized"] <= .9*p["normalized"] and c["mae"] <= p["mae"]
                   and c["reverse_rate"] <= p["reverse_rate"] and c["coverage"] >= p["coverage"]-.05)
        independent = valid and c["normalized"] < min(a["D"]["normalized"], a["Q"]["normalized"])
        guarded = s["guarded"]["P4"]
        generalization_loss = (guarded["new_net"] < 0 or
                               (guarded["selected_gain"] > 0 and guarded["old_net"] < 0))
        age = {}
        for group in ("1", "remote"):
            zone = s["by_age"][group]
            pairs = [(zone["P4"][f], zone["P2"][f]) for f in ("normalized", "reverse_rate")]
            age[group] = None if any(None in item for item in pairs) else any(x > y for x, y in pairs)
        checks.append(dict(plan=s["plan"], enough=valid, slope=slope, bounded=bounded,
                           independent=independent, joint=slope and bounded and independent,
                           guarded_empty=not guarded["n"], harm=generalization_loss, worse=age))
    adequate = all(c["enough"] and not c["guarded_empty"] and
                   None not in c["worse"].values() for c in checks)
    paired = sum(c["joint"] for c in checks)
    pooled = {a: mean(s["overall"][a]["normalized"] for s in longs) for a in ("P2","P4")}
    passed = (adequate and paired >= 2 and pooled["P4"] < pooled["P2"]
              and sum(c["harm"] for c in checks) < 2
              and all(sum(c["worse"][k] for c in checks) < 2 for k in ("1", "remote")))
    # Do not invent a post-hoc minimum or label an estimation gate a selection result.
    protected = {}
    for s in longs:
        info = s["opportunity"]["guarded"]
        protected[s["plan"]] = dict(info, single_pool=info["nonempty"] == 1, status=(
            "no_choice" if not info["nonempty"] else
            "no_p2_headroom" if not info["p2_miss"] else
            "no_action_change" if not info["changed"] else "review_required"))
    return dict(checks=checks, mean_regret=pooled, short=by_plan["short1993"]["overall"],
                scope="proxy_estimation_only", protected_choice_evidence=protected,
                automatic_advance=False,
                mechanism="eligible_for_review" if passed else "failed" if adequate else "insufficient",
                horizons={plan: s["extension"] for plan, s in by_plan.items()})
