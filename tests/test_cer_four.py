from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cer_synthetic import fixture
from models.cer_e0 import ConceptPool, active_concepts, fit_head, matched_head
from run_cer_competition import fit_snapshot, fit_stage, transition
from utils import cer_metrics, cer_snapshot
from utils.cer_four_eval import (birth_partition, check_cohort, contrasts, evaluate_locked_heads,
                                 evidence, history, new_requirement, reachable, summarize,
                                 support_changes, verify_locked)
from utils.cer_four_io import ARMS, digest, prepare_output, save
from utils.cer_joint import SolverError
from utils.cer_snapshot import load_train_snapshot, protocol, read
from utils.cer_statistics import Moments, rank_concepts, unit_rows


TASKS = [[5, 3, 2, 0], [6, 1], [7, 4]]


def synthetic_snapshots(root, tasks=TASKS, d=43, samples=24, terms_per_class=15, seed=412):
    """Mock P1C artifacts. No CLIP, training loop, CIFAR files, or real labels."""
    rng = np.random.RandomState(seed)
    pool = ConceptPool()
    stats = None
    support = ()
    axes = np.empty((0, d))
    dev, truth = [], []
    for t, arrival in enumerate(tasks):
        first = len(axes)
        start = 0 if stats is None else len(stats.classes)
        terms = [(c, f"c{c}", f"text_{c}_{j}") for c in arrival for j in range(terms_per_class)]
        if t:
            terms.append((arrival[0], "new", f"TEXT_{tasks[0][0]}_0"))
        pool.extend(t, terms, lambda words: rng.randn(len(words), d))
        x = unit_rows(rng.randn(len(arrival)*samples, d))
        y = np.repeat(arrival, samples)
        current = Moments.from_task(x, y, arrival)
        stats = current if t == 0 else stats.merge(current)
        ranks = rank_concepts(stats, pool.axes, arrival)
        support += tuple(tuple(map(int, ranks[c][0][:32])) for c in arrival)
        initial = fit_head(stats, pool.axes, support)
        active, meta = active_concepts(initial, start, first)
        axes = np.vstack((axes, pool.axes[first:]))
        axes[active] = unit_rows(axes[active]+rng.randn(len(active), d)*.003)
        edited = np.flatnonzero(np.any(axes != pool.axes, axis=1))
        head = matched_head(stats, axes, initial)
        folder = root/f"T{t}"
        step = folder/"step_200"
        step.mkdir(parents=True)
        save(folder/"support.json", dict(**meta, classes=stats.classes, inherited_classes=start,
                                         carry_step=200, support=support, active=active,
                                         actual_updates=200 if len(active) else 0))
        save(folder/"concepts.json", pool.records)
        np.savez(folder/"state.npz", means=stats.means, counts=stats.counts,
                 second=stats.second, axes=pool.axes)
        # Access to either object member would abort with allow_pickle=False.
        np.savez(step/"model.npz", classes=stats.classes, weight=head.weight, bias=head.bias,
                 ids=edited, directions=axes[edited], mean_signed=None, mean_absolute=None)
        (step/"diagnostics.json").write_text("invalid and forbidden")
        dev.extend(unit_rows(rng.randn(len(arrival)*4, d)))
        truth.extend(np.repeat(arrival, 4))
        features, labels = np.asarray(dev), np.asarray(truth)
        ids = np.arange(len(dev)) + 103
        scores = head.scores(features @ axes.T)
        yield features, ids, labels, scores, cer_metrics.winner(scores, stats.classes)


def reference_config():
    order = np.random.RandomState(1993).permutation(100)
    return dict(mode="trajectory", split="dev", t0_steps=200, inc_steps=200, budget=32,
                checkpoints=None, early_stopping=False, metadata=dict(seed=1993, model="ViT-B/16"),
                configured=dict(train_per_class=400, evaluation_per_class=100),
                ridge_relative=.001, mapping_lr=.001, alignment_weight=1.,
                tasks=[x.tolist() for x in np.split(order, range(50, 100, 5))])


def check_trajectory():
    """Explicit, larger integration check run separately from unit tests."""
    from time import perf_counter
    from utils.cer_resources import PhaseResources
    with TemporaryDirectory() as temp, PhaseResources("cpu") as clock:
        start = perf_counter()
        root, locked = Path(temp)/"mock", Path(temp)/"locked"
        root.mkdir()
        cfg = reference_config()
        tasks = cfg["tasks"]
        save(root/"effective_config.json", cfg)
        save(root/"completion.json", dict(last_task=10, partial=False))
        for _ in synthetic_snapshots(root, tasks, 512, 400, 2):
            pass
        print("fixture seconds", perf_counter()-start, flush=True)
        start = perf_counter()
        fit_snapshot(root, locked)
        manifest = verify_locked(locked, tasks)
        print("fit and verify seconds", perf_counter()-start)
        for arm in ("R01", "R11"):
            turns = [turn for t in range(1, len(tasks))
                     for turn in read(locked/f"T{t}"/f"{arm}.json")["iterations"]]
            selected = [r for r in turns if r["selected_attempt"] is not None]
            strict = [r for r in selected if r["attempts"][r["selected_attempt"]]["strict"]]
            assert len(strict) == manifest[arm]["strict_steps"]
            assert len(selected)-len(strict) == manifest[arm]["ordinary_steps"]
            assert sum(not r["attempts"][0]["feasible"] for r in strict) == manifest[arm]["recovery_steps"]
        for t, row in enumerate(manifest["stages"][1:], 1):
            report = read(locked/f"T{t}"/"training.json")
            print(t, report["rates"]["all"]["slots"],
                  [(arm, report[arm]["accepted"], report[arm]["stop"]) for arm in ("R01", "R11")],
                  row["global_pass"])
            folder = locked/f"T{t}"
            with np.load(folder/"edges.npz") as edges:
                for arm in ("R10", "R11"):
                    audit = report["comparisons"][arm+"-R00"]
                    i, j = audit["worst_pair"]
                    print(t, arm, "delta", audit["delta"], "failed", audit["failed_groups"],
                          "violations", audit["violations"], "shortfall", audit["largest_violation"],
                          "worst", edges["classes"][i], edges["classes"][j])
                target = edges["masks"][:2].any(axis=0)
                diff = ((edges["R10"]-edges["R00"])*target).sum(1)/target.sum(1)
                rows = read(folder/"exchanges.json")["rows"]
                improved = np.array([sum(e["delta_u"] for e in r["path"]) > 0 for r in rows])
                new = len(tasks[t])
                lost = (diff < 0) & improved
                print(t, "positive Fisher rows", improved.sum(), "lost margin old/new",
                      lost[:-new].sum(), lost[-new:].sum())
            if row["global_pass"] is None or report["dev_pass"] is not None:
                raise AssertionError("invalid separation of training and dev")
        print("output bytes", sum(f.stat().st_size for f in locked.rglob("*") if f.is_file()))
    print(clock.report())


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.input = self.root/"p1c"
        self.input.mkdir()
        self.data = synthetic_snapshots(self.input)
        self.locked = self.root/"heads"

    def test_protocol(self):
        save(self.input/"completion.json", dict(last_task=10, partial=False))
        cfg = reference_config()
        file = self.input/"effective_config.json"
        save(file, cfg)
        self.assertEqual(protocol(self.input), cfg["tasks"])
        for key, value in (("split", "official"), ("mode", "local"), ("t0_steps", 20),
                           ("tasks", cfg["tasks"][::-1]), ("inc_steps", 20),
                           ("metadata", dict(seed=4, model="ViT-B/16"))):
            file.unlink()
            save(file, {**cfg, key: value})
            self.assertRaises(ValueError, protocol, self.input)
        (self.input/"completion.json").unlink()
        self.assertRaises(FileNotFoundError, protocol, self.input)

    def test_training_keys_and_no_future(self):
        next(self.data)
        self.assertFalse((self.input/"T1").exists())
        real = cer_snapshot.read_arrays
        with patch("utils.cer_snapshot.read_arrays", wraps=real) as reader:
            s = load_train_snapshot(self.input, 0, TASKS[0], None)
        self.assertEqual([entry.args[1] for entry in reader.call_args_list], [
            ("means", "counts", "second", "axes"),
            ("ids", "directions", "weight", "bias", "classes")])
        self.assertTrue((s.learned_at[np.asarray(s.base.support)] == 0).all())
        next(self.data)
        second = load_train_snapshot(self.input, 1, TASKS[1], s)
        self.assertEqual(len(s.words[0]["sources"]), 1)
        self.assertEqual(len(second.words[0]["sources"]), 2)
        self.assertEqual(second.base.support[:4], s.base.support)
        np.testing.assert_array_equal(second.axes[:len(s.axes)], s.axes)
        np.testing.assert_array_equal(second.learned_at[:len(s.axes)], s.learned_at)
        self.assertRaises(ValueError, load_train_snapshot, self.input, 1, TASKS[1], None)
        self.assertRaises(ValueError, load_train_snapshot, self.input, 1, TASKS[1][::-1], s)

    def test_future_provenance_is_invalid(self):
        next(self.data)
        path = self.input/"T0"/"concepts.json"
        words = read(path)
        words[0]["sources"][0]["task"] = 2
        path.unlink()
        save(path, words)
        self.assertRaises(ValueError, load_train_snapshot, self.input, 0, TASKS[0], None)

    def test_corrupted_or_rewritten_axis(self):
        next(self.data)
        prior = load_train_snapshot(self.input, 0, TASKS[0], None)
        next(self.data)
        path = self.input/"T1"/"step_200"/"model.npz"
        with np.load(path) as archive:
            fields = {k: archive[k] for k in ("classes", "weight", "bias", "ids", "directions")}
        fields["directions"][0] *= -1
        np.savez(path, **fields)
        self.assertRaises(AssertionError, load_train_snapshot, self.input, 1, TASKS[1], prior)

    def test_no_exchange_identity(self):
        s, names = fixture()
        log = fit_stage(s, names, self.locked, max_swaps=0, max_updates=2)
        self.assertIsNone(log["dev_pass"])
        self.assertEqual(log["R01"]["accepted"], 2)
        with np.load(self.locked/"heads.npz") as f:
            for key in ("ids", "w", "b"):
                for left, right in (("R10", "R00"), ("R11", "R01")):
                    np.testing.assert_array_equal(f[left+"_"+key], f[right+"_"+key])
            np.testing.assert_array_equal(f["R01_first_w"], f["R11_first_w"])
        self.assertEqual(log["rates"]["all"]["changed"], 0)

    def test_saved_direction_and_no_attribution(self):
        s, names = fixture(2, 20, 5, 80, 180, 80)
        record = fit_stage(s, names, self.locked, strategy="C")
        self.assertEqual(record["strategy"], "C")
        for arm in ("R01", "R11"):
            log = read(self.locked/f"{arm}.json")
            selected = [turn["attempts"][turn["selected_attempt"]] for turn in log["iterations"]
                        if turn["selected_attempt"] is not None]
            self.assertEqual(sum(item["strict"] for item in selected), record[arm]["strict_steps"])
            self.assertEqual(log["recovery_steps"], record[arm]["recovery_steps"])
            self.assertEqual(log["strategy"], "C")
        self.assertEqual(record["R01"]["strict_steps"], 3)
        diag = read(self.locked/"no_rows.json")
        self.assertTrue(diag["available"])
        self.assertAlmostEqual(np.mean([r["delta"] for r in diag["rows"]]),
                               record["comparisons"]["R10-R00"]["delta"][1])

    def test_invalid_destination_or_limits(self):
        self.assertRaises(ValueError, prepare_output, self.input/"sub", self.input)
        self.assertRaises(ValueError, fit_snapshot, self.input, self.locked, 1, -4)
        self.assertRaises(ValueError, fit_snapshot, self.input, self.locked, -1, 1)
        self.assertRaises(ValueError, fit_snapshot, self.input, self.locked, strategy="unknown")
        self.assertFalse(self.locked.exists())

    def test_solver_failure_never_locks(self):
        s, names = fixture()
        with patch("run_cer_competition.snapshots", return_value=[s]), \
                patch("run_cer_competition.solve_joint", side_effect=SolverError("test")):
            self.assertRaises(SolverError, fit_snapshot, self.input, self.locked, 0)
        self.assertFalse((self.locked/"locked.json").exists())
        self.assertEqual(read(self.locked/"failure.json")["status"], "solver_error")

    def test_lock_before_dev(self):
        self.locked.mkdir()
        save(self.locked/"locked.json", dict(locked=True, stages=[]))
        args = SimpleNamespace(p1c=self.input, locked=self.locked)
        with patch("utils.cer_four_eval.protocol", return_value=TASKS), \
                patch("utils.cer_four_eval.dev_batches") as dev:
            self.assertRaises(ValueError, evaluate_locked_heads, args)
            dev.assert_not_called()

    def test_end_to_end_synthetic(self):
        self.locked.mkdir()
        stages, batches = [], []
        s = previous = None
        for t, (x, ids, y, scores, pred) in enumerate(self.data):
            folder = self.locked/f"T{t}"
            s = load_train_snapshot(self.input, t, TASKS[t], s)
            names = {c: f"class{c}" for c in s.stats.classes}
            train = fit_stage(s, names, folder, max_swaps=2)
            self.assertIsNone(train["dev_pass"])
            previous = transition(folder, s, previous)
            stages.append(dict(t=t, classes=s.stats.classes, sha256=digest(folder/"heads.npz")))
            with np.load(folder/"heads.npz") as f:
                np.testing.assert_array_equal(f["R00_ids"], f["R01_ids"])
                np.testing.assert_array_equal(f["R10_ids"], f["R11_ids"])
                np.testing.assert_array_equal(f["R00_ids"], s.base.support)
                if not t:
                    for arm in ARMS:
                        np.testing.assert_array_equal(f["R00_w"], f[arm+"_w"])
                        np.testing.assert_array_equal(f["R00_b"], f[arm+"_b"])
                else:
                    self.assertTrue(read(folder/"transition.json")["R11"]["drift"] >= 0)
                    self.assertTrue((folder/"edges.npz").exists())
            batches.append((x, ids, y))
            np.savez(self.input/f"T{t}"/"step_200"/"predictions.npz",
                     sample_id=ids, true_class=y, pred_class=pred, scores=scores)
        save(self.locked/"locked.json", dict(locked=True, stages=stages))
        args = SimpleNamespace(p1c=self.input, locked=self.locked, output=self.root/"reports",
                               data_root=self.root/"synthetic")
        with patch("utils.cer_four_eval.protocol", return_value=TASKS), \
                patch("utils.cer_four_eval.dev_batches", return_value=batches):
            out = evaluate_locked_heads(args)
        self.assertIn("interaction", out["effects"]["A_avg"])
        self.assertIn("A_inc_birth", out["outputs"]["R11"])
        self.assertIsNone(out["semantic_review"])
        for t in (1, 2):
            pairs = read(args.output/f"T{t}"/"paired.json")
            for pair in pairs.values():
                fixed = pair["fixed_birth"]
                self.assertEqual(fixed["birth_error_net"]+fixed["birth_correct_net"], pair["old"]["net"])
                self.assertEqual(fixed["birth_error_n"]+fixed["birth_correct_n"], pair["old"]["n"])
            self.assertEqual(pairs["R10-R00"]["new_rescued_outside_bound"], 0)
        for arm in ARMS[1:]:
            self.assertEqual(out["final_history"][arm]["paired_vs_R00"], pairs[arm+"-R00"]["fixed_birth"])
        self.assertGreaterEqual(out["new_reachable_R10"], out["new_net_R10"])
        for arm in ARMS:
            record = read(args.output/"T2"/"reports.json")[arm]
            h = record["history"]
            self.assertAlmostEqual(h["A_birth"]-h["F_fixed"]-h["L_long"], record["old"]["accuracy"])
            self.assertEqual(record["errors"]["OO"] + record["errors"]["ON"],
                             record["old"]["n"]-record["old"]["correct"])
            self.assertTrue((args.output/"T2"/f"{arm}_interventions.json").exists())
        (self.locked/"T2"/"heads.npz").write_bytes(b"changed")
        self.assertRaises(ValueError, verify_locked, self.locked, TASKS)


class EvaluationTests(unittest.TestCase):
    def test_effects_and_reference_errors(self):
        out = contrasts(dict(R00=6, R10=8, R01=5, R11=10))
        self.assertEqual(out["interaction"], 3)
        self.assertEqual(out["joint_rebuilt"], 2)
        self.assertEqual(out["overall"], 4)
        birth = np.array([True, False, True, False])
        now = np.array([False, True, True, True])
        h = history(birth, now, now, 75., ~birth, now)
        self.assertEqual(h["A_inc_birth"], 0.)
        self.assertEqual(h["own"]["recovery_rate"], 100.)
        self.assertEqual(h["own"]["damaged"], 1)
        self.assertEqual(h["reference"]["recovered"], 0)
        self.assertEqual(h["F_fixed"], -25.)

    def test_reachable_counts_all_blockers(self):
        scores = np.array([[3., 0., 2.], [3., 2., 2.], [2., 3., 1.]])
        c = np.arange(3)
        r, _ = cer_metrics.predictions(c, np.array([2, 2, 0]), c, scores, 2)
        np.testing.assert_array_equal(reachable(r, scores, c, np.array([1, 0, 0], bool)),
                                      [True, False, True])

    def test_birth_partition_separates_repair_from_retention(self):
        # First two were birth errors. R00 already repaired one at final time.
        origin = np.array([False, False, True, True, True, True])
        base = np.array([True, False, False, False, True, True])
        retention_only = np.array([True, False, True, True, True, True])
        repair_only = np.array([True, True, False, False, True, True])
        repair_offset = np.array([True, True, False, False, False, True])

        def report(final):
            rate = 100*final.mean()
            return dict(accuracy=rate, old=dict(accuracy=rate, correct=int(final.sum()),
                                               n=len(final), within=rate, gap=0.),
                        new=dict(accuracy=80., correct=400, n=500, within=80., gap=0.),
                        errors=dict(OO=int((~final).sum()), ON=0, NO=100, NN=0),
                        history=history(origin, final, final, rate, ~origin, origin))

        def record(correct):
            return dict(sample_id=np.arange(len(correct)), true_class=np.zeros(len(correct)),
                        pred_class=(~correct).astype(int))
        finals = dict(zip(ARMS, (base, retention_only, repair_only, repair_offset)))
        rows = {arm: report(final) for arm, final in finals.items()}
        for arm in ARMS[1:]:
            pair = {key: cer_metrics.paired(record(base[mask]), record(finals[arm][mask]))
                    for key, mask in (("birth_error", ~origin), ("birth_correct", origin),
                                      ("old", np.ones_like(origin)))}
            rows[arm]["history"]["paired_vs_R00"] = birth_partition(pair, rows["R00"], rows[arm])
        self.assertEqual(rows["R01"]["history"]["reference"]["net"]
                         - rows["R00"]["history"]["reference"]["net"], 2)
        out = summarize([{arm: dict(accuracy=50.) for arm in ARMS}, rows])
        self.assertTrue(out["dev"]["R01"]["old_total_improved"])
        self.assertTrue(out["dev"]["R01"]["retention_improved"])
        self.assertFalse(out["dev"]["R01"]["history"])
        self.assertFalse(out["dev"]["R01"]["old_mechanism"])
        self.assertTrue(out["dev"]["R10"]["old_mechanism"])
        self.assertTrue(out["dev"]["R11"]["history"])
        self.assertFalse(out["dev"]["R11"]["old_total_improved"])
        self.assertEqual(out["final_history"]["R11"]["paired_vs_R00"]["birth_correct_net"], -1)
        pair["birth_correct"]["net"] += 1
        self.assertRaises(ArithmeticError, birth_partition, pair, rows["R00"], rows["R11"])

    def test_empty_birth_stratum_and_own_history(self):
        final = np.array([True, False, True])
        for empty, full, origin in (("birth_error", "birth_correct", np.ones(3, bool)),
                                    ("birth_correct", "birth_error", np.zeros(3, bool))):
            h = history(~final, final, final, 200/3, origin, origin)
            self.assertEqual(h["own"]["recovered"], 2)
            self.assertEqual(h["own"]["damaged"], 1)
            row = dict(history=h, old=dict(correct=2))
            same = dict(n=3, net=0)
            pair = {empty: None, full: same, "old": same}
            fixed = birth_partition(pair, row, row)
            self.assertEqual(fixed[empty+"_n"], 0)
            self.assertEqual(fixed[empty+"_net"], 0)

    def test_stable_dev_ids_and_classes(self):
        seen = {5: (3, True), 2: (7, False)}
        ids = np.array([2, 5, 6])
        old = np.array([True, True, False])
        y = np.array([7, 3, 1])
        check_cohort(ids, y, old, seen)
        for bad, labels in (([4, 5, 6], y), (ids, [3, 7, 1]), ([2, 5, 2], y)):
            self.assertRaises(ValueError, check_cohort, np.array(bad), np.array(labels), old, seen)

    def test_structural_opportunity_ignores_roundoff_and_slot_order(self):
        ids = np.tile(np.arange(32), (3, 1))
        w = np.tile(np.arange(32, dtype=float), (3, 1))
        b = np.ones(3)
        model = dict(R00_ids=ids, R10_ids=ids.copy(), R00_w=w, R10_w=w.copy(),
                     R00_b=b, R10_b=np.nextafter(b, 2.))
        model["R10_ids"][0, 0] = 34
        model["R10_w"][1, 5] = np.nextafter(5., 6.)
        model["R10_ids"][2] = ids[2, ::-1]
        model["R10_w"][2] = w[2, ::-1]
        changed = support_changes(model)
        np.testing.assert_array_equal(changed, [True, False, False])
        labels = np.array([8, 2, 5])
        scores = np.array([[2., 1., 1.], [2., 0., 1.], [0., 0., 1.]])
        rec, _ = cer_metrics.predictions(np.arange(3), [5, 5, 5], labels, scores, 2)
        # Equal score for class 2 still blocks 5. The correct third sample is ineligible.
        np.testing.assert_array_equal(reachable(rec, scores, labels, changed), [False, True, False])
        model["R10_w"][1, 5] += .01
        self.assertRaises(AssertionError, support_changes, model)

    def test_reachable_ties_use_original_label(self):
        labels = np.array([8, 2, 5])
        scores = np.array([[1., 1., 1.], [1., 1., 1.], [2., 2., 1.]])
        rec, _ = cer_metrics.predictions(np.arange(3), [5, 8, 5], labels, scores, 2)
        np.testing.assert_array_equal(reachable(rec, scores, labels, np.array([False, True, False])),
                                      [True, False, False])
        np.testing.assert_array_equal(reachable(rec, scores, labels, np.array([False, False, True])),
                                      [True, False, True])

    def test_new_threshold_requires_both_strict_rate_and_net_gain(self):
        self.assertEqual(new_requirement(5000, 3826), 3866)
        self.assertEqual(new_requirement(5000, 3800), 3866)
        self.assertEqual(new_requirement(5000, 3850), 3890)

    def test_same_concept_two_sides(self):
        c = np.arange(4)
        z = np.array([[1.], [-1.]])
        ids = np.zeros((4, 1), dtype=int)
        w = np.array([[2.], [0.], [-2.], [0.]])
        scores = z @ w.T + np.array([0., 1., 0., 1.])
        rec, _ = cer_metrics.predictions([1, 2], np.array([0, 2]), c, scores, 2)
        wrong = dict(rec, pred_class=np.array([1, 1]))
        out = evidence(scores, z, np.zeros(1), w, ids, np.ones_like(ids, bool),
                       c, 2, rec, wrong, np.array([False, False]))
        self.assertTrue(out["by_id"][0]["dual_evidence"])
        self.assertEqual(out["all_late_global"]["all"]["net"], 2)
