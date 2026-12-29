"""Stage-I FP64 training parity. Run the same checks on CUDA if available."""
import json
import statistics
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from models import cer_joint_train as reference
from models import cer_proxy_torch_train as train
from models.cer_e0 import ConceptPool
from tests import test_cer_proxy_candidates as fixtures
from tests.test_cer_proxy_training import input_case
from utils import cer_proxy_candidates as baseline
from utils import cer_proxy_panel
from utils import cer_proxy_torch_candidates as cand


class Fits(unittest.TestCase):
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def arrays(self, *values):
        return tuple(torch.as_tensor(a, device=self.device,
                        dtype=torch.long if a.dtype.kind in "iu" else torch.float64)
                     if isinstance(a, np.ndarray) else a for a in values)

    def compare(self, a, b, key=""):
        if torch.is_tensor(a):
            self.assertEqual(str(a.device), self.device)
            a = a.detach().cpu().numpy()
        if torch.is_tensor(b):
            b = b.detach().cpu().numpy()
        if isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.compare(a[k], b[k], str(k))
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.compare(x, y, key)
        elif isinstance(a, (float, np.ndarray)):
            # acos near +1 is ill-conditioned. Its output is in degrees.
            tol = 2.e-6 if key.endswith("_deg") else 1.e-10
            np.testing.assert_allclose(a, b, rtol=1.e-9, atol=tol, err_msg=key)
        else:
            self.assertEqual(a, b)

    def test_analytic_ce_and_alignment_match_autograd(self):
        U, W, T, n, x, y, old = self.arrays(*input_case(28))
        k, h = len(W), len(old)
        selector, mass, target = train._inputs(U[None], W[None], T[None], n, x, y, old)
        eye = torch.eye(k, dtype=W.dtype, device=W.device)
        cur, hist, sem, dw, du, ds, logits = train._batch(
            U[None], W[None], x, target, selector, old, eye[:h], mass,
            report=True, aligned=(U == T).all(-1)[None])
        u, w = U.clone().requires_grad_(), W.clone().requires_grad_()
        z = x @ u.T
        scores = z @ w.T
        # Deliberately sum per-class CE independently of the optimized selector.
        current = torch.stack([F.cross_entropy(scores[y == j], y[y == j]) for j in range(h, k)]).mean()
        history = F.cross_entropy(old @ u.T @ w.T, torch.arange(h, device=x.device))
        semantic = -F.cosine_similarity(z**3, (x @ T.T)**3, dim=0, eps=1.e-20).mean()
        scalar = ((k-h)*current + h*history)/k + semantic + .5*train.L2*w.square().sum()
        gu, gw = torch.autograd.grad(scalar, (u, w))
        self.compare((cur[0], hist[0], sem[0], logits[0]), (current, history, semantic, scores))
        self.compare((dw[0], du[0] + ds[0]), (gw, gu))

    def test_coordinate_threshold_and_optimizer_state(self):
        threshold = reference.L1
        w = np.array([0., 0., .2, -.4])
        v, = self.arrays(w)
        ref, opt = reference._Adam(w), train._Adam(v)
        for g in (np.array([threshold-1.e-12, -threshold-1.e-12, .82, -.07]),
                  np.array([.008, .004, -.2, .41])):
            w = ref.step(w, g, .001, sparse=True)
            v = opt.step(v, self.arrays(g)[0], .001, sparse=True)
            self.compare((v, opt.m, opt.v), (w, ref.m, ref.v))
            self.compare(v == 0, w == 0)
            if opt.n == 1:
                self.assertEqual(w[0], 0.)
                self.assertGreater(w[1], 0.)

    def test_exact_text_fixed_point_and_genuine_small_updates(self):
        rng = np.random.default_rng(129)
        # All current responses are nonzero but much smaller than L1, so
        # zero connections have no reason to open during these updates.
        u = rng.normal(size=(12, 9))
        u[:, -1] = 0.
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        x = 1.e-5*rng.normal(size=(85, 9))
        x[:, -1] = 1.
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        U, X, Y = self.arrays(u, x, np.arange(len(x)) % 2)
        W = U.new_zeros((2, len(U)))
        frozen, head, report = train.fit_block(U, W, U, 0, X, Y, X[:0], 8, 9)[8]
        self.assertTrue(torch.equal(frozen, U))
        self.assertTrue(torch.equal(head, W))
        self.assertEqual(report["semantic_grad"], 0.)
        self.assertEqual(report["projected_u"], 0.)
        # Equality must not suppress a real CE gradient, an almost-aligned
        # semantic gradient, or an Adam moment retained from an earlier step.
        W[0, 0] = 1.e-11
        moved = train.fit_block(U, W, U, 0, X, Y, X[:0], 1, 9, fixed=True)[1][0]
        self.assertFalse(torch.equal(moved[0], U[0]))
        self.assertTrue(torch.equal(moved[1:], U[1:]))
        near = U.clone()
        near[0, -1] = 1.e-12
        self.assertGreater(train.diagnostics(near, W, U, 0, X, Y, X[:0])["semantic_grad"], 0.)
        opt = train._Adam(U)
        opt.m[0, -1] = 1.e-9
        opt.v[0, -1] = 1.e-16
        step = opt.step(U, torch.zeros_like(U), .001, sparse=False, aligned=(U == U).all(-1))
        self.assertNotEqual(float(step[0, -1]), 0.)

    def test_joint_steps_schedules_and_diagnostic_parity(self):
        raw = input_case(75)
        args = self.arrays(*raw)
        for fixed, end, points in ((False, 20, (0, 1, 5)), (True, 60, (30, 31, 51))):
            expected = reference.fit_block(*raw, end, 10, fixed=fixed, checkpoints=points)
            observed = train.fit_block(*args, end, 10, fixed=fixed, checkpoints=points)
            self.compare(observed, expected)
            for u, w, record in observed.values():
                self.assertEqual(u.dtype, torch.float64)
                self.assertEqual(w.dtype, torch.float64)
                json.dumps(record, allow_nan=False)
        self.compare(args, raw)

    def test_t0_no_history_full_class_threshold_and_invalid_inputs(self):
        U, W, T, n, x, y, old = input_case(53)
        args = (U, np.zeros_like(W[2:]), T, 0, x, y-2, old[:0])
        self.compare(train.fit_block(*self.arrays(*args), 5, 13),
                     reference.fit_block(*args, 5, 13))
        self.compare(train.l1_scale_audit(self.device), reference.l1_scale_audit())
        u, w, t, n, x, y, old = self.arrays(U, W, T, n, x, y, old)
        for bad in (y-1, y+1, y.double()):
            with self.assertRaises(ValueError):
                train.fit_block(u, w, t, n, x, bad, old, 2, 1)
        with self.assertRaises(ValueError):
            train.fit_block(u, w.float(), t, n, x, y, old, 2, 1)
        with self.assertRaises(ValueError):
            train.fit_block(u, w, t, n, x*torch.nan, y, old, 2, 1)
        # Orthogonal unit axes make alignment undefined even during warm-up.
        x = torch.zeros_like(x)
        x[:, 0] = 1.
        t = torch.zeros_like(t)
        t[:, 1] = 1.
        with self.assertRaises((ValueError, FloatingPointError)):
            train.fit_block(u, w, t, n, x, y, old, 1, 1)

    def fixture(self):
        case = fixtures.CandidateTests()
        case.setUp()
        pool = ConceptPool()
        terms = [(c, f"kind-{c}", f"texture {c*18+j}") for c in range(4) for j in range(18)]
        text, = self.arrays(case.text)
        cand.add_words(pool, 0, terms[:36], text[:36])
        cand.add_words(pool, 1, terms[36:], text[36:])
        self.assertEqual(pool.records, case.pool.records)
        self.compare(pool.axes, case.pool.axes)
        return case, pool, self.arrays(case.u, case.w_fit, case.x, case.y, case.old)

    def test_proposals_panel_inheritance_and_tie_guard(self):
        c, pool, (u, w, x, y, old) = self.fixture()
        prev_u, prev_w = self.arrays(c.previous["U"], c.previous["W"])
        previous = dict(c.previous, U=prev_u, W=prev_w)
        self.compare(cand.extend(pool, c.allowed, x, y, old, previous), (c.u, c.w, c.ids))
        specs = cand.propose_common(u, w, c.ids, pool, c.allowed, 20, x, y, 2, 301)
        self.compare(specs, c.specs())
        report = cand.panel(u, w, c.ids, pool, c.allowed, x, y, 2, 1, specs)
        self.compare(report, cer_proxy_panel.panel(
            c.u, c.w_fit, c.ids, c.pool, c.allowed, c.x, c.y, 2, 1, c.specs()))
        json.dumps((specs, report), allow_nan=False)
        for labels in ([91, 44, 83, 3], [1, 44, 83, 3]):
            zeros = torch.zeros_like(w)
            self.compare(cand.current_guard(u, zeros, x, y, labels, 2),
                         baseline.current_guard(c.u, np.zeros_like(c.w_fit), c.x, c.y, labels, 2))
            self.compare(cand.predict(u, zeros, x, labels), np.full(len(x), min(labels)))

    def test_rank_deficient_rewire_and_rank_quantiles(self):
        u = np.vstack([np.eye(5), np.eye(5)[:1]])
        w = np.arange(12, dtype=float).reshape(2, 6)
        axes, head = self.arrays(u, w)
        for j in (0, 1):
            self.compare(cand.rewire(axes, head, j), baseline.rewire(u, w, j))
        for a in (u, u.T, u[:-2]):
            self.compare(cand.rank_audit(self.arrays(a)[0]), baseline.rank_audit(a))

    def test_response_std_across_widths_and_offsets(self):
        rng = np.random.default_rng(777)
        for data in (rng.normal(size=67), np.full(67, .1),
                     .5 + np.spacing(.5) * (np.arange(67) % 7), np.array([.3])):
            # Scalar reference on the same binary inputs, independent of torch reductions.
            expected = statistics.pstdev(data.tolist())
            for width in (1, 2, 3, 4, 8):
                with self.subTest(width=width, std=expected):
                    matrix = rng.normal(size=(len(data), width))
                    matrix[:, -1] = data
                    response, = self.arrays(matrix)
                    std = cand._response_std(response)
                    self.assertEqual(std.device, response.device)
                    self.assertEqual(std.dtype, torch.float64)
                    self.assertEqual(std.shape, (width,))
                    np.testing.assert_allclose(std[-1].item(), expected, rtol=5.e-14, atol=0.)

    def test_refit_parameters_and_responses_across_chunks(self):
        c, pool, (u, w, x, y, old) = self.fixture()
        specs = c.specs()
        diagnose = cand._columns

        def run(actions, chunk):
            responses = {}

            def capture(axes, head, first, target, trials, samples, n_old):
                # Observe the actual packed GEMM output before either reduction.
                with patch.object(cand, "_response_std", wraps=cand._response_std) as measure:
                    columns = diagnose(axes, head, first, target, trials, samples, n_old)
                if columns:
                    measure.assert_called_once()
                    raw = measure.call_args.args[0]
                    self.assertEqual(raw.shape, (len(x), len(columns)))
                    for i, vector in zip(columns, raw.T):
                        responses.setdefault(trials[i]["key"], []).append(vector)
                return columns

            with patch.object(cand, "_columns", capture):
                path = list(cand.refit_many(u, w, c.ids, pool.axes, actions, 20,
                                            x, y, old, 777, True, chunk))
            result = {}
            for spec, epoch, axes, head, ids, report in path:
                key = spec["key"], epoch
                self.assertNotIn(key, result)
                vector = None
                if spec["kind"] in ("reset", "swap"):
                    vector = responses[key[0]].pop(0)
                    ref = statistics.pstdev(vector.tolist())
                    np.testing.assert_allclose(report["column"]["response_std"], ref,
                                               rtol=5.e-14, atol=0., err_msg=str(key))
                result[key] = axes, head, vector, ids, report
            self.assertEqual(len(result), 20)
            self.assertTrue(all(not pending for pending in responses.values()))
            return result

        single = run(specs, 1)
        for chunk, reverse in ((4, False), (8, False), (4, True)):
            with self.subTest(chunk=chunk, reverse=reverse):
                actions = specs[::-1] if reverse else specs
                packed = run(actions, chunk)
                self.assertEqual(single.keys(), packed.keys())
                differences = []
                for key, record in packed.items():
                    with self.subTest(candidate=key):
                        self.compare(record, single[key])
                        axes, head, vector, _, report = record
                        ref_u, ref_w, ref_vector, _, ref_report = single[key]
                        if vector is not None:
                            delta = report["column"]["response_std"] - ref_report["column"]["response_std"]
                            differences.append(((axes-ref_u).abs().max().item(),
                                                (head-ref_w).abs().max().item(),
                                                (vector-ref_vector).abs().max().item(), abs(delta)))
                self.assertEqual(len(differences), 15)
                maxima = np.max(differences, axis=0).tolist()
                print(f"{self.device} chunk={chunk} reverse={reverse} vs single "
                      f"max |dU,dW,dResponse,dStd| = {maxima}")

    def test_paired_refits_independent_of_chunk_and_other_candidates(self):
        c, pool, (u, w, x, y, old) = self.fixture()
        specs = c.specs()
        def run(actions, chunk, extended):
            return list(cand.refit_many(u, w, c.ids, pool.axes, actions, 20, x, y, old, 777, extended, chunk))
        observed = run(specs, 4, True)
        expected = [(s, *item) for s in specs for item in baseline.refit_equal(
            c.u, c.w_fit, c.ids, c.pool.axes, s, 20, c.x, c.y, c.old, 777, s["position"] in (None, 0))]
        self.assertEqual(len(observed), 20)
        for spec, _, _, _, _, metrics in observed:
            if spec["kind"] in ("swap", "reset"):
                col = metrics["column"]
                self.assertLessEqual(col["active_steps"], metrics["head_steps"])
                if col["first_active"] or col["old_active"] or col["new_active"]:
                    self.assertGreater(col["active_steps"], 0)
        # Check the diagnostic against all post-proximal states, including
        # updates that are absent from the saved 1/5/20 epoch endpoints.
        steps = []
        update = train._Adam.step
        trial = next(s for s in specs if s["kind"] == "swap" and s["position"] == 0)

        def observe(opt, param, grad, rate, **kwargs):
            value = update(opt, param, grad, rate, **kwargs)
            if kwargs["sparse"]:
                steps.append((value[0, :, trial["slot"]] != 0).any())
            return value

        with patch.object(train._Adam, "step", observe):
            single = run([trial], 1, True)
        for *_, metrics in single:
            self.assertEqual(metrics["column"]["active_steps"],
                             int(torch.stack(steps[:metrics["head_steps"]]).sum()))
        # Retain the independent NumPy comparison on every original field.
        without_counts = []
        for *prefix, metrics in observed:
            column = {k: v for k, v in metrics["column"].items() if k != "active_steps"}
            without_counts.append((*prefix, dict(metrics, column=column)))
        self.compare(without_counts, expected)
        # Remove unrelated branches and reverse the trial order.
        subset = list(reversed(specs[1::2]))
        singles = run(subset, 1, False)
        self.compare(singles, [next(r for r in observed if r[0] == s and r[1] == 5) for s in subset])
        self.compare((u, w), (c.u, c.w_fit))
        with self.assertRaises(ValueError):
            run([dict(specs[1], slot=0)], 1, False)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CUDAFits(Fits):
    device = "cuda:0"
