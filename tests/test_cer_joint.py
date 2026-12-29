import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from cer_synthetic import fixture
from utils.cer_competition import (build_graph, exchange_support, margins,
                                   semantic_audit, slopes)
from utils.cer_joint import (Coordinates, SolverError, direct_margins, direction_diagnostics,
                             choose_candidate, drift, edge_summary, strict_trigger,
                             line_search, noise_budget, overall, project_ball, risk,
                             segment_minimum, solve_direction, solve_joint, straight_limit)
from utils.cer_snapshot import refit


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.names = fixture()
        cls.h = cls.s.base
        cls.g = build_graph(cls.s)
        cls.b = noise_budget(cls.s, cls.g)
        cls.coords = Coordinates(cls.s, cls.h)

    def test_signed_and_zero_margin_derivatives(self):
        a = self.h.weight @ self.s.axes
        m, std, _ = margins(self.s.stats, a, self.h.bias, self.g.metric)
        p = np.random.RandomState(7).randn(self.coords.initial.size)
        p /= np.linalg.norm(p)
        for value in (-2., 0., 1.):
            bias = self.h.bias.copy()
            bias[0] += (value-m[0, 1])*std[0, 1]
            head = replace(self.h, bias=bias)
            point, sig, _ = margins(self.s.stats, a, bias, self.g.metric)
            self.assertAlmostEqual(point[0, 1], value)
            # Isolate that specific signed edge in group zero.
            weights = self.g.weights.copy()
            weights[0] = 0.
            weights[0, 0, 1] = 1.
            graph = replace(self.g, weights=weights)
            _, white = self.coords.gradients(head, graph, point, sig)

            def phi(h):
                shifted = self.coords.decode(h*p)
                shifted = replace(shifted, bias=shifted.bias + bias-self.h.bias)
                return graph.groups(direct_margins(self.s, graph, shifted))
            num = (phi(1e-6)-phi(-1e-6))/2e-6
            np.testing.assert_allclose(white @ p, num, rtol=1e-6, atol=1e-8)

    def test_noise_calibration(self):
        c = len(self.h.classes)
        counts = self.s.stats.counts
        v = self.s.stats.within / np.mean(1-1/counts)
        expected = 0.
        for i, ids in enumerate(self.h.support):
            e = self.s.axes[list(ids)]
            h = e @ self.s.stats.covariance @ e.T + np.eye(32)*self.s.penalties[i]
            gamma = sum(((i == j)-1/c)**2/n for j, n in enumerate(counts))/c**2
            expected += np.trace(np.linalg.solve(h, gamma*e @ v @ e.T))
        self.assertAlmostEqual(self.b, expected, places=12)

    def test_whitening_and_excess_risk(self):
        x = np.random.RandomState(77).randn(self.coords.initial.size)*.002
        test = self.coords.decode(x)
        delta = self.coords.pack(test) - self.coords.initial
        ex = 0.
        for i, ids in enumerate(self.h.support):
            e = self.s.axes[list(ids)]
            dw = delta[i, :-1]
            ex += (np.linalg.norm(dw)**2*self.s.penalties[i] + delta[i, -1]**2
                   + dw @ e @ self.s.stats.covariance @ e.T @ dw)
        amount = risk(self.s, test) - risk(self.s, self.h)
        self.assertAlmostEqual(ex, amount, places=12)
        self.assertAlmostEqual(amount + drift(self.s, self.h, test), x @ x, places=12)
        np.testing.assert_allclose(self.coords.decode(np.zeros_like(x)).bias, self.h.bias, atol=1e-14)

    def test_cross_support_and_history(self):
        s = self.s
        ids, _ = exchange_support(s, self.g, semantic_audit(s, self.names))
        h10 = refit(s.stats, s.axes, ids, s.penalties)
        h11, _, _ = solve_joint(s, h10, self.g, self.b, 2)
        with self.assertRaises(ValueError):
            self.coords.pack(h10)
        metrics, _ = overall(s, self.g, dict(R00=self.h, R01=self.h, R10=h10, R11=h11))

        def params(h):
            return np.c_[h.weight @ s.axes, h.bias][:s.n_old]
        u = params(h10)-params(self.h)
        v = params(h11)-params(h10)
        self.assertAlmostEqual(metrics["R11-R00"]["drift_cross"], 2*np.trace(u@s.old.augmented@v.T))
        self.assertAlmostEqual(metrics["R11-R00"]["drift"], np.trace((u+v)@s.old.augmented@(u+v).T))
        self.assertGreater(abs(metrics["R11-R00"]["drift_cross"]), 1e-12)

    def test_global_failure_is_not_local_failure(self):
        head = replace(self.h, bias=self.h.bias+np.eye(len(self.h.classes))[0]*3)
        checks, _ = overall(self.s, self.g, dict(R00=self.h, R01=self.h, R10=head, R11=head))
        self.assertTrue(checks["R11-R10"]["passed"])
        self.assertFalse(checks["R11-R00"]["passed"])
        self.assertGreater(checks["R10-R00"]["violations"], 0)

    def test_unselected_edge(self):
        ref = direct_margins(self.s, self.g, self.h)
        i, j = self.s.n_old, self.g.rivals[self.s.n_old][-1]
        trial = ref.copy()
        self.assertFalse(self.g.masks[:, i, j].any())
        trial[i, j] = self.g.floors(ref, self.s.stats.counts)[i, j]-.001
        report = edge_summary(self.g, ref, trial, self.s.stats.counts)
        self.assertEqual(report["violations"], 1)
        self.assertAlmostEqual(report["largest_violation"], .001)
        self.assertFalse(report["passed"])
        np.testing.assert_array_equal(report["delta"], 0.)

    def test_direction_against_independent_primal(self):
        rng = np.random.RandomState(111)
        for strict in (False, True):
            for normal in (None, np.eye(7)[0]):
                for _ in range(5):
                    g = rng.randn(4, 7)
                    result = solve_direction(g, normal, strict)
                    rhs = np.array([1., 1., strict, strict])

                    def slack(x):
                        out = np.r_[1-x[:-1] @ x[:-1], g @ x[:-1]-rhs*x[-1]]
                        return out if normal is None else np.r_[out, x[:-1] @ normal]
                    opt = minimize(lambda x: -x[-1], np.zeros(8), method="SLSQP",
                                   constraints={"type": "ineq", "fun": slack},
                                   options={"ftol": 1e-11, "maxiter": 300})
                    self.assertTrue(opt.success, opt.message)
                    self.assertAlmostEqual(result.eta, -opt.fun, places=6)
                    self.assertGreaterEqual(min(slack(np.r_[result.p, result.eta])), -1e-8)
                    self.assertLess(result.residual, 1e-7)

    def test_zero_or_degenerate_guard_gradients(self):
        a, b = np.eye(2)
        z = a*0
        equal = solve_direction(np.array([a, b, z, z]))
        self.assertAlmostEqual(equal.eta, np.sqrt(.5))
        for g in ([a, -a, z, z], [a, a, -a, z], [z]*4):
            self.assertEqual(solve_direction(np.array(g)).eta, 0.)
        self.assertEqual(solve_direction(np.array([a, a, b, z]), strict=True).eta, 0.)

    def test_tangent_on_sphere(self):
        x, tangent = np.eye(2)
        g = np.repeat((x+tangent)[None, :], 4, axis=0)
        for strict in (False, True):
            direction = solve_direction(g, -x, strict)
            np.testing.assert_allclose(direction.p, tangent, atol=1e-12)
            self.assertAlmostEqual(direction.eta, 1.)
        self.assertEqual(straight_limit(x, tangent, 1.), 0.)
        self.assertAlmostEqual(straight_limit(x, -x, 1.), 2.)
        self.assertAlmostEqual(straight_limit(x*.9, x, 1.), .1)
        moved = project_ball(x, tangent*.5, 1.)
        self.assertGreater((moved-x) @ g[0], 0.)
        self.assertAlmostEqual(moved @ moved, 1.)
        self.assertRaises(ArithmeticError, project_ball, x, tangent*np.nan, 1.)

    def test_ablation_retains_boundary_and_other_protection(self):
        x, y, z, tangent = np.eye(4)
        target = x+2*y+3*z+4*tangent
        g = np.array([target, target, -y, -z])
        main = solve_direction(g, -x)
        diag = direction_diagnostics(g, -x, main.eta)
        np.testing.assert_allclose(main.p, tangent, atol=1e-12)
        self.assertAlmostEqual(main.eta, 4.)
        self.assertTrue((main.dual[2:] > 0).all())
        self.assertAlmostEqual(diag["eta_without_ON"], np.sqrt(20))
        self.assertAlmostEqual(diag["eta_without_NN"], 5.)
        self.assertAlmostEqual(diag["eta_targets_only"], np.sqrt(29))
        self.assertAlmostEqual(diag["eta_without_boundary"], np.sqrt(17))
        self.assertAlmostEqual(diag["eta_targets_unconstrained"], np.sqrt(30))

    def test_boundary_alone_blocks_target(self):
        x, y = np.eye(2)
        g = np.array([x, x, y, y])
        main = solve_direction(g, -x)
        self.assertEqual(main.eta, 0.)
        diag = direction_diagnostics(g, -x, main.eta)
        for key in ("eta_targets_only", "eta_without_ON", "eta_without_NN"):
            self.assertEqual(diag[key], 0.)
        self.assertAlmostEqual(diag["eta_without_boundary"], 1.)

    def test_joint_conflict_and_interior(self):
        x, y, z = np.eye(3)
        g = np.array([x+y, x+y, -y, z])
        main = solve_direction(g, -x)
        self.assertEqual(main.eta, 0.)
        diag = direction_diagnostics(g, -x, main.eta)
        self.assertAlmostEqual(diag["eta_without_boundary"], 1.)
        self.assertAlmostEqual(diag["eta_without_ON"], 1.)
        self.assertAlmostEqual(diag["eta_without_NN"], 0.)
        inside = solve_direction(g)
        diag = direction_diagnostics(g, None, inside.eta)
        self.assertAlmostEqual(diag["eta_without_boundary"], inside.eta)
        self.assertAlmostEqual(diag["eta_targets_only"], np.sqrt(2))
        self.assertEqual(diag["eta_targets_only"], diag["eta_targets_unconstrained"])

    def test_real_boundary_iteration_diagnostics(self):
        budget = self.b*1e-10
        _, first, log = solve_joint(self.s, self.h, self.g, budget)
        self.assertTrue(log["iterations"][0]["accepted"]["budget_active"])
        turn = log["iterations"][1]
        self.assertTrue(turn["boundary"])
        x = log["iterations"][0]["accepted"]["delta_x"]
        normal = -x/np.linalg.norm(x)
        m, sig, _ = margins(self.s.stats, slopes(first, self.s.axes), first.bias, self.g.metric)
        _, g = self.coords.gradients(first, self.g, m, sig)
        self.assertAlmostEqual(turn["eta_without_boundary"], solve_direction(g).eta)
        for label, row in (("eta_without_ON", 2), ("eta_without_NN", 3)):
            ablated = g.copy()
            ablated[row] = 0.
            self.assertAlmostEqual(turn[label], solve_direction(ablated, normal).eta)

    def test_recorded_guard_tolerances_and_rejections(self):
        _, _, log = solve_joint(self.s, self.h, self.g, self.b)
        before = log["initial"]
        for turn in log["iterations"]:
            step = turn["accepted"]
            lower = np.maximum(before[2:], log["initial"][2:])
            tol = step["protection_tol"]
            np.testing.assert_allclose(tol, 1e-10+1e-8*abs(lower))
            self.assertTrue((step["protection_slack"] >= -tol-1e-14).all())
            self.assertEqual(step["protection_needs_tol"],
                             [k for k, s in zip(("ON", "NN"), step["protection_slack"]) if s < 0])
            for rejected in turn["attempts"][turn["selected_attempt"]]["rejected"]:
                if "protection" in rejected["failures"]:
                    actual = before[2:]+rejected["actual"][2:]
                    self.assertEqual(rejected["failed_protections"],
                                     [k for k, b in zip(("ON", "NN"), actual < lower-tol) if b])
            before = before+step["actual"]

    def test_segment_crossing(self):
        eye = np.eye(3)
        self.assertEqual(segment_minimum(eye, -eye, eye), 0.)
        self.assertEqual(segment_minimum(eye, 2*eye, eye), 2.)

    def test_multistep_and_frozen_budget(self):
        final, first, log = solve_joint(self.s, self.h, self.g, self.b)
        single, _, _ = solve_joint(self.s, self.h, self.g, self.b, 1)
        np.testing.assert_array_equal(first.weight, single.weight)
        np.testing.assert_array_equal(first.bias, single.bias)
        self.assertEqual(log["stop"], "update_cap")
        self.assertEqual(log["accepted"], 4)
        x = np.zeros(self.coords.initial.size)
        for turn in log["iterations"]:
            a = turn["accepted"]
            x += a["delta_x"]
            self.assertAlmostEqual(a["used"], x @ x)
            self.assertAlmostEqual(a["risk_change"]+a["drift"], x @ x)
            self.assertLessEqual(x @ x, self.b*(1+1e-8))
            self.assertTrue((a["actual"][:2] >= a["minimum_required"]).all())
            self.assertTrue(a["passed"])
            self.assertGreater(a["minimum_slack"], -1e-7)
        np.testing.assert_allclose(self.coords.decode(x).weight, final.weight, atol=1e-12)
        _, _, extended = solve_joint(self.s, self.h, self.g, self.b, 8)
        self.assertGreater(extended["accepted"], 4)

    def test_first_step_noniterative(self):
        m, sig, _ = margins(self.s.stats, slopes(self.h, self.s.axes), self.h.bias, self.g.metric)
        _, g = self.coords.gradients(self.h, self.g, m, sig)
        p = solve_direction(g)
        final, _, log = solve_joint(self.s, self.h, self.g, self.b, 1, strategy="A")
        step = log["iterations"][0]["accepted"]
        radius = self.b**.5 * .5**step["backtracks"]
        expected = self.coords.initial + np.stack([np.linalg.solve(c.T, r) for c, r in
                   zip(self.coords.chol, (radius*p.p).reshape(self.coords.initial.shape))])
        np.testing.assert_allclose(self.coords.pack(final), expected, atol=1e-12)
        np.testing.assert_allclose(step["predicted"], step["projected_prediction"], atol=1e-12)

    def test_exhaustion_and_recovery(self):
        # A deliberately unreachable floor exercises all 24 failed trials.
        m, sig, _ = margins(self.s.stats, slopes(self.h, self.s.axes), self.h.bias, self.g.metric)
        _, g = self.coords.gradients(self.h, self.g, m, sig)
        result, rejected = line_search(self.coords, self.g, np.zeros(g.shape[1]), self.h, m, m,
                                       m+100., self.b, solve_direction(g))
        self.assertIsNone(result)
        self.assertEqual(len(rejected), 24)
        self.assertAlmostEqual(rejected[-1]["alpha"]/rejected[0]["alpha"], .5**23)
        with patch("utils.cer_joint.line_search", return_value=(None, [{"alpha": self.b**.5, "failures": ["protection"]}])):
            head, first, log = solve_joint(self.s, self.h, self.g, self.b)
            self.assertIs(head, self.h)
            self.assertIsNone(first)
            self.assertEqual(log["stop"], "protection_blocked")
            self.assertTrue(log["iterations"][0]["attempts"][1]["strict"])
        with patch("utils.cer_joint.line_search", side_effect=[
                (None, [{"alpha": self.b**.5, "failures": ["protection"]}]), (None, [{"alpha": self.b**.5, "failures": ["variance"]}])]):
            _, _, log = solve_joint(self.s, self.h, self.g, self.b)
            self.assertEqual(log["stop"], "numerical_degeneracy")

    def test_strict_recovery_can_be_accepted(self):
        def reject_first(*args):
            if calls:
                return line_search(*args)
            calls.append(True)
            return None, [{"alpha": self.b**.5, "failures": ["protection"]}]
        calls = []
        with patch("utils.cer_joint.line_search", side_effect=reject_first):
            _, first, log = solve_joint(self.s, self.h, self.g, self.b, 1)
        self.assertIsNotNone(first)
        self.assertEqual(log["stop"], "update_cap")
        self.assertTrue(log["iterations"][0]["attempts"][1]["strict"])
        self.assertEqual(log["recovery_steps"], 1)
        self.assertEqual(log["iterations"][0]["selected_attempt"], 1)
        self.assertTrue((log["iterations"][0]["accepted"]["actual"] > 0).all())

    def test_zero_budget_and_zero_direction(self):
        _, _, report = solve_joint(self.s, self.h, self.g, 0.)
        self.assertEqual(report["stop"], "budget_limit")
        zeros = np.zeros((4, *self.coords.initial.shape))
        with patch.object(Coordinates, "gradients", return_value=(zeros, zeros.reshape(4, -1))):
            _, _, report = solve_joint(self.s, self.h, self.g, self.b)
            self.assertEqual(report["stop"], "no_common_direction")
            self.assertFalse(report["local_pass"])
            self.assertTrue(report["local_safe"])

    def test_actual_candidate_order_and_ties(self):
        def attempt(a, b, eta=1., feasible=True):
            return dict(feasible=feasible, eta=eta, candidate=dict(actual=[a, b, 0., 0.]))
        self.assertEqual(choose_candidate([attempt(.4, .1, 20.), attempt(.2, .2)]), 1)
        self.assertEqual(choose_candidate([attempt(.1, .4), attempt(.4, .1)]), 0)
        self.assertEqual(choose_candidate([attempt(.1, .4), attempt(.4, np.nextafter(.1, 1.))]), 1)
        self.assertEqual(choose_candidate([attempt(.1, .4), attempt(1., 1., feasible=False)]), 0)
        self.assertIsNone(choose_candidate([dict(feasible=False)]))

    def test_policy_triggers(self):
        ordinary = dict(feasible=True, candidate=dict(protection_needs_tol=[]))
        self.assertIsNone(strict_trigger("B", ordinary))
        self.assertEqual(strict_trigger("C", ordinary), "always")
        for k in ("ON", "NN"):
            ordinary["candidate"]["protection_needs_tol"] = [k]
            self.assertEqual(strict_trigger("B", ordinary), "tolerance")
            self.assertIsNone(strict_trigger("A", ordinary))
        failed = dict(feasible=False, eta=1., derivatives=[1., 1., 0., .1],
                      rejected=[dict(failures=["protection"])])
        for strategy in ("A", "B"):
            self.assertEqual(strict_trigger(strategy, failed), "recovery")
        failed["rejected"][0]["failures"] = ["edge_floor"]
        self.assertIsNone(strict_trigger("B", failed))

    def test_each_policy_advances_its_own_state(self):
        for policy in "ABC":
            final, first, log = solve_joint(self.s, self.h, self.g, self.b, 4, policy)
            single, _, _ = solve_joint(self.s, self.h, self.g, self.b, 1, policy)
            np.testing.assert_array_equal(first.weight, single.weight)
            self.assertEqual(log["accepted"], 4)
            x = np.zeros(self.coords.initial.size)
            previous = log["initial"]
            for turn in log["iterations"]:
                i = turn["selected_attempt"]
                candidates = turn["attempts"]
                self.assertEqual(len(candidates), 2 if policy == "C" else 1+int(turn["strict_trigger"] is not None))
                self.assertEqual(i, choose_candidate(candidates))
                winner = candidates[i]
                self.assertEqual(turn["selected_direction"], "strict" if winner["strict"] else "ordinary")
                x += turn["accepted"]["delta_x"]
                now = self.g.groups(direct_margins(self.s, self.g, self.coords.decode(x)))
                np.testing.assert_allclose(now-previous, winner["candidate"]["actual"], atol=1e-12)
                self.assertLessEqual(x@x, self.b*(1+1e-8))
                self.assertAlmostEqual(turn["accepted"]["used"], x@x)
                previous = now
            np.testing.assert_allclose(self.coords.decode(x).weight, final.weight, atol=1e-12)
            self.assertEqual(log["strict_steps"]+log["ordinary_steps"], 4)
            self.assertEqual(log["recovery_steps"], 0)

    def test_second_attempt_rejected_does_not_discard_first(self):
        expected, _, _ = solve_joint(self.s, self.h, self.g, self.b, 1, "A")
        def reject_strict(*args):
            if min(args[-1].derivatives[2:]) > 1e-7:
                return None, [{"alpha": self.b**.5, "failures": ["edge_floor"]}]
            return line_search(*args)
        with patch("utils.cer_joint.line_search", side_effect=reject_strict):
            h, _, log = solve_joint(self.s, self.h, self.g, self.b, 1, "C")
        np.testing.assert_array_equal(h.weight, expected.weight)
        self.assertEqual(log["iterations"][0]["selected_attempt"], 0)
        self.assertEqual(log["strict_steps"], 0)
        self.assertEqual(log["recovery_steps"], 0)

    def test_zero_strict_candidate_and_solver_fault(self):
        def no_strict(g, normal=None, strict=False):
            return solve_direction(g*0 if strict else g, normal, strict)
        with patch("utils.cer_joint.solve_direction", side_effect=no_strict):
            h, _, log = solve_joint(self.s, self.h, self.g, self.b, 1, "C")
        self.assertEqual(log["accepted"], 1)
        self.assertEqual(log["iterations"][0]["selected_direction"], "ordinary")
        self.assertFalse(log["iterations"][0]["attempts"][1]["feasible"])
        def faulty(g, normal=None, strict=False):
            if strict:
                raise SolverError("strict KKT")
            return solve_direction(g, normal, strict)
        with patch("utils.cer_joint.solve_direction", side_effect=faulty):
            self.assertRaises(SolverError, solve_joint, self.s, self.h, self.g, self.b, 1, "C")
        self.assertRaises(ValueError, solve_joint, self.s, self.h, self.g, self.b, 4, "unknown")

    def test_both_valid_final_attempt_is_not_the_winner(self):
        snap, _ = fixture(2, 20, 5, 80, 180, 80)
        graph = build_graph(snap)
        _, _, log = solve_joint(snap, snap.base, graph, noise_budget(snap, graph), 4, "C")
        turn = log["iterations"][3]
        self.assertTrue(all(x["feasible"] for x in turn["attempts"]))
        self.assertEqual(turn["selected_attempt"], 0)
        self.assertEqual(turn["selected_direction"], "ordinary")
        self.assertGreater(turn["accepted"]["min_gain"], turn["attempts"][1]["candidate"]["min_gain"])
        self.assertEqual(log["strict_steps"], 3)
        self.assertEqual(log["recovery_steps"], 0)

    def test_budget_boundary_two_candidates(self):
        _, _, log = solve_joint(self.s, self.h, self.g, self.b*1e-10, 4, "C")
        self.assertTrue(log["iterations"][0]["accepted"]["budget_active"])
        turn = log["iterations"][1]
        self.assertTrue(turn["boundary"])
        self.assertEqual(len(turn["attempts"]), 2)
        for item in turn["attempts"]:
            self.assertGreaterEqual(item["inward_product"], -1e-9)
        self.assertLessEqual(log["used"], log["budget"]*(1+1e-8))

    def test_solver_errors_do_not_silently_revert(self):
        with patch("utils.cer_joint.lsq_linear") as solver:
            solver.return_value.success = False
            with self.assertRaises(SolverError):
                solve_joint(self.s, self.h, self.g, self.b)
        self.assertRaises(SolverError, solve_direction, np.full((4, 3), np.nan))
        self.assertRaises(ValueError, solve_joint, self.s, self.h, self.g, -.1)
