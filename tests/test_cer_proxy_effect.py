import json
import math
import unittest

import numpy as np

from utils.cer_proxy_effect import effect


class EffectTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([50, 6, 17, 2])
        self.x = np.eye(3)
        self.y = np.array([0, 2, 3])
        self.keep = dict(active=np.arange(3), U=np.eye(3), W=np.array([
            [2., 0., 1.], [0., 0., 2.], [0., 1., 0.], [0., 0., 1.]]))
        self.swap = dict(active=np.array([0, 3, 2]), U=np.array([
            [1., 0., 0.], [.6, .8, 0.], [0., 0., 1.]]), W=np.array([
            [1., 1., 0.], [0., 1., 1.], [0., 0., 1.], [0., 0., 1.]]))

    def test_intervention_both_orders_and_row_costs(self):
        scores = effect(self.keep, self.swap, 1, self.x, self.y, self.ids, 2)
        json.dumps(scores, allow_nan=False)
        self.assertEqual(scores["old"]["n"], 1)
        self.assertEqual(scores["new"]["n"], 2)
        # Sample 2 crosses into old, sample 3 returns to new on a raw-ID tie.
        self.assertEqual(scores["new"]["cross"], dict(before=1, after=1, gains=1, losses=1))
        self.assertAlmostEqual(scores["new"]["cross_margin"], -.4)
        self.assertAlmostEqual(scores["new"]["true"], -.5)
        self.assertEqual(scores["new"]["decreases"]["margin"], 1)
        original = [[0,0,1,0], [1,2,0,1]]
        deleted = [[0,0,0,0], [1,2,0,1]]
        direct = [[.8,.8,0,0], [1,2,0,1]]
        rest = [[0,0,1,0], [0,1,1,1]]
        actual = [[.8,.8,0,0], [0,1,1,1]]

        def ce(logits):
            return sum(math.log(sum(map(math.exp, z)))-z[y]
                       for z, y in zip(logits, [2, 3]))/2

        g = scores["new"]
        self.assertAlmostEqual(g["ce"], ce(actual)-ce(original))
        for k, left, right in (("delete", original, deleted), ("insert", deleted, direct),
                               ("refit", direct, actual), ("refit_first", original, rest),
                               ("column_last", rest, actual)):
            self.assertAlmostEqual(g["path"][k], ce(right)-ce(left))
        self.assertAlmostEqual(sum(g["rows"].values()), g["ce"])
        old = scores["old"]
        self.assertGreater(abs(old["path"]["interaction"]), 1e-5)
        self.assertAlmostEqual(sum(old["path"][k] for k in ("column_first","refit_first",
                                                            "interaction")), old["ce"])

    def test_omitted_groups_rewire_and_reset(self):
        keep = self.keep
        rewire = dict(U=keep["U"][[0,2]], W=keep["W"][:,[0,2]], active=np.array([0,2]))
        new = effect(keep, rewire, 1, self.x[1:], self.y[1:], self.ids, 2)
        self.assertEqual(set(new), {"new"})
        self.assertAlmostEqual(new["new"]["path"]["insert"], 0)
        self.assertAlmostEqual(new["new"]["path"]["delete"], new["new"]["ce"])
        old = effect(keep, keep, 1, self.x[:1], self.y[:1], self.ids, 2)
        self.assertEqual(set(old), {"old"})
        self.assertAlmostEqual(old["old"]["ce"], 0.)

    def test_bad_pairs(self):
        for slot, ids in ((-1, [0,1,2]), (1, [7,4,2]), (1, [0,0,2])):
            with self.assertRaises(ValueError):
                effect(self.keep, dict(self.swap, active=np.array(ids)), slot,
                       self.x, self.y, self.ids, 2)
