import unittest

import numpy as np
import torch

from utils.pscbm import select_concepts


def select(scores, boundaries, order, labels, prefix):
    # Identity texts make feature columns the desired activation vectors.
    return select_concepts(np.array(prefix), boundaries, order, 50,
                           torch.tensor(scores), labels, torch.eye(len(scores[0])))


class ConceptTests(unittest.TestCase):
    def test_source_top4_threshold_and_prefix(self):
        x = [[.8, .19, 1., 1.]] + [[0., .19, 1., 1.]] * 4 + [[1., 1., 0., 1.]] * 5
        ids, owners, _ = select(x, [0, 2, 4], [92, 7], [50]*5+[51]*5, [2, 1, 0])
        # 0 passes at .20, 1 and 2 fail on their own source. 3 is outside the prefix.
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual(owners, [{50}])

    def test_maximum_direct_coverage_and_nontransitive_merge(self):
        # Consecutive columns exceed .9997, columns two steps apart do not.
        angle = torch.arange(4) * .02 + .6
        scores = torch.stack([angle.cos(), angle.sin()]).tolist()
        ids, owners, groups = select(scores, [0, 2, 4], [11, 4], [50, 51], [0, 1, 2, 3])
        self.assertEqual(ids.tolist(), [1, 3])
        self.assertEqual(owners, [{50, 51}, {51}])
        self.assertEqual(groups, [(0, 1, 2), (3,)])

    def test_shared_exempt_from_cap_and_ranking_by_source_mean(self):
        x = torch.eye(7) * .85
        x[0, 0] = 1.
        x[1, 1] = .99
        x[2, 2] = .98
        x[3, 3] = .97
        x[4, 4] = .96
        x[5, 5] = .95
        x[:, 6] = .3
        x = torch.cat([x, torch.zeros(1, 7)])
        x[-1, 6] = .5
        x = torch.cat([x, x[:, 6:7]], dim=1)
        ids, owners, _ = select(x.tolist(), [0, 7, 8], [13, 8], [50]*7+[51],
                                [5, 6, 1, 0, 2, 3, 4, 7])
        self.assertEqual(ids.tolist(), [6, 1, 0, 2, 3, 4])
        self.assertEqual(owners[0], {50, 51})

    def test_empty_and_missing_source(self):
        args = ([[0., 0.], [0., 0.]], [0, 1, 2], [13, 7])
        ids, owners, _ = select(*args, [50, 51], [0, 1])
        self.assertEqual(ids.shape, (0,))
        self.assertFalse(owners)
        with self.assertRaises(ValueError):
            select(*args, [50, 50], [0, 1])
