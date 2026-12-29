"""No external checkpoint or dataset. Verify the provider and the P5-only view."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from utils import cer_proxy_gmpa as gmpa
from utils.cer_proxy_stream import REAL_PLANS, make_source, split_t0
from utils.cer_statistics import unit_rows


class StreamTests(unittest.TestCase):
    def test_orders_restrict_to_same_original_fifty(self):
        first = np.random.RandomState(1993).permutation(100)[:50]
        for plan in REAL_PLANS:
            tasks = split_t0(plan)
            order = first if plan.endswith("1993") else np.random.RandomState(
                int(plan[-4:])).permutation(first)
            np.testing.assert_array_equal(sum(tasks, ()), order)
            self.assertEqual(list(map(len, tasks)), [45, 5] if "short" in plan else [25] + [5]*5)
        self.assertEqual(split_t0("long1993")[-1], split_t0("short1993")[-1])

    def test_reject_bad_plan_and_mixed_paths(self):
        with self.assertRaises(ValueError):
            make_source("official")
        with self.assertRaises(ValueError):
            make_source("short1993")
        with self.assertRaises(ValueError):
            make_source("synthetic", checkpoint="unexpected")
        source = make_source("synthetic")
        for t in (-1, len(source.tasks)):
            with self.assertRaises(IndexError):
                source.arrive(t)
        with self.assertRaises(TypeError):
            source.audit(0, "False")

    def test_arrive_does_not_call_auditor_and_uses_birth_only(self):
        source = make_source("synthetic")
        seen = set()
        offset = 0
        for t, batch in enumerate(source.tasks):
            with patch.object(source, "audit", side_effect=AssertionError):
                ids, x, y, terms, text = source.arrive(t)
            rows = np.arange(offset, offset + len(batch))
            offset += len(batch)
            np.testing.assert_array_equal(y, np.repeat(rows, 48))
            self.assertEqual(set(c for c, _, _ in terms), set(rows))
            self.assertEqual(len(set(word for _, _, word in terms)), len(text))
            for m in (x, text):
                self.assertEqual(m.dtype, np.float64)
                np.testing.assert_allclose(np.linalg.norm(m, axis=1), 1., rtol=0, atol=1e-14)
            for a, b in zip((ids, x, y), source.audit(t, False)):
                np.testing.assert_array_equal(a, b)
            hold_ids, _, hold_y = source.audit(t, True)
            np.testing.assert_array_equal(hold_y, np.repeat(rows, 12))
            for group in (ids, hold_ids):
                self.assertEqual(len(set(group)), len(group))
                self.assertFalse(seen.intersection(group))
                seen.update(group)

    def test_paired_long_short_are_the_same_images_and_words(self):
        left = make_source("synthetic-long")
        right = make_source("synthetic-short")
        for holdout in (True, False):
            joined = tuple(np.concatenate(parts) for parts in zip(
                *(left.audit(t, holdout) for t in range(5))))
            for a, b in zip(joined, right.audit(0, holdout)):
                np.testing.assert_array_equal(a, b)
        for a, b in zip(left.arrive(5), right.arrive(1)):
            np.testing.assert_array_equal(a, b)

    def test_real_adapter_with_mock_training_partition(self):
        # Mock class IDs, toy features and a train-only encoder. No dataset constructor runs.
        from utils import cer_stream

        targets = np.repeat(np.arange(100), 500)
        split = cer_stream.build_dev_split(targets, sizes=(50,))
        mock = SimpleNamespace(tasks=split.tasks, split=split)

        def batches(t, evaluation):
            ids = mock.split.indices(t, evaluation)
            yield ids, unit_rows(np.column_stack([ids, np.ones(len(ids))])), targets[ids]

        mock.batches = batches
        mock.terms = lambda t: [(c, "group", "pattern") for c in mock.tasks[t]]
        encoder = SimpleNamespace(images=lambda x: x, text=lambda words: np.ones((len(words), 1)),
                                  device="cpu")
        with patch.object(cer_stream, "CifarDevStream", return_value=mock) as provider, \
                patch.object(cer_stream, "LocalCLIP", return_value=encoder):
            source = make_source("long1994", data_root="mock", concept_dir="mock",
                                 checkpoint="mock")
        provider.assert_called_once_with("mock", "mock", batch_size=64, seed=1993,
                                         sizes=(50,), split="dev")
        ids, _, y, terms, _ = source.arrive(2)
        hold, _, z = source.audit(2, True)
        np.testing.assert_array_equal(y, np.repeat(np.arange(30, 35), 400))
        np.testing.assert_array_equal(z, np.repeat(np.arange(30, 35), 100))
        self.assertEqual([c for c, _, _ in terms], list(range(30, 35)))
        for j, c in enumerate(source.tasks[2]):
            np.testing.assert_array_equal(ids[y == 30+j], split.train_ids[c])
            np.testing.assert_array_equal(hold[z == 30+j], split.dev_ids[c])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"clip.py"
            path.write_text("# encoder")
            bpe = path.with_name("vocab.txt.gz")
            bpe.write_bytes(b"one")
            with patch.dict("sys.modules", clip=SimpleNamespace(__file__=str(path))):
                first = source.provenance(2)
                bpe.write_bytes(b"two")
                second = source.provenance(2)
                self.assertNotEqual(first["clip"], second["clip"])
                self.assertEqual(first["terms"], second["terms"])
                with patch.object(mock, "terms", return_value=[(30, "group", "changed")]) as terms:
                    self.assertNotEqual(first["terms"], source.provenance(2)["terms"])
                    terms.assert_called_once_with(2)


class GmpaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.x, cls.y, _, _ = make_source("synthetic").arrive(1)
        cls.view = gmpa.fit_birth(cls.x, cls.y, 1, 1993)

    def test_exact_initialization_and_stable_pairs(self):
        view = self.view
        for i, c in enumerate(view["labels"]):
            self.assertEqual(view["attempt"][i], 0)
            self.assertEqual(view["fit_seed"][i],
                             np.random.SeedSequence([1993, 1, int(c), 0]).generate_state(1)[0])
        x, y = gmpa.sample_fixed(view, 2, 1993, 400)
        np.testing.assert_array_equal(y, np.repeat([6, 7, 8], 400))
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., rtol=0, atol=1e-14)
        np.testing.assert_array_equal(x, gmpa.sample_fixed(view, 2, 1993, 400)[0])
        self.assertFalse(np.array_equal(x, gmpa.sample_fixed(view, 3, 1993, 400)[0]))
        # Direct historical stream 1, then the proxy protocol's unit normalization.
        rng = np.random.default_rng([1993, 2, 6, 1])
        counts = rng.multinomial(400, view["weights"][0])
        rows = np.concatenate([rng.standard_normal((n, 16)) @ np.linalg.cholesky(cov).T + mu
                               for n, mu, cov in zip(counts, view["means"][0],
                                                     view["covariances"][0])]).astype(np.float32)
        rng.shuffle(rows)
        np.testing.assert_array_equal(x[:400], unit_rows(rows))

    def test_only_aggregate_view_allowed(self):
        for key in ("x", "holdout", "C", "predictions"):
            with self.assertRaises(ValueError):
                gmpa.validate_view({**self.view, key: np.ones(1)})
        for key in ("ess", "weights", "iterations", "labels", "means", "covariances"):
            v = self.view[key].copy()
            v.flat[0] = -1 if v.dtype.kind in "iu" else np.nan
            with self.assertRaises(ValueError):
                gmpa.validate_view({**self.view, key: v})
        with self.assertRaises(ValueError):
            gmpa.sample_fixed(self.view, 2, 1993, 0)
        with self.assertRaises(ValueError):
            gmpa.fit_birth(self.x * 2, self.y, 1, 1993)

    @staticmethod
    def _fake_model(counts, converged=True):
        resp = np.repeat(np.eye(3), counts, axis=0)
        return SimpleNamespace(
            converged_=converged, fit=lambda x: None, predict_proba=lambda x: resp,
            weights_=resp.mean(0), means_=np.zeros((3, 16)),
            covariances_=np.tile(np.eye(16), (3, 1, 1)), n_iter_=1)

    def test_retry_only_for_degenerate_components(self):
        bad = self._fake_model([1, 23, 24])
        good = self._fake_model([16, 16, 16])
        with self.assertLogs(level="WARNING"), patch(
                "sklearn.mixture.GaussianMixture", side_effect=[bad, good]) as ctor:
            v = gmpa.fit_birth(self.x[:48], self.y[:48], 1, 1993)
        self.assertEqual(ctor.call_count, 2)
        self.assertEqual(int(v["attempt"][0]), 1)
        self.assertEqual(ctor.call_args.kwargs["random_state"],
                         np.random.SeedSequence([1993, 1, 6, 2, 1]).generate_state(1)[0])
        with self.assertLogs(level="WARNING"), patch(
                "sklearn.mixture.GaussianMixture", return_value=bad) as ctor:
            with self.assertRaisesRegex(ValueError, "6 attempts"):
                gmpa.fit_birth(self.x[:48], self.y[:48], 1, 1993)
        self.assertEqual(ctor.call_count, 6)
        with patch("sklearn.mixture.GaussianMixture",
                   return_value=self._fake_model([16, 16, 16], False)) as ctor:
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                gmpa.fit_birth(self.x[:48], self.y[:48], 1, 1993)
        self.assertEqual(ctor.call_count, 1)
