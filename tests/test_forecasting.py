from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cnet import baselines
from cnet.calibration import apply_q90, correction
from cnet.features import future_targets
from cnet.synthetic import observations
from cnet.targets import TARGETS
from cnet.workflow import run


class ForecastingTests(unittest.TestCase):
    def test_target_requires_complete_future_window(self):
        _, values, observed, _ = observations()
        targets, supported = future_targets(values, observed)
        target = 0
        entity = 0
        origin = 10
        observed[origin + 3, entity, target] = False
        _, after = future_targets(values, observed)
        self.assertFalse(after[origin, entity, target])
        self.assertFalse(supported[-5:, entity, target].any())
        np.testing.assert_allclose(targets[origin, entity, target], values[origin + 1:origin + 6, entity, target].mean())

    def test_baselines_ignore_future_and_unknown_observations(self):
        _, values, seen, _ = observations(40)
        expected = baselines.forecasts(values, seen)
        modified = np.where(seen, values, -1e9)
        modified[20:] *= 83
        actual = baselines.forecasts(modified, seen)
        np.testing.assert_array_equal(actual[:20], expected[:20])

    def test_calibration_rank_and_order(self):
        offset = correction(np.arange(12, dtype=np.float32))
        self.assertEqual(offset, 11.)
        q50 = np.array([1., 2.])
        np.testing.assert_array_equal(apply_q90(q50, q50 + 1, -5.), q50)

    def test_synthetic_workflow(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            evidence = run(output, epochs=1)
            self.assertEqual(len(evidence['metrics']), len(TARGETS))
            self.assertTrue(all(row['support'] > 0 for row in evidence['metrics']))
            self.assertEqual(evidence['serving_action'], 'retain')
            self.assertTrue((output / 'weights.pt').is_file())
            for split in ('train', 'validation', 'test'):
                with np.load(output / 'panel' / f'{split}.npz', allow_pickle=False) as data:
                    horizons = np.array([t[2] for t in TARGETS])
                    leak = data['ids'][:, None] + horizons > data['ids'][-1]
                    self.assertFalse((data['mask'] & leak[:, None]).any())
