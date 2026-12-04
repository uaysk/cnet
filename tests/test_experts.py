import unittest

import torch

from cnet.forecast_experts import PhysicalMedian, TrafficHorizonHead


class ExpertTests(unittest.TestCase):
    def test_physical_residual_shape(self):
        torch.set_num_threads(1)
        model = PhysicalMedian(features=3, summary=4)
        center = torch.full((2, 3, 6), .5)
        restored = model(torch.zeros(2, 3, 61, 3), torch.zeros(2, 3, 4), center)
        torch.testing.assert_close(restored, center.expm1())

    def test_conditional_quantile_order(self):
        model = TrafficHorizonHead(width=4, entities=3)
        design = torch.zeros(2, 3, 6, 4)
        basis = torch.full((2, 3, 6), 1.5)
        boundary = torch.ones(6)
        (_, _), (q50, q90), *_ = model(design, basis, boundary)
        self.assertEqual(q50.shape, (2, 3, 6))
        self.assertTrue(torch.isfinite(q90).all())
        self.assertTrue((q90 >= q50).all())
