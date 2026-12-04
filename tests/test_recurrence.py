import unittest

import torch

from cnet.compiled_recurrence import sources
from mamba3_p40 import Mamba3MIMO, Mamba3SISO


class RecurrenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.sequence = torch.randn(2, 21, 16)
        self.elapsed = torch.ones(2, 21)
        self.elapsed[:, 6] = 4

    def parity(self, model):
        model.eval()
        with torch.no_grad():
            complete, expected = model.chunk(self.sequence, elapsed=self.elapsed)
            prefix, state = model.chunk(self.sequence[:, :8], elapsed=self.elapsed[:, :8])
            suffix, split_state = model.chunk(self.sequence[:, 8:], state, elapsed=self.elapsed[:, 8:])
            pieces = []
            state = None
            for i in range(self.sequence.shape[1]):
                point, state = model.step(self.sequence[:, i], state, elapsed=self.elapsed[:, i])
                pieces.append(point)
        torch.testing.assert_close(prefix, complete[:, :8], atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), complete, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(torch.stack(pieces, dim=1), complete, atol=3e-6, rtol=1e-5)
        for reference, chunked, stepped in zip(expected, split_state, state, strict=True):
            torch.testing.assert_close(chunked, reference, atol=3e-6, rtol=1e-5)
            torch.testing.assert_close(stepped, reference, atol=3e-6, rtol=1e-5)

    def test_siso(self):
        self.parity(Mamba3SISO(16, d_state=8, headdim=8, chunk_size=8))

    def test_mimo(self):
        self.parity(Mamba3MIMO(16, rank=2, d_state=8, headdim=8, chunk_size=8, mimo_backend='ssd-fused'))

    def test_sm61_source_binding(self):
        manifest = sources()
        self.assertEqual(set(manifest), {'pascal.py', 'siso.py'})
        self.assertTrue(all(len(value) == 64 for value in manifest.values()))
