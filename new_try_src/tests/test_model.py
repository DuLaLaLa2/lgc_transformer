import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import RelationDisentangledLGCTransformer


class RelationModelTests(unittest.TestCase):
    def test_padding_and_auxiliary_shapes(self):
        torch.manual_seed(7)
        model = RelationDisentangledLGCTransformer(input_dim=12, hidden_dim=32, num_layers=2, num_heads=4, ffn_dim=64, num_rbf=8, k_neighbors=3)
        x = torch.randn(2, 6, 12)
        coords = torch.randn(2, 6, 3)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
        coord_mask = mask.clone()
        output = model(x, coords, mask, coord_mask, return_aux=True)
        self.assertEqual(output["logits"].shape, (2, 6))
        self.assertEqual(output["head_gates"].shape, (2, 4, 2))
        self.assertEqual(output["residue_gate"].shape, (2, 6))
        self.assertTrue(torch.allclose(output["logits"][1, 4:], torch.zeros(2)))

    def test_rotation_invariance_of_logits(self):
        torch.manual_seed(11)
        model = RelationDisentangledLGCTransformer(input_dim=12, hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64, num_rbf=8, k_neighbors=3).eval()
        x = torch.randn(1, 7, 12)
        coords = torch.randn(1, 7, 3)
        mask = torch.ones(1, 7, dtype=torch.bool)
        rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        with torch.no_grad():
            first = model(x, coords, mask, mask)
            second = model(x, coords @ rotation, mask, mask)
        self.assertTrue(torch.allclose(first, second, atol=2e-5, rtol=2e-5))


if __name__ == "__main__":
    unittest.main()
