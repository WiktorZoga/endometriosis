import unittest

import torch

from src.utils import calculate_metrics


class CalculateMetricsTest(unittest.TestCase):
    def test_perfect_overlap(self):
        logits = torch.tensor([[[[20.0, -20.0], [-20.0, 20.0]]]])
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
        dice, iou = calculate_metrics(logits, mask)
        self.assertTrue(torch.allclose(dice, torch.tensor(1.0)))
        self.assertTrue(torch.allclose(iou, torch.tensor(1.0)))

    def test_no_overlap(self):
        logits = torch.full((1, 1, 2, 2), -20.0)
        mask = torch.ones(1, 1, 2, 2)
        dice, iou = calculate_metrics(logits, mask)
        self.assertTrue(torch.allclose(dice, torch.tensor(0.0)))
        self.assertTrue(torch.allclose(iou, torch.tensor(0.0)))

    def test_batch_score_is_one_ratio_over_the_whole_batch(self):
        # Two images. The first matches; the second is empty against a full mask.
        # Pixel totals: intersection 2, prediction 2, target 6.
        logits = torch.tensor([
            [[[20.0, 20.0], [-20.0, -20.0]]],
            [[[-20.0, -20.0], [-20.0, -20.0]]],
        ])
        mask = torch.tensor([
            [[[1.0, 1.0], [0.0, 0.0]]],
            [[[1.0, 1.0], [1.0, 1.0]]],
        ])
        dice, iou = calculate_metrics(logits, mask)
        self.assertTrue(torch.allclose(dice, torch.tensor(4.0 / 8.0)))
        self.assertTrue(torch.allclose(iou, torch.tensor(2.0 / 6.0)))


if __name__ == "__main__":
    unittest.main()
