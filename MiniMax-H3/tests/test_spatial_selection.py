"""Spatial token mapping, block ranking and edge-budget correctness."""
import unittest
import torch
from policy import select_video_blocks, select_video_blocks_by_coordinates

class SpatialTests(unittest.TestCase):
    def test_coordinate_mapping_preserves_permuted_native_row_order(self):
        import torch
        coordinates = torch.cartesian_prod(torch.tensor([0.125]), torch.arange(4, dtype=torch.float32) * 16, torch.arange(4, dtype=torch.float32) * 32)
        cached = torch.zeros(16, 2)
        current = cached.clone()
        high = torch.tensor([10, 11, 14, 15])
        current[high] = 5
        order = torch.tensor([15, 0, 8, 4, 10, 1, 11, 2, 9, 3, 5, 7, 6, 14, 12, 13])
        mask, info = select_video_blocks_by_coordinates(current[order], cached[order], coordinates[order], (1, 2, 2), 0.25)
        self.assertEqual(sorted(order[mask].tolist()), high.tolist())
        self.assertEqual(info['grid_shape'], [1, 4, 4])
        invalid = coordinates.clone()
        invalid[0] = invalid[1]
        with self.assertRaises(ValueError):
            select_video_blocks_by_coordinates(current, cached, invalid, (1, 2, 2), 0.25)

    def test_high_change_block_and_endpoints(self):
        import torch
        cached = torch.zeros(16, 2)
        current = cached.clone()
        current[[10, 11, 14, 15]] = 5
        mask, info = select_video_blocks(current, cached, (1, 4, 4), (1, 2, 2), 0.25)
        self.assertEqual(mask.nonzero().flatten().tolist(), [10, 11, 14, 15])
        self.assertEqual(info['selected_tokens'], 4)
        for ratio, count in ((0, 0), (1, 16)):
            mask, _ = select_video_blocks(current, cached, (1, 4, 4), (1, 2, 2), ratio)
            self.assertEqual(mask.sum().item(), count)

    def test_irregular_edges_and_stable_ties(self):
        import torch
        cached = torch.zeros(3 * 7 * 9, 2)
        mask, info = select_video_blocks(cached, cached, (3, 7, 9), (1, 4, 4), 0.25)
        self.assertGreaterEqual(info['selected_tokens'], info['requested_token_budget'])
        self.assertLess(info['selected_tokens'], info['requested_token_budget'] + 16)
        again, _ = select_video_blocks(cached, cached, (3, 7, 9), (1, 4, 4), 0.25)
        self.assertTrue(torch.equal(mask, again))
        with self.assertRaises(ValueError):
            select_video_blocks(cached, cached, (1, 4, 4), (1, 2, 2), 0.25)
