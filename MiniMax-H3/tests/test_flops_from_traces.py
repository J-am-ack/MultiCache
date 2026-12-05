import unittest

from flops_from_traces import count_block


class FlopAccountingTests(unittest.TestCase):
    arch = dict(hidden_size=8, num_attention_heads=4, attention_head_dim=2, ffn_hidden_size=12)

    def work(self, selected=3, dense=False):
        # Two independent packed sequences have lengths 2 and 3.
        # Partial queries keep one row in the first and two in the second.
        rows = 5 if dense else selected
        return dict(total_rows=5, selected_rows=selected, q_projection_rows=rows,
                    kv_projection_rows=5, output_projection_rows=rows, mlp_rows=rows,
                    attention_pairs_per_head=13 if dense else 8)

    def test_partial_keeps_full_kv_and_packed_attention(self):
        actual = count_block(self.work(), self.arch)
        self.assertEqual(actual, dict(q_projection=384, kv_projection=1280,
                                     output_projection=384, ffn_gate_up=1152,
                                     ffn_down=576, attention_qk_av=256))
        self.assertEqual(sum(actual.values()), 4032)

    def test_tp_shards_sum_once_and_oracle_does_not_save_compute(self):
        work = self.work(dense=True)  # Selected=3, but all five rows actually computed.
        full = count_block(work, self.arch)
        shard = count_block(work, self.arch, tp_size=2)
        self.assertEqual(sum(full.values()), 5856)
        self.assertEqual({k: 2*v for k, v in shard.items()}, full)

    def test_reuse_has_no_counted_matrix_work(self):
        work = {k: 0 for k in self.work()}
        work['total_rows'] = 5
        self.assertEqual(sum(count_block(work, self.arch).values()), 0)

    def test_invalid_counts_and_sharding_fail(self):
        bad = self.work()
        bad['attention_pairs_per_head'] = 16  # More than Q*K=15.
        with self.assertRaises(ValueError):
            count_block(bad, self.arch)
        with self.assertRaises(ValueError):
            count_block(self.work(), self.arch, tp_size=3)


if __name__ == '__main__':
    unittest.main()
