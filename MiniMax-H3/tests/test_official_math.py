"""Analytic checks for the source-data protocol, independent of H3 weights."""
import ast
import math
from pathlib import Path
import unittest
import torch

from official_math import joint_l2, native_solver_step, noised, progress_values, secant


class OfficialMathTests(unittest.TestCase):
    def test_source_noising_endpoints_and_local_rng(self):
        clean = torch.tensor([[2.0, -1.0], [4.0, 3.0]])
        rng = torch.random.get_rng_state().clone()
        self.assertTrue(torch.equal(noised(clean, 0, torch.Generator().manual_seed(15)), clean))
        noise = noised(clean, 1, torch.Generator().manual_seed(15))
        expected = torch.randn(clean.shape, generator=torch.Generator().manual_seed(15))
        self.assertTrue(torch.equal(noise, expected))
        half = noised(clean, .5, torch.Generator().manual_seed(15))
        self.assertTrue(torch.equal(half, .5 * clean + .5 * expected))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_joint_norm_is_not_mean_of_modality_norms(self):
        self.assertEqual(joint_l2([torch.tensor([3.0]), torch.tensor([4.0])]), 5.0)

    def test_linear_predictor_latent_and_time_secants(self):
        x = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
        direction = [torch.tensor([.2, -.1]), torch.tensor([.3])]
        def model(z, t):
            return (2*z[0] + t*torch.tensor([3.0, 4.0]), 2*z[1] + t*torch.tensor([12.0]))
        baseline = model(x, .25)
        changed = [v+d for v, d in zip(x, direction)]
        jx = secant(baseline, model(changed, .25), joint_l2(direction))["ratio_l2"]
        jt = secant(baseline, model(x, .5), .25)["ratio_l2"]
        self.assertAlmostEqual(jx, 2.0, places=5)
        self.assertAlmostEqual(jt, 13.0, places=5)

    def test_native_solver_direction_matches_euler_and_preserves_arguments(self):
        # Execute the exact installed helper, without importing a GPU pipeline.
        import importlib.util
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            self.skipTest("Native SGLang H3 helper is not installed")
        base = Path(spec.origin).parent
        source = base / "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py"
        tree = ast.parse(source.read_text())
        definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_minimax_h3_update_target_rows_")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
        x = torch.tensor([[1., 2., -3.]])
        velocity = torch.tensor([[.3, -.2, .7]])
        saved_x, saved_velocity = x.clone(), velocity.clone()
        actual = native_solver_step(x, velocity, .8, .6, namespace[definition.name])
        self.assertTrue(torch.allclose(actual, x + .2 * velocity, atol=2e-7, rtol=1e-6))
        self.assertTrue(torch.equal(x, saved_x))
        self.assertTrue(torch.equal(velocity, saved_velocity))

    def test_native_time_grid_covers_last_difference(self):
        values = progress_values(50)
        self.assertEqual(values.numel(), 50)
        self.assertEqual(float(values[0]), 0.0)
        self.assertEqual(float(values[-1]), 1.0)
        self.assertTrue(bool(torch.all(values[1:] > values[:-1])))
        self.assertAlmostEqual(float((values[1:] - values[:-1]).sum()), 1.0, places=6)

    def test_secant_rejects_degenerate_denominator(self):
        for denominator in (0.0, -1.0, math.nan):
            with self.assertRaises(ValueError):
                secant([torch.ones(2)], [torch.ones(2)], denominator)


if __name__ == "__main__":
    unittest.main()
