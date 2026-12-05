"""Exercise the real collector against an analytic audiovisual predictor."""
import ast
import functools
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import official_video_hook as hook


def native_update():
    spec = importlib.util.find_spec("sglang")
    if spec is None:
        raise unittest.SkipTest("Native SGLang H3 helper is not installed")
    root = Path(spec.origin).parent
    path = root / "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py"
    function = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "_minimax_h3_update_target_rows_")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name]


class Branch:
    video_target_start = audio_target_start = 0
    static_kwargs = {"prompt_embeds": torch.ones(2, 3)}

    def prepare_timestep_plan(self, *, video_timesteps, audio_timesteps, **_):
        return [(torch.tensor([v, a]), None, None) for v, a in zip(video_timesteps, audio_timesteps)]

    def forward_kwargs(self, *, video_rows, audio_rows, step_timesteps):
        return {"video": video_rows, "audio": audio_rows, "clocks": step_timesteps[0]}


class SourceLoopTests(unittest.TestCase):
    def test_source_states_secants_and_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"protocol": "sencache_source_video_joint_h3_v1", "steps": [0, 24, 48],
                      "null_repeat_steps": [0, 24, 48], "noise_seed": 123,
                      "output_root": str(root / "out"), "encoded_root": str(root / "encoded")}
            (root / "encoded/cal0").mkdir(parents=True)
            sample = {"id": "cal0", "media_sha256": "a"*64}
            clean = [torch.tensor([[1., 2.], [3., 4.]]), torch.tensor([[5., 6., 7.]])]
            originals = [v.clone() for v in clean]
            batch = SimpleNamespace(request_id="toy", extra={hook.KEY: {"video": clean[0], "audio": clean[1]}})
            sigma = torch.linspace(1., 0., 50)
            sv = (12*sigma/(1+11*sigma)).tolist()
            sa = (3*sigma/(1+2*sigma)).tolist()
            calls = []

            def forward(model, kwargs, step, *, batch):
                v, a, t = kwargs["video"], kwargs["audio"], kwargs["clocks"]
                calls.append({"step": step, "video": v.clone(), "audio": a.clone(), "clocks": t.clone()})
                return 2*v + 3*t[0], 2*a + 5*t[1]

            kwargs = dict(model=SimpleNamespace(prepare_adaln_plans=lambda _: None),
                          model_forward=functools.partial(forward, batch=batch), positive=Branch(),
                          device=torch.device("cpu"), sigmas_video=sv, sigmas_audio=sa,
                          initial_video_rows=torch.zeros_like(clean[0]), initial_audio_rows=torch.zeros_like(clean[1]))
            module = SimpleNamespace(_minimax_h3_update_target_rows_=native_update())
            with (patch.object(hook, "sample_for", return_value=sample),
                  patch.object(hook, "settings", return_value=(config, [sample], "b"*64)),
                  patch.object(hook, "rank", return_value=0), patch.object(hook, "agree")):
                result = hook.calibration_loop(module, lambda **_: self.fail("Generated-trajectory loop must not run"), **kwargs)
                self.assertEqual(len(calls), 12)
                for actual, expected in zip(result, originals):
                    self.assertTrue(torch.equal(actual, expected))
                for index, step in enumerate(config["steps"]):
                    first, shifted_x, shifted_t, repeat = calls[index*4:index*4+4]
                    self.assertTrue(torch.equal(first["clocks"], shifted_x["clocks"]))
                    for key in ("video", "audio"):
                        self.assertTrue(torch.equal(first[key], shifted_t[key]))
                        self.assertTrue(torch.equal(first[key], repeat[key]))
                    for modality, values in enumerate((sv, sa)):
                        generator = torch.Generator().manual_seed(123 + step*2 + modality)
                        noise = torch.randn(clean[modality].shape, generator=generator)
                        expected = (1-values[step])*clean[modality] + values[step]*noise
                        self.assertTrue(torch.equal(first[("video", "audio")[modality]], expected))
                    record = json.loads((root / "out/records/cal0/rank_0" / f"step_{step:04d}.json").read_text())
                    self.assertAlmostEqual(record["J_x"]["ratio_l2"], 2., places=4)
                    delta = shifted_t["clocks"] - first["clocks"]
                    expected_jt = math.sqrt(4*(3*float(delta[0]))**2 + 3*(5*float(delta[1]))**2)/(record["next_tau"]-record["tau"])
                    self.assertAlmostEqual(record["J_t"]["ratio_l2"], expected_jt, delta=1e-4)
                    self.assertEqual(record["null_repeat_l2"], 0.)
                # Recovery reuses completed independent measurements without
                # generating or re-evaluating already measured timesteps.
                batch.extra[hook.KEY] = {"video": clean[0], "audio": clean[1]}
                hook.calibration_loop(module, None, **kwargs)
                self.assertEqual(len(calls), 12)


if __name__ == "__main__":
    unittest.main()
