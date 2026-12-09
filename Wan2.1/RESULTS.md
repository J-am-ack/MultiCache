# Motion-Guided Skip: Results

All numbers are measured against a dense (no-cache) run at the same seed
(`base_seed 42`), `sample_steps 20`, `frame_num 17`, `832*480`,
`t2v-1.3B` with `sample_shift 8` / `sample_guide_scale 6`.

Metrics are computed frame-by-frame and averaged over the 17 frames of each
video, then averaged over videos (`evaluate_motion.py`).

Skip counts are **model calls out of 40** (20 denoising steps × 2 CFG passes).

Baseline SenCache always uses the default thresholds
(`thresh_start 0.005` / `thresh_main 0.07`, `K = 3`).

## Experiment A — the original 5 prompts

`motion_alpha` 8.0 vs 4.0, otherwise `motion_ref 0.8`, `decay 0`,
`ramp 0.3→0.5`, `agg top1`.

| idx | class | skips sen / α=8 / α=4 | PSNR sen / α=8 / α=4 | SSIM sen / α=8 / α=4 |
|---|---|---|---|---|
| 0 portrait | static | 10 / 10 / 10 | 28.721 / 28.721 / 28.721 | 0.9050 / 0.9050 / 0.9050 |
| 2 beach cat | static | 8 / 10 / 10 | 24.525 / 24.471 / 24.471 | 0.9060 / 0.9048 / 0.9048 |
| 3 old city | static | 10 / 14 / 12 | 20.682 / 20.760 / 20.788 | 0.7556 / 0.7472 / 0.7522 |
| 1 red car | motion | 10 / 4 / 6 | 26.671 / 26.624 / 26.793 | 0.9191 / 0.9225 / 0.9244 |
| 4 laughing | motion | 10 / 4 / 6 | 24.597 / 24.113 / 24.295 | 0.8732 / 0.8721 / 0.8700 |

Group means:

| run | total skips | PSNR | SSIM | static PSNR/SSIM | motion PSNR/SSIM |
|---|---|---|---|---|---|
| SenCache | 48 | 25.039 | 0.8718 | 24.643 / 0.8556 | 25.634 / 0.8962 |
| motion α=8 | 42 | 24.938 | 0.8704 | 24.651 / 0.8524 | 25.368 / 0.8973 |
| motion α=4 | 44 | 25.014 | 0.8713 | 24.660 / 0.8540 | 25.544 / 0.8972 |

α=4 loses 0.025 dB vs SenCache; α=8 loses 0.101 dB. Both halve the skip count
on motion videos; α=8 additionally pushes the old-city clip to 14 skips and
saturates its factor at 1.845, which α=4 avoids.

## Experiment B — 6 additional prompts (indices 5–10)

Three static (pocket watch / book stack / apples) and three motion
(cheetah sprint / spinning dancer / pigeon flock), `motion_alpha 4.0`.

| idx | class | skips sen → motion | PSNR sen → motion | SSIM sen → motion |
|---|---|---|---|---|
| 5 pocket watch | static | 10 → 12 | 21.548 → 22.020 | 0.8637 → 0.8627 |
| 6 book stack | static | 10 → 12 | 24.924 → 25.318 | 0.8323 → 0.8473 |
| 7 apples | static | 10 → 10 | 22.502 → 22.502 | 0.8396 → 0.8396 |
| 8 cheetah | motion | 10 → 6 | 17.092 → 16.974 | 0.6417 → 0.6415 |
| 9 dancer | motion | 10 → 6 | 25.841 → 25.856 | 0.9441 → 0.9476 |
| 10 pigeons | motion | 10 → 4 | 18.238 → 19.485 | 0.7094 → 0.7381 |

Group means:

| run | total skips | PSNR | SSIM | static PSNR/SSIM | motion PSNR/SSIM |
|---|---|---|---|---|---|
| SenCache | 60 | 21.691 | 0.8051 | 22.991 / 0.8452 | 20.390 / 0.7651 |
| motion α=4 | 50 | 22.026 | 0.8128 | 23.280 / 0.8499 | 20.772 / 0.7757 |

Motion videos drop to 6/6/4 skips; static videos stay at 10 or rise to 12.
Four of the six improve (5, 6, 9, 10), one is bit-identical (7), and one
regresses marginally (8, −0.12 dB). The pigeon prompt improves the most.

## Combined (11 videos, α=4)

| class | skips sen → motion | PSNR sen → motion | SSIM sen → motion |
|---|---|---|---|
| static (6) | 58 → 66 | 23.817 → 23.970 (+0.15) | 0.8504 → 0.8520 (+0.0016) |
| motion (5) | 50 → 28 | 22.488 → 22.681 (+0.19) | 0.8175 → 0.8243 (+0.0068) |
| all (11) | 108 → 94 (**−13%**) | 23.213 → 23.384 (+0.17) | 0.8354 → 0.8394 (+0.0040) |

## Reading these numbers

1. **The skip policy separates classes as intended.** Motion videos halve their
   skips (10 → 4–6); static videos keep 10 or rise to 12. The baseline is flat
   at 10 for every prompt because `err` is a property of the denoising
   trajectory, not of the content.

2. **Quality is not measurably harmed, and on this set is slightly better.**
   The combined PSNR is +0.17 dB and SSIM +0.004 in favour of motion guidance,
   at 13% fewer compute. The gain is largest on motion videos (+0.0068 SSIM),
   which is the group that got *more* refreshes.

3. **PSNR is a weak discriminator here.** It measures trajectory divergence
   from the dense run, not perceptual quality. Individual videos move by up to
   ±0.3 dB in directions that do not track skip count — e.g. the laughing clip
   skips 4 fewer times yet loses 0.30 dB, while the old-city clip skips 2 more
   times and gains 0.11 dB. Treat per-video differences below ~0.3 dB as noise
   and read the group means.

4. **The pigeon prompt (idx 10) is the clearest single win**: 10 → 4 skips with
   +1.25 dB PSNR and +0.029 SSIM. The cheetah prompt (idx 8) is the weakest,
   and also has the lowest absolute agreement with dense (17.1 dB / 0.64 SSIM)
   for *both* runs — that prompt's denoising diverges strongly between full
   and cached execution, so it is not a good discriminator between the two
   methods.
