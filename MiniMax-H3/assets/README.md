# Published H3 videos

This directory contains the **18 original MP4 files** from the formal
source-video calibration and held-out five-method experiment, totaling
22,567,408 bytes (21.52 MiB). All files retain their original video and audio
bytes; none have been transcoded. Each clip has 124 frames at 24 fps, a
1344 × 768 canvas, and 32 kHz stereo audio.

The eight calibration clips are the completed, uncached inputs used to measure
the published sensitivity table. The ten evaluation clips are the exact outputs
used for the published PSNR, SSIM and audio comparisons. The calibration and
evaluation prompts/seeds are disjoint.

## Sensitivity calibration sources

| Sample | Seed | Original clip |
|---|---:|---|
| `cal00_cat` | 42 | [Cat at the beach](calibration/cal00_cat.mp4) |
| `cal01_dog` | 43 | [Dog chasing a ball](calibration/cal01_dog.mp4) |
| `cal02_waterfall` | 44 | [Waterfall](calibration/cal02_waterfall.mp4) |
| `cal03_cooking` | 45 | [Cooking](calibration/cal03_cooking.mp4) |
| `cal04_market` | 46 | [Flower market](calibration/cal04_market.mp4) |
| `cal05_guitar` | 47 | [Guitar performance](calibration/cal05_guitar.mp4) |
| `cal06_train` | 48 | [Train arriving](calibration/cal06_train.mp4) |
| `cal07_lake` | 49 | [Mountain lake](calibration/cal07_lake.mp4) |

These are synthetic native H3 source clips, not the authors' original MixKit
videos. The collector decodes and VAE-encodes these completed clips before
constructing independently noised measurement inputs. See the
[calibration protocol](../calibration/README.md) and
[prompt/seed specification](../calibration/spec.json).

## Five-method evaluation

Each cached clip is compared against the baseline in the same row. The two
baseline clips also match the corresponding held-out uncached source clips;
only one copy of each is stored here.

| Sample | Seed | Baseline | SenCache | Spatial oracle | Hybrid oracle | Hybrid partial-query |
|---|---:|---|---|---|---|---|
| `eval00_dancer` | 1001 | [Video](evaluation/eval00_dancer/baseline.mp4) | [Video](evaluation/eval00_dancer/sencache.mp4) | [Video](evaluation/eval00_dancer/spatial_oracle.mp4) | [Video](evaluation/eval00_dancer/hybrid_oracle.mp4) | [Video](evaluation/eval00_dancer/hybrid_pq.mp4) |
| `eval01_cyclist` | 1002 | [Video](evaluation/eval01_cyclist/baseline.mp4) | [Video](evaluation/eval01_cyclist/sencache.mp4) | [Video](evaluation/eval01_cyclist/spatial_oracle.mp4) | [Video](evaluation/eval01_cyclist/hybrid_oracle.mp4) | [Video](evaluation/eval01_cyclist/hybrid_pq.mp4) |

The [experiment report](../EXPERIMENTS.md) describes the frozen configuration,
quality, timing, memory and algorithmic FLOPs. Every evaluation file's SHA-256
matches the `video_sha256` field of its `(sample_id, method)` entry in
[experiments/results.json](../experiments/results.json). Metrics were computed
from the complete original clips, including audio.

## File identities

[manifest.json](manifest.json) records each file's relative path, sample ID,
split, method, seed, semantic prompt, SHA-256, byte count and media properties.
Paths are relative to this directory. Shared request settings and the request
prompt template preserve the submitted generation inputs without server paths.
The ten evaluation hashes match the published results; the eight calibration
hashes match the original source manifest bound to the sensitivity profile.

The archive contains one copy of each of the 18 distinct files. Encoded tensor
caches and per-rank run logs remain generated artifacts outside this directory.
