# Evaluation data

The [evaluator](evaluation.md) reads a JSONL manifest with one object and instruction per row. Paths are relative to the manifest.

## Use your own clips

For each clip, supply an RGB video and a numeric NumPy archive with two arrays. `trajectories` contains absolute XYZ positions of the same points through time, in meters in the first camera's fixed coordinate frame. `pixels_uv` contains the corresponding frame-zero image coordinates, in native pixels ordered horizontally then vertically. The video and tracks must use the same timeline. Include at least eight finite, initially visible query points.

```python
import numpy as np

# xyz has shape [T, N, 3]. uv has shape [N, 2].
np.savez("cup-tracks.npz", trajectories=xyz.astype("float32"), pixels_uv=uv)
```

Create `clips.jsonl` beside the files. Set `source` to the source preset whose language context and motion scale apply to your data. Available presets are listed in [inference.md](inference.md).

```json
{"format":"tracks","source":"demo5","sample_id":"cup-001","instruction":"Move the cup to the left.","video":"cup.mp4","tracks":"cup-tracks.npz"}
```

Pass `--manifest clips.jsonl` to `worldflow-evaluate`.

### Prepared numeric samples

If you already have canonical tensors, store these arrays with `np.savez` and use a row such as the following.

```json
{"format":"prepared","source":"sim7","sample_id":"block-001","instruction":"Slide the block forward.","sample":"block.npz"}
```

| NPZ key | Shape and dtype | Meaning |
| --- | --- | --- |
| `video` | `[49, 288, 480, 3] uint8` | RGB, channels last, values 0–255 |
| `points_xyz` | `[64, 3] float32` | Frame-zero queries, meters in the fixed frame-zero camera |
| `pixel_indices` | `[64] int64` | Observed frame-zero pixels, flattened as `v * 480 + u` |
| `flow_m` | `[48, 64, 3] float32` | Consecutive differences of the resampled absolute XYZ trajectories |

Point index `n` identifies the same query in every array and frame. Recover the full position at frame `t` by adding the first `t` increments to `points_xyz`. Source adapters return the original displacement units. The original YT-VIS reconstruction uses relative geometry and has its own outdoor scale.

All row formats accept optional `prompt_context` with exactly `origin`, `actor`, `view` and `scene`, and a nonnegative `source_index` for a known source-local evaluation index. The evaluator uses the base instruction. Keep ground truth and future frames out of the instruction and context.

### AgiBot timing

An AgiBot dataset may supply `agibot/_meta/train_temporal_cap8.jsonl`. For the training sample IDs listed there, the native reader takes RGB and trajectory frames 0, 8, …, 384 from the 16 fps source. This covers 24 seconds of source motion in the three-second training window. The sidecar also applies to existing native manifests. Prepared NPZs already contain their sampled tensors.
