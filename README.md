# SDXL Animate

`sdxl-animate` is a research-oriented package for training a frozen SDXL checkpoint with a trainable autoregressive temporal adapter. The adapter reads SDXL UNet midblock features, compresses them into temporal tokens, attends over fixed-budget FramePack history, and adds a zero-initialized residual back into SDXL features.

The base SDXL weights stay frozen. Only the temporal adapter is trained.

## DeepSeek-V4-Inspired Options

- Adapter attention applies parameter-free per-head Q/K RMSNorm before scaled-dot-product attention to reduce attention-logit spikes.
- Set `optimizer.name: muon` to train 2D adapter matrix weights with PyTorch's Muon optimizer while leaving biases, norms, gates, learned query tokens, and conv kernels on AdamW.

## Install

Core tensor tests only need PyTorch:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

For SDXL training and generation, install the optional dependencies:

```bash
pip install -e ".[sdxl,video]"
```

For Sakugabooru dataset ingestion, install the ingest extras:

```bash
pip install -e ".[ingest]"
```

## CLI

```bash
sdxl-animate inspect-checkpoint --checkpoint /path/to/sdxl
sdxl-animate train --config configs/sdxl_temporal_adapter.yaml
sdxl-animate generate --config configs/sdxl_temporal_adapter.yaml --adapter /path/to/adapter.pt
sdxl-animate export-adapter --checkpoint /path/to/train-run/adapter-last.pt --output adapter-export.pt
sdxl-animate prepare-sakugabooru --tags "order:score" --max-posts 10 --output-dir data/sakugabooru
```

`prepare-sakugabooru` downloads video posts, detects shot boundaries with TransNetV2 by default
(`--scene-backend pyscenedetect` is available as a fallback), extracts clip frame folders, and
uses `wdtagger` on each clip's middle frame to write SD-style captions into
`data/sakugabooru/manifest.jsonl`.

## Dataset Manifest

Training expects JSONL or CSV rows. Each row should include:

- `path` or `frames_dir`: directory of image frames, or a video path when `imageio` is installed.
- `prompt` or `caption`: SDXL text conditioning.
- optional `fps`, `start_frame`, `end_frame`.

See `examples/manifest.jsonl`.

## Notes

- Checkpoint support is intentionally SDXL-compatible only: Diffusers directories or SDXL single-file safetensors/ckpt files.
- CUDA is the intended production training target. Apple Silicon/MPS is best used for config validation and tiny smoke/debug runs.
- The feature extractor is a Mini ViT tokenizer with an enforced 32x element-budget compression target.
