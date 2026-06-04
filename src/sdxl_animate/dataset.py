from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .config import DatasetConfig


class VideoManifestDataset(Dataset[dict[str, Any]]):
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.rows = _read_manifest(config.manifest)
        if not self.rows:
            raise ValueError(f"Manifest has no rows: {config.manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        prompt = row.get("prompt") or row.get("caption") or ""
        path_text = row.get("frames_dir") or row.get("path") or ""
        if not path_text:
            raise ValueError(f"Manifest row {index} lacks path/frames_dir.")
        path = Path(path_text)
        frames = _load_frames(path, row)
        frames = _select_clip(frames, self.config.frames_per_clip, self.config.frame_stride)
        tensors = []
        flip = self.config.random_flip and random.random() < 0.5
        for frame_path in frames:
            image = Image.open(frame_path).convert("RGB")
            if flip:
                image = ImageOps.mirror(image)
            tensors.append(_image_to_tensor(image, self.config.resolution, self.config.center_crop))
        return {
            "pixel_values": torch.stack(tensors, dim=0),
            "prompt": prompt,
            "fps": float(row.get("fps", 0) or 0),
            "path": str(path),
        }


def collate_video_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
        "prompt": [item["prompt"] for item in batch],
        "path": [item["path"] for item in batch],
        "fps": torch.tensor([item["fps"] for item in batch], dtype=torch.float32),
    }


def _read_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError("Dataset manifest must be .jsonl or .csv")


def _load_frames(path: Path, row: dict[str, Any]) -> list[Path]:
    if path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        frames = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
    else:
        frames = _extract_video_to_frame_paths(path)
    start = int(row.get("start_frame", 0) or 0)
    end_raw = row.get("end_frame")
    end = int(end_raw) if end_raw not in (None, "") else len(frames)
    frames = frames[start:end]
    if not frames:
        raise ValueError(f"No frames found for {path}")
    return frames


def _select_clip(frames: list[Path], count: int, stride: int) -> list[Path]:
    needed = 1 + (count - 1) * stride
    if len(frames) < needed:
        return [frames[min(i * stride, len(frames) - 1)] for i in range(count)]
    start = random.randint(0, len(frames) - needed)
    return [frames[start + i * stride] for i in range(count)]


def _image_to_tensor(image: Image.Image, resolution: int, center_crop: bool) -> torch.Tensor:
    width, height = image.size
    if center_crop:
        scale = resolution / min(width, height)
        resized = (round(width * scale), round(height * scale))
        image = image.resize(resized, Image.Resampling.BICUBIC)
        left = max(0, (image.width - resolution) // 2)
        top = max(0, (image.height - resolution) // 2)
        image = image.crop((left, top, left + resolution, top + resolution))
    else:
        image = image.resize((resolution, resolution), Image.Resampling.BICUBIC)
    data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = data.view(image.height, image.width, 3).permute(2, 0, 1).float()
    return tensor.div(127.5).sub(1.0)


def _extract_video_to_frame_paths(path: Path) -> list[Path]:
    raise NotImplementedError(
        f"Video file loading is not enabled for {path}. Decode videos to frame folders for v1 manifests."
    )
