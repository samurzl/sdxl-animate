from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse

from PIL import Image


SAKUGABOORU_BASE_URL = "https://www.sakugabooru.com"
VIDEO_EXTENSIONS = {"mp4", "webm", "mov", "mkv"}
DEFAULT_WD_MODEL = "SmilingWolf/wd-swinv2-tagger-v3"


@dataclass(frozen=True)
class SceneSegment:
    index: int
    start: float
    end: float
    start_frame: int | None = None
    end_frame: int | None = None
    probability: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def middle(self) -> float:
        return self.start + self.duration / 2.0


@dataclass(frozen=True)
class WdCaption:
    text: str
    rating: str | None
    general_tags: list[str]
    character_tags: list[str]


@dataclass(frozen=True)
class PrepareSakugabooruConfig:
    tags: str
    output_dir: Path
    manifest: Path
    metadata: Path
    max_posts: int
    max_clips: int | None
    page: int
    api_limit: int
    scene_backend: str
    scene_threshold: float
    min_duration: float
    max_duration: float | None
    frame_fps: float
    general_threshold: float
    character_threshold: float
    wd_model: str
    include_rating: bool
    keep_clips: bool
    force: bool
    dry_run: bool
    request_sleep: float
    user_agent: str


def prepare_sakugabooru_dataset(config: PrepareSakugabooruConfig) -> list[dict[str, Any]]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = config.output_dir / "videos"
    clips_dir = config.output_dir / "clips"
    frames_root = config.output_dir / "frames"
    middle_root = config.output_dir / "middle_frames"
    for directory in (videos_dir, clips_dir, frames_root, middle_root):
        directory.mkdir(parents=True, exist_ok=True)

    posts = fetch_sakugabooru_posts(
        tags=config.tags,
        max_posts=config.max_posts,
        page=config.page,
        api_limit=config.api_limit,
        user_agent=config.user_agent,
        request_sleep=config.request_sleep,
    )
    if config.dry_run:
        for post in posts:
            print(f"{post['id']}: {post.get('file_url')}")
        return []

    ffmpeg = _find_ffmpeg()
    tagger = WdTagger(
        model_repo=config.wd_model,
        general_threshold=config.general_threshold,
        character_threshold=config.character_threshold,
        include_rating=config.include_rating,
    )

    manifest_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    for post in posts:
        if config.max_clips is not None and len(manifest_rows) >= config.max_clips:
            break
        source_video = download_post_video(
            post,
            videos_dir,
            user_agent=config.user_agent,
            force=config.force,
        )
        segments = detect_scene_segments(
            source_video,
            backend=config.scene_backend,
            threshold=config.scene_threshold,
        )
        segments = filter_segments(
            segments,
            min_duration=config.min_duration,
            max_duration=config.max_duration,
        )
        if not segments:
            print(f"skipping {source_video.name}: no scenes survived duration filters")
            continue

        for segment in segments:
            if config.max_clips is not None and len(manifest_rows) >= config.max_clips:
                break
            clip_id = f"{post['id']}_scene_{segment.index:04d}"
            clip_path = clips_dir / f"{clip_id}.mp4"
            frames_dir = frames_root / clip_id
            middle_frame = middle_root / f"{clip_id}.jpg"

            if config.keep_clips:
                extract_clip(source_video, clip_path, segment, ffmpeg=ffmpeg, force=config.force)
            extract_frames(
                source_video,
                frames_dir,
                segment,
                fps=config.frame_fps,
                ffmpeg=ffmpeg,
                force=config.force,
            )
            extract_middle_frame(
                source_video,
                middle_frame,
                segment,
                ffmpeg=ffmpeg,
                force=config.force,
            )

            caption = tagger.caption(middle_frame)
            row = {
                "frames_dir": str(frames_dir),
                "path": str(clip_path) if config.keep_clips else str(frames_dir),
                "prompt": caption.text,
                "caption": caption.text,
                "fps": config.frame_fps,
                "source": "sakugabooru",
                "source_post_id": post["id"],
                "source_post_url": post_url(post),
                "clip_start": round(segment.start, 3),
                "clip_end": round(segment.end, 3),
                "scene_backend": config.scene_backend,
            }
            manifest_rows.append(row)
            metadata_rows.append(
                {
                    **row,
                    "source_file": str(source_video),
                    "middle_frame": str(middle_frame),
                    "source_tags": split_tags(post.get("tags", "")),
                    "wd_rating": caption.rating,
                    "wd_general_tags": caption.general_tags,
                    "wd_character_tags": caption.character_tags,
                    "scene_start_frame": segment.start_frame,
                    "scene_end_frame": segment.end_frame,
                    "scene_probability": segment.probability,
                }
            )
            print(f"wrote {clip_id}: {caption.text}")

    write_jsonl(config.manifest, manifest_rows)
    write_jsonl(config.metadata, metadata_rows)
    return manifest_rows


def fetch_sakugabooru_posts(
    tags: str,
    max_posts: int,
    page: int = 1,
    api_limit: int = 100,
    user_agent: str = "sdxl-animate/0.1",
    request_sleep: float = 0.5,
) -> list[dict[str, Any]]:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError('Install the ingest extras first: pip install -e ".[ingest]"') from exc

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    posts: list[dict[str, Any]] = []
    current_page = page
    limit = max(1, min(api_limit, 100))
    while len(posts) < max_posts:
        response = session.get(
            urljoin(SAKUGABOORU_BASE_URL, "/post.json"),
            params={"tags": tags, "limit": limit, "page": current_page},
            timeout=60,
        )
        response.raise_for_status()
        page_posts = response.json()
        if not page_posts:
            break
        for post in page_posts:
            if not is_video_post(post):
                continue
            posts.append(post)
            if len(posts) >= max_posts:
                break
        current_page += 1
        if len(posts) < max_posts and request_sleep > 0:
            time.sleep(request_sleep)
    return posts


def is_video_post(post: dict[str, Any]) -> bool:
    url = post_video_url(post)
    if not url:
        return False
    extension = extension_from_url(url) or str(post.get("file_ext", "")).lower().lstrip(".")
    return extension in VIDEO_EXTENSIONS


def post_video_url(post: dict[str, Any]) -> str:
    for key in ("file_url", "sample_url", "jpeg_url"):
        url = post.get(key)
        if isinstance(url, str) and url:
            return url
    return ""


def extension_from_url(url: str) -> str:
    path = urlparse(url).path
    suffix = Path(path).suffix.lower().lstrip(".")
    return suffix


def split_tags(tags: str | Iterable[str]) -> list[str]:
    if isinstance(tags, str):
        return [tag for tag in tags.split() if tag]
    return [str(tag) for tag in tags if str(tag)]


def post_url(post: dict[str, Any]) -> str:
    return urljoin(SAKUGABOORU_BASE_URL, f"/post/show/{post['id']}")


def download_post_video(
    post: dict[str, Any],
    output_dir: Path,
    user_agent: str = "sdxl-animate/0.1",
    force: bool = False,
) -> Path:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError('Install the ingest extras first: pip install -e ".[ingest]"') from exc

    url = post_video_url(post)
    extension = extension_from_url(url) or str(post.get("file_ext", "mp4")).lower().lstrip(".")
    md5 = str(post.get("md5") or "")[:12]
    suffix = f"_{md5}" if md5 else ""
    output_path = output_dir / f"sakugabooru_{post['id']}{suffix}.{extension}"
    if output_path.exists() and not force:
        return output_path

    tmp_path = output_path.with_suffix(output_path.suffix + ".part")
    headers = {"User-Agent": user_agent, "Referer": SAKUGABOORU_BASE_URL}
    with requests.get(url, stream=True, timeout=120, headers=headers) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(output_path)
    return output_path


def detect_scene_segments(
    video_path: Path,
    backend: str = "transnetv2",
    threshold: float = 0.5,
) -> list[SceneSegment]:
    if backend == "transnetv2":
        return detect_scene_segments_transnetv2(video_path, threshold=threshold)
    if backend == "pyscenedetect":
        return detect_scene_segments_pyscenedetect(video_path, threshold=threshold)
    raise ValueError(f"Unknown scene detection backend: {backend}")


def detect_scene_segments_transnetv2(
    video_path: Path,
    threshold: float = 0.5,
) -> list[SceneSegment]:
    try:
        import importlib.resources as resources

        import torch
        from transnetv2_pytorch import TransNetV2
    except ImportError as exc:
        raise RuntimeError('Install the ingest extras first: pip install -e ".[ingest]"') from exc

    model = TransNetV2(device="auto")
    with resources.as_file(
        resources.files("transnetv2_pytorch").joinpath("transnetv2-pytorch-weights.pth")
    ) as weights_path:
        try:
            state_dict = torch.load(weights_path, map_location=model.device, weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location=model.device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        scenes = model.detect_scenes(str(video_path), threshold=threshold)
    segments = [
        SceneSegment(
            index=int(scene.get("shot_id", index + 1)),
            start=_to_seconds(scene.get("start_time", 0.0)),
            end=_to_seconds(scene.get("end_time", 0.0)),
            start_frame=_optional_int(scene.get("start_frame")),
            end_frame=_optional_int(scene.get("end_frame")),
            probability=_optional_float(scene.get("probability")),
        )
        for index, scene in enumerate(scenes)
    ]
    return _ensure_segments(video_path, segments)


def detect_scene_segments_pyscenedetect(
    video_path: Path,
    threshold: float = 3.0,
) -> list[SceneSegment]:
    try:
        from scenedetect import AdaptiveDetector, detect
    except ImportError as exc:
        raise RuntimeError('Install the ingest extras first: pip install -e ".[ingest]"') from exc

    scene_list = detect(str(video_path), AdaptiveDetector(adaptive_threshold=threshold))
    segments: list[SceneSegment] = []
    for index, (start, end) in enumerate(scene_list, start=1):
        segments.append(
            SceneSegment(
                index=index,
                start=start.get_seconds(),
                end=end.get_seconds(),
                start_frame=start.get_frames(),
                end_frame=end.get_frames(),
            )
        )
    return _ensure_segments(video_path, segments)


def _ensure_segments(video_path: Path, segments: list[SceneSegment]) -> list[SceneSegment]:
    segments = [segment for segment in segments if segment.duration > 0]
    if segments:
        return segments
    probe = probe_video(video_path)
    duration = probe.get("duration")
    if duration and duration > 0:
        return [SceneSegment(index=1, start=0.0, end=duration)]
    raise RuntimeError(f"Could not determine any usable scene segments for {video_path}")


def filter_segments(
    segments: Iterable[SceneSegment],
    min_duration: float = 0.25,
    max_duration: float | None = None,
) -> list[SceneSegment]:
    filtered = []
    for segment in segments:
        if segment.duration < min_duration:
            continue
        if max_duration is not None and segment.duration > max_duration:
            continue
        filtered.append(segment)
    return filtered


def extract_clip(
    source: Path,
    output: Path,
    segment: SceneSegment,
    ffmpeg: str,
    force: bool = False,
) -> None:
    if output.exists() and not force:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{segment.start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{segment.duration:.3f}",
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )


def extract_frames(
    source: Path,
    frames_dir: Path,
    segment: SceneSegment,
    fps: float,
    ffmpeg: str,
    force: bool = False,
) -> None:
    if frames_dir.exists() and any(frames_dir.glob("*.jpg")) and not force:
        return
    if frames_dir.exists() and force:
        for frame in frames_dir.glob("*.jpg"):
            frame.unlink()
    frames_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{segment.start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{segment.duration:.3f}",
            "-vf",
            f"fps={fps:g}",
            "-q:v",
            "2",
            str(frames_dir / "%06d.jpg"),
        ]
    )


def extract_middle_frame(
    source: Path,
    output: Path,
    segment: SceneSegment,
    ffmpeg: str,
    force: bool = False,
) -> None:
    if output.exists() and not force:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{segment.middle:.3f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(output),
        ]
    )


class WdTagger:
    def __init__(
        self,
        model_repo: str = DEFAULT_WD_MODEL,
        general_threshold: float = 0.35,
        character_threshold: float = 0.9,
        include_rating: bool = False,
    ) -> None:
        try:
            from wdtagger import Tagger
        except ImportError as exc:
            raise RuntimeError(
                'Install the ingest extras first: pip install -e ".[ingest]"'
            ) from exc

        self.tagger = Tagger(model_repo=model_repo)
        self.general_threshold = general_threshold
        self.character_threshold = character_threshold
        self.include_rating = include_rating

    def caption(self, image_path: Path) -> WdCaption:
        with Image.open(image_path) as image:
            result = self.tagger.tag(
                image,
                general_threshold=self.general_threshold,
                character_threshold=self.character_threshold,
            )
        return normalize_wd_result(result, include_rating=self.include_rating)


def normalize_wd_result(result: Any, include_rating: bool = False) -> WdCaption:
    rating = _string_or_none(getattr(result, "rating", None))
    general_tags = _tag_sequence(getattr(result, "general_tags", None))
    character_tags = _tag_sequence(getattr(result, "character_tags", None))
    if not general_tags and not character_tags:
        all_tags = _tag_sequence(getattr(result, "all_tags", result))
        if rating and all_tags and all_tags[0] == rating:
            all_tags = all_tags[1:]
        general_tags = all_tags
    caption_tags = [*character_tags, *general_tags]
    if include_rating and rating:
        caption_tags.insert(0, rating)
    caption = ", ".join(dedupe_tags(caption_tags))
    return WdCaption(
        text=caption,
        rating=rating,
        general_tags=general_tags,
        character_tags=character_tags,
    )


def dedupe_tags(tags: Iterable[str]) -> list[str]:
    seen = set()
    deduped = []
    for tag in tags:
        cleaned = tag.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
    return deduped


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def probe_video(video_path: Path) -> dict[str, float]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=avg_frame_rate,r_frame_rate",
                "-select_streams",
                "v:0",
                "-of",
                "json",
                str(video_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)
        duration = _optional_float(payload.get("format", {}).get("duration"))
        streams = payload.get("streams", [])
        fps = None
        if streams:
            fps = _parse_fraction(streams[0].get("avg_frame_rate")) or _parse_fraction(
                streams[0].get("r_frame_rate")
            )
        return {k: v for k, v in {"duration": duration, "fps": fps}.items() if v is not None}

    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("ffprobe or imageio-ffmpeg is required to probe videos") from exc
    reader = imageio_ffmpeg.read_frames(str(video_path))
    try:
        metadata = next(reader)
    finally:
        reader.close()
    return {
        "duration": float(metadata.get("duration") or 0),
        "fps": float(metadata.get("fps") or 0),
    }


def _find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("ffmpeg or imageio-ffmpeg is required for clip extraction") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _parse_fraction(value: Any) -> float | None:
    if not isinstance(value, str) or not value or value == "0/0":
        return None
    if "/" not in value:
        return _optional_float(value)
    numerator, denominator = value.split("/", 1)
    num = _optional_float(numerator)
    den = _optional_float(denominator)
    if num is None or den in (None, 0):
        return None
    return num / den


def _to_seconds(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip()
    if not text:
        return 0.0
    if ":" not in text:
        return float(text)
    parts = [float(part) for part in text.split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def _optional_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _tag_sequence(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [tag.strip() for tag in value.split(",") if tag.strip()]
    if isinstance(value, dict):
        return [str(tag) for tag in value.keys()]
    try:
        return [str(tag) for tag in value if str(tag)]
    except TypeError:
        return []


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prepare-sakugabooru",
        description="Download Sakugabooru videos, split scenes, and WD-tag middle frames.",
    )
    parser.add_argument("--tags", default="order:score", help="Sakugabooru tag query.")
    parser.add_argument("--output-dir", default="data/sakugabooru")
    parser.add_argument("--manifest", default=None, help="JSONL manifest path.")
    parser.add_argument("--metadata", default=None, help="JSONL metadata sidecar path.")
    parser.add_argument("--max-posts", type=int, default=20)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--api-limit", type=int, default=100)
    parser.add_argument(
        "--scene-backend",
        choices=("transnetv2", "pyscenedetect"),
        default="transnetv2",
    )
    parser.add_argument("--scene-threshold", type=float, default=0.5)
    parser.add_argument("--min-duration", type=float, default=0.25)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--frame-fps", type=float, default=12.0)
    parser.add_argument("--general-threshold", type=float, default=0.35)
    parser.add_argument("--character-threshold", type=float, default=0.9)
    parser.add_argument("--wd-model", default=DEFAULT_WD_MODEL)
    parser.add_argument("--include-rating", action="store_true")
    parser.add_argument("--keep-clips", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--request-sleep", type=float, default=0.5)
    parser.add_argument("--user-agent", default="sdxl-animate/0.1")
    return parser


def config_from_args(args: argparse.Namespace) -> PrepareSakugabooruConfig:
    output_dir = Path(args.output_dir)
    manifest = Path(args.manifest) if args.manifest else output_dir / "manifest.jsonl"
    metadata = Path(args.metadata) if args.metadata else output_dir / "metadata.jsonl"
    return PrepareSakugabooruConfig(
        tags=args.tags,
        output_dir=output_dir,
        manifest=manifest,
        metadata=metadata,
        max_posts=args.max_posts,
        max_clips=args.max_clips,
        page=args.page,
        api_limit=args.api_limit,
        scene_backend=args.scene_backend,
        scene_threshold=args.scene_threshold,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        frame_fps=args.frame_fps,
        general_threshold=args.general_threshold,
        character_threshold=args.character_threshold,
        wd_model=args.wd_model,
        include_rating=args.include_rating,
        keep_clips=args.keep_clips,
        force=args.force,
        dry_run=args.dry_run,
        request_sleep=args.request_sleep,
        user_agent=args.user_agent,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    rows = prepare_sakugabooru_dataset(config_from_args(args))
    if not args.dry_run:
        print(f"wrote {len(rows)} manifest rows to {config_from_args(args).manifest}")


if __name__ == "__main__":
    main()
