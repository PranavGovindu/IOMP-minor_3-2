from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(slots=True)
class ManifestResult:
    kind: str
    count: int
    path: Path


def _relative_sort(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda path: str(path).lower())


def build_image_dir_manifest(root: str | Path, output: str | Path) -> ManifestResult:
    root_path = Path(root)
    samples = [
        {"id": path.stem, "image": str(path.relative_to(root_path))}
        for path in _relative_sort([path for path in root_path.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES])
    ]
    return _write_manifest("image_dir", root_path, samples, output)


def build_video_dir_manifest(root: str | Path, output: str | Path) -> ManifestResult:
    root_path = Path(root)
    samples = [
        {"id": path.stem, "video": str(path.relative_to(root_path))}
        for path in _relative_sort([path for path in root_path.rglob("*") if path.suffix.lower() in VIDEO_SUFFIXES])
    ]
    return _write_manifest("video_dir", root_path, samples, output)


def build_image_pairs_manifest(inputs_root: str | Path, targets_root: str | Path, output: str | Path) -> ManifestResult:
    input_root = Path(inputs_root)
    target_root = Path(targets_root)
    target_index = {
        path.stem: path
        for path in _relative_sort([path for path in target_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES])
    }
    samples = []
    for input_path in _relative_sort([path for path in input_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES]):
        target_path = target_index.get(input_path.stem)
        if target_path is None:
            continue
        samples.append(
            {
                "id": input_path.stem,
                "input": str(input_path.relative_to(input_root)),
                "target": str(target_path.relative_to(target_root)),
            }
        )
    metadata_root = Path(".")
    payload = {
        "kind": "image_pairs",
        "inputs_root": str(input_root.resolve()),
        "targets_root": str(target_root.resolve()),
        "count": len(samples),
        "samples": samples,
    }
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return ManifestResult(kind="image_pairs", count=len(samples), path=target)


def _write_manifest(kind: str, root_path: Path, samples: list[dict[str, str]], output: str | Path) -> ManifestResult:
    payload = {
        "kind": kind,
        "root": str(root_path.resolve()),
        "count": len(samples),
        "samples": samples,
    }
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return ManifestResult(kind=kind, count=len(samples), path=target)
