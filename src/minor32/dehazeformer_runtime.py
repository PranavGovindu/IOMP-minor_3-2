from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from minor32.metrics import contrast, psnr, sharpness, ssim, summarize_metrics, temporal_delta
from minor32.pipeline import temporal_smooth
from minor32.upstream import ensure_repo, UPSTREAM_REPOS


@dataclass(slots=True)
class DehazeFormerBundle:
    model_name: str
    checkpoint_path: Path
    upstream_root: Path
    device: str
    network: torch.nn.Module


def _resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dehazeformer_upstream(upstream_root: str | Path | None = None) -> Path:
    if upstream_root is not None:
        path = Path(upstream_root)
        if path.exists():
            return path
    default_root = Path("external")
    return ensure_repo(UPSTREAM_REPOS["dehazeformer"], default_root)


def _load_model_registry(upstream_root: Path) -> dict[str, Any]:
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))
    from models import (
        dehazeformer_b,
        dehazeformer_d,
        dehazeformer_l,
        dehazeformer_m,
        dehazeformer_s,
        dehazeformer_t,
        dehazeformer_w,
    )

    return {
        "dehazeformer-t": dehazeformer_t,
        "dehazeformer-s": dehazeformer_s,
        "dehazeformer-b": dehazeformer_b,
        "dehazeformer-d": dehazeformer_d,
        "dehazeformer-w": dehazeformer_w,
        "dehazeformer-m": dehazeformer_m,
        "dehazeformer-l": dehazeformer_l,
    }


def load_dehazeformer(
    checkpoint_path: str | Path,
    model_name: str = "dehazeformer-s",
    upstream_root: str | Path | None = None,
    device: str | None = None,
) -> DehazeFormerBundle:
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    resolved_upstream = ensure_dehazeformer_upstream(upstream_root).resolve()
    registry = _load_model_registry(resolved_upstream)
    if model_name not in registry:
        raise ValueError(f"Unsupported DehazeFormer variant: {model_name}")

    torch_device = _resolve_device(device)
    network = registry[model_name]().to(torch_device)

    payload = torch.load(checkpoint, map_location=torch_device)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        cleaned[new_key] = value
    network.load_state_dict(cleaned, strict=True)
    network.eval()

    return DehazeFormerBundle(
        model_name=model_name,
        checkpoint_path=checkpoint,
        upstream_root=resolved_upstream,
        device=str(torch_device),
        network=network,
    )


def dehaze_frame(frame_bgr: np.ndarray, bundle: DehazeFormerBundle) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(rgb * 2.0 - 1.0, (2, 0, 1))).unsqueeze(0)
    tensor = tensor.to(bundle.device)

    with torch.no_grad():
        if bundle.device.startswith("cuda"):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = bundle.network(tensor)
        else:
            output = bundle.network(tensor)
        output = output.clamp_(-1, 1)
        output = output * 0.5 + 0.5

    output_rgb = output.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    output_u8 = np.clip(np.round(output_rgb * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(output_u8, cv2.COLOR_RGB2BGR)


def _maybe_preserve_audio(input_path: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    remux_path = output_path.with_name(f"{output_path.stem}.audio{output_path.suffix}")
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(output_path),
        "-i",
        str(input_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        str(remux_path),
    ]
    subprocess.run(command, check=False, capture_output=True)
    if remux_path.exists():
        remux_path.replace(output_path)


def process_video_with_dehazeformer(
    input_path: str | Path,
    output_path: str | Path,
    checkpoint_path: str | Path,
    *,
    model_name: str = "dehazeformer-s",
    upstream_root: str | Path | None = None,
    device: str | None = None,
    temporal_alpha: float = 0.15,
    preserve_audio: bool = True,
    reference_path: str | Path | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    bundle = load_dehazeformer(
        checkpoint_path=checkpoint_path,
        model_name=model_name,
        upstream_root=upstream_root,
        device=device,
    )

    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Unable to open input video: {source}")

    reference_capture = None
    if reference_path is not None:
        reference_capture = cv2.VideoCapture(str(reference_path))
        if not reference_capture.isOpened():
            raise ValueError(f"Unable to open reference video: {reference_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, fps, (width, height))
    previous_output = None
    previous_input = None
    previous_reference = None
    per_frame_metrics: list[dict[str, float]] = []
    frame_count = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            enhanced = dehaze_frame(frame, bundle)
            enhanced = temporal_smooth(previous_output, enhanced, temporal_alpha)
            writer.write(enhanced)

            metrics: dict[str, float] = {
                "input_contrast": contrast(frame),
                "output_contrast": contrast(enhanced),
                "input_sharpness": sharpness(frame),
                "output_sharpness": sharpness(enhanced),
            }
            if previous_output is not None and previous_input is not None:
                metrics["input_temporal_delta"] = temporal_delta(previous_input, frame)
                metrics["output_temporal_delta"] = temporal_delta(previous_output, enhanced)
            if reference_capture is not None:
                ref_ok, ref_frame = reference_capture.read()
                if ref_ok:
                    metrics["psnr"] = psnr(ref_frame, enhanced)
                    metrics["ssim"] = ssim(ref_frame, enhanced)
                    if previous_reference is not None:
                        metrics["reference_temporal_delta"] = temporal_delta(previous_reference, ref_frame)
                    previous_reference = ref_frame
            per_frame_metrics.append(metrics)
            previous_output = enhanced
            previous_input = frame
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        capture.release()
        writer.release()
        if reference_capture is not None:
            reference_capture.release()

    if preserve_audio:
        _maybe_preserve_audio(source, target)

    summary = summarize_metrics(per_frame_metrics)
    summary["frames"] = float(frame_count)
    summary["fps"] = float(fps)
    summary["width"] = float(width)
    summary["height"] = float(height)
    return {
        "input_video": str(source),
        "output_video": str(target),
        "checkpoint": str(bundle.checkpoint_path),
        "upstream_root": str(bundle.upstream_root),
        "pipeline": {
            "mode": "dehazeformer",
            "model_name": bundle.model_name,
            "device": bundle.device,
            "temporal_alpha": float(temporal_alpha),
            "preserve_audio": bool(preserve_audio),
        },
        "summary": summary,
        "frames": per_frame_metrics,
    }


def process_image_with_dehazeformer(
    input_path: str | Path,
    output_path: str | Path,
    checkpoint_path: str | Path,
    *,
    model_name: str = "dehazeformer-s",
    upstream_root: str | Path | None = None,
    device: str | None = None,
    reference_path: str | Path | None = None,
    bundle: DehazeFormerBundle | None = None,
) -> dict[str, Any]:
    local_bundle = bundle or load_dehazeformer(
        checkpoint_path=checkpoint_path,
        model_name=model_name,
        upstream_root=upstream_root,
        device=device,
    )

    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Unable to read input image: {source}")

    enhanced = dehaze_frame(frame, local_bundle)
    if not cv2.imwrite(str(target), enhanced):
        raise ValueError(f"Unable to write output image: {target}")

    metrics: dict[str, float] = {
        "input_contrast": contrast(frame),
        "output_contrast": contrast(enhanced),
        "input_sharpness": sharpness(frame),
        "output_sharpness": sharpness(enhanced),
        "width": float(frame.shape[1]),
        "height": float(frame.shape[0]),
    }

    if reference_path is not None:
        reference_frame = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
        if reference_frame is not None and reference_frame.shape == enhanced.shape:
            metrics["psnr"] = psnr(reference_frame, enhanced)
            metrics["ssim"] = ssim(reference_frame, enhanced)

    return {
        "input_image": str(source),
        "output_image": str(target),
        "checkpoint": str(local_bundle.checkpoint_path),
        "upstream_root": str(local_bundle.upstream_root),
        "pipeline": {
            "mode": "dehazeformer-image",
            "model_name": local_bundle.model_name,
            "device": local_bundle.device,
        },
        "summary": metrics,
    }


def process_image_dir_with_dehazeformer(
    input_root: str | Path,
    output_root: str | Path,
    checkpoint_path: str | Path,
    *,
    model_name: str = "dehazeformer-s",
    upstream_root: str | Path | None = None,
    device: str | None = None,
    patterns: tuple[str, ...] = ("*.png", "*.jpg", "*.jpeg", "*.bmp"),
    recursive: bool = True,
    limit: int | None = None,
    reference_root: str | Path | None = None,
) -> dict[str, Any]:
    source_root = Path(input_root)
    target_root = Path(output_root)
    target_root.mkdir(parents=True, exist_ok=True)
    reference_base = Path(reference_root) if reference_root is not None else None

    bundle = load_dehazeformer(
        checkpoint_path=checkpoint_path,
        model_name=model_name,
        upstream_root=upstream_root,
        device=device,
    )

    image_paths: list[Path] = []
    for pattern in patterns:
        iterator = source_root.rglob(pattern) if recursive else source_root.glob(pattern)
        image_paths.extend(path for path in iterator if path.is_file())
    image_paths = sorted(dict.fromkeys(image_paths))
    if limit is not None:
        image_paths = image_paths[:limit]

    records: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, float]] = []
    for image_path in image_paths:
        relative = image_path.relative_to(source_root)
        output_path = target_root / relative
        ref_path = reference_base / relative if reference_base is not None else None
        result = process_image_with_dehazeformer(
            input_path=image_path,
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            model_name=model_name,
            upstream_root=upstream_root,
            device=device,
            reference_path=ref_path if ref_path is not None and ref_path.exists() else None,
            bundle=bundle,
        )
        records.append(result)
        aggregate_rows.append(result["summary"])

    summary = summarize_metrics(aggregate_rows)
    summary["images"] = float(len(records))

    return {
        "input_root": str(source_root),
        "output_root": str(target_root),
        "checkpoint": str(bundle.checkpoint_path),
        "upstream_root": str(bundle.upstream_root),
        "pipeline": {
            "mode": "dehazeformer-image-dir",
            "model_name": bundle.model_name,
            "device": bundle.device,
            "recursive": bool(recursive),
            "patterns": list(patterns),
        },
        "summary": summary,
        "images": records,
    }
