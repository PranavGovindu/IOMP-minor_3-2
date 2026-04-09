from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from minor32.metrics import contrast, psnr, sharpness, ssim, summarize_metrics, temporal_delta


@dataclass(slots=True)
class PipelineOptions:
    mode: str = "dcp"
    temporal_alpha: float = 0.15
    enable_desnow: bool = False
    preserve_audio: bool = False


def _estimate_atmospheric_light(image: np.ndarray, dark_channel: np.ndarray) -> np.ndarray:
    flat_dark = dark_channel.reshape(-1)
    num_pixels = max(int(flat_dark.size * 0.001), 1)
    indices = np.argpartition(flat_dark, -num_pixels)[-num_pixels:]
    flat_image = image.reshape(-1, 3)
    candidates = flat_image[indices]
    best = candidates[np.argmax(np.sum(candidates, axis=1))]
    return best


def _dark_channel(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    return cv2.erode(min_channel, kernel)


def dehaze_dcp(frame: np.ndarray) -> np.ndarray:
    image = frame.astype(np.float32) / 255.0
    dark = _dark_channel(image, patch_size=15)
    atmospheric_light = _estimate_atmospheric_light(image, dark)
    normalized = image / np.maximum(atmospheric_light.reshape(1, 1, 3), 1e-3)
    transmission = 1.0 - 0.95 * _dark_channel(normalized, patch_size=15)
    transmission = cv2.GaussianBlur(transmission, (0, 0), sigmaX=3)
    transmission = np.clip(transmission, 0.15, 0.95)
    recovered = (image - atmospheric_light.reshape(1, 1, 3)) / transmission[..., None]
    recovered += atmospheric_light.reshape(1, 1, 3)
    recovered = np.clip(recovered, 0.0, 1.0)
    recovered_u8 = (recovered * 255.0).astype(np.uint8)
    lab = cv2.cvtColor(recovered_u8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l)
    enhanced = cv2.merge((enhanced_l, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def desnow_simple(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    saturation = hsv[:, :, 1]
    bright_mask = cv2.inRange(value, 220, 255)
    low_sat_mask = cv2.inRange(saturation, 0, 50)
    mask = cv2.bitwise_and(bright_mask, low_sat_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)
    if np.count_nonzero(mask) == 0:
        return frame
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)


def temporal_smooth(previous_output: np.ndarray | None, current_output: np.ndarray, alpha: float) -> np.ndarray:
    if previous_output is None:
        return current_output
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = cv2.addWeighted(current_output, 1.0 - alpha, previous_output, alpha, 0.0)
    return blended


def enhance_frame(frame: np.ndarray, options: PipelineOptions) -> np.ndarray:
    if options.mode != "dcp":
        raise ValueError(f"Unsupported local enhancement mode: {options.mode}")
    enhanced = dehaze_dcp(frame)
    if options.enable_desnow:
        enhanced = desnow_simple(enhanced)
    return enhanced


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


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    options: PipelineOptions,
    reference_path: str | Path | None = None,
) -> dict[str, Any]:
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
            enhanced = enhance_frame(frame, options)
            enhanced = temporal_smooth(previous_output, enhanced, options.temporal_alpha)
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
    finally:
        capture.release()
        writer.release()
        if reference_capture is not None:
            reference_capture.release()

    if options.preserve_audio:
        _maybe_preserve_audio(source, target)

    summary = summarize_metrics(per_frame_metrics)
    summary["frames"] = float(frame_count)
    summary["fps"] = float(fps)
    summary["width"] = float(width)
    summary["height"] = float(height)
    return {
        "input_video": str(source),
        "output_video": str(target),
        "pipeline": {
            "mode": options.mode,
            "temporal_alpha": options.temporal_alpha,
            "enable_desnow": options.enable_desnow,
            "preserve_audio": options.preserve_audio,
        },
        "summary": summary,
        "frames": per_frame_metrics,
    }
