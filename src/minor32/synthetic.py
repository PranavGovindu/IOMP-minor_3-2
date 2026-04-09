from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class SyntheticDatasetResult:
    root: Path
    train_count: int
    test_count: int


def _make_clear_frame(index: int, size: int) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    gradient = np.linspace(30, 160, size, dtype=np.uint8)
    frame[:, :, 0] = gradient[None, :]
    frame[:, :, 1] = np.roll(gradient, index * 3)[None, :]
    frame[:, :, 2] = np.roll(gradient, index * 5)[:, None]
    cv2.circle(frame, (size // 3, size // 3), size // 6, (40, 210, 80), -1)
    cv2.rectangle(frame, (size // 2, size // 2), (size - 20, size - 40), (240, 220, 70), -1)
    cv2.putText(frame, f"m32-{index:03d}", (20, size - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
    return frame


def _make_hazy_frame(clear: np.ndarray, index: int) -> np.ndarray:
    haze_color = np.full_like(clear, 210)
    mixed = cv2.addWeighted(clear, 0.52, haze_color, 0.48, 0)
    sigma = 3 + (index % 3) * 2
    blurred = cv2.GaussianBlur(mixed, (0, 0), sigmaX=sigma / 2)
    overlay = np.full_like(clear, (index * 7) % 40)
    return cv2.addWeighted(blurred, 0.92, overlay, 0.08, 0)


def create_synthetic_reside_dataset(
    output_root: str | Path,
    train_count: int = 24,
    test_count: int = 8,
    size: int = 256,
) -> SyntheticDatasetResult:
    root = Path(output_root)
    dataset_root = root / "RESIDE-IN"
    for split in ("train", "test"):
        (dataset_root / split / "GT").mkdir(parents=True, exist_ok=True)
        (dataset_root / split / "hazy").mkdir(parents=True, exist_ok=True)

    def emit(split: str, count: int, offset: int) -> None:
        for idx in range(count):
            clear = _make_clear_frame(offset + idx, size)
            hazy = _make_hazy_frame(clear, offset + idx)
            name = f"sample_{offset + idx:03d}.png"
            cv2.imwrite(str(dataset_root / split / "GT" / name), clear)
            cv2.imwrite(str(dataset_root / split / "hazy" / name), hazy)

    emit("train", train_count, 0)
    emit("test", test_count, train_count)
    return SyntheticDatasetResult(root=dataset_root, train_count=train_count, test_count=test_count)
