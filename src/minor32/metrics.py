from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def psnr(reference: np.ndarray, prediction: np.ndarray) -> float:
    reference_f = reference.astype(np.float32)
    prediction_f = prediction.astype(np.float32)
    mse = float(np.mean((reference_f - prediction_f) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def ssim(reference: np.ndarray, prediction: np.ndarray) -> float:
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pred = cv2.cvtColor(prediction, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_ref = cv2.GaussianBlur(ref, (11, 11), 1.5)
    mu_pred = cv2.GaussianBlur(pred, (11, 11), 1.5)
    mu_ref_sq = mu_ref * mu_ref
    mu_pred_sq = mu_pred * mu_pred
    mu_ref_pred = mu_ref * mu_pred
    sigma_ref_sq = cv2.GaussianBlur(ref * ref, (11, 11), 1.5) - mu_ref_sq
    sigma_pred_sq = cv2.GaussianBlur(pred * pred, (11, 11), 1.5) - mu_pred_sq
    sigma_ref_pred = cv2.GaussianBlur(ref * pred, (11, 11), 1.5) - mu_ref_pred
    numerator = (2 * mu_ref_pred + c1) * (2 * sigma_ref_pred + c2)
    denominator = (mu_ref_sq + mu_pred_sq + c1) * (sigma_ref_sq + sigma_pred_sq + c2)
    score = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(score))


def temporal_delta(previous_frame: np.ndarray, current_frame: np.ndarray) -> float:
    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.mean(np.abs(current_gray - previous_gray)))


def sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    return float(laplacian.var())


def contrast(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(gray.std())


def summarize_metrics(samples: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    if not samples:
        return summary
    keys = sorted(samples[0].keys())
    for key in keys:
        values = [sample[key] for sample in samples if key in sample]
        if values:
            summary[key] = float(np.mean(values))
    return summary
