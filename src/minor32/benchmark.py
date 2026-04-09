from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_metrics_payload(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def aggregate_metrics(paths: list[str | Path]) -> tuple[list[str], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    metric_keys: set[str] = set()
    for path in paths:
        payload = load_metrics_payload(path)
        summary = payload.get("summary", {})
        row = {
            "run": Path(path).parent.name or Path(path).stem,
            "metrics_path": str(path),
            "input_video": payload.get("input_video", ""),
            "output_video": payload.get("output_video", ""),
        }
        for key, value in summary.items():
            row[key] = value
            metric_keys.add(key)
        rows.append(row)
    ordered_keys = ["run", "frames", "fps", "psnr", "ssim", "input_contrast", "output_contrast", "input_sharpness", "output_sharpness", "input_temporal_delta", "output_temporal_delta"]
    remaining = sorted(metric_keys - set(ordered_keys))
    columns = [column for column in ordered_keys if column in metric_keys or column == "run"]
    columns.extend(remaining)
    return columns, rows


def build_markdown_table(columns: list[str], rows: list[dict[str, Any]], title: str) -> str:
    header = f"# {title}\n\n"
    table_columns = columns or ["run"]
    lines = [
        "| " + " | ".join(table_columns) + " |",
        "| " + " | ".join(["---"] * len(table_columns)) + " |",
    ]
    for row in rows:
        values = []
        for column in table_columns:
            value = row.get(column, "")
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return header + "\n".join(lines) + "\n"


def write_benchmark_outputs(
    metric_paths: list[str | Path],
    json_output: str | Path | None = None,
    markdown_output: str | Path | None = None,
    title: str = "minor32 benchmark",
) -> dict[str, Any]:
    columns, rows = aggregate_metrics(metric_paths)
    payload = {"title": title, "columns": columns, "rows": rows}
    if json_output is not None:
        target = Path(json_output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if markdown_output is not None:
        target = Path(markdown_output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(build_markdown_table(columns, rows, title))
    return payload
