from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True))


def build_demo_markdown(payload: dict[str, Any], title: str) -> str:
    summary = payload.get("summary", {})
    lines = [f"# {title}", "", "## Summary", ""]
    for key, value in summary.items():
        if isinstance(value, float):
            rendered = f"{value:.4f}"
        else:
            rendered = str(value)
        lines.append(f"- {key}: {rendered}")
    lines.extend(
        [
            "",
            "## Pipeline",
            "",
            f"- input_video: {payload.get('input_video', 'n/a')}",
            f"- output_video: {payload.get('output_video', 'n/a')}",
            f"- mode: {payload.get('pipeline', {}).get('mode', 'n/a')}",
            f"- temporal_alpha: {payload.get('pipeline', {}).get('temporal_alpha', 'n/a')}",
            f"- enable_desnow: {payload.get('pipeline', {}).get('enable_desnow', False)}",
        ]
    )
    return "\n".join(lines) + "\n"


def write_markdown(path: str | Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
