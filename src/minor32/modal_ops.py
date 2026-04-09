from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from minor32.config import load_experiment_config


@dataclass(slots=True)
class ModalCommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str

    def ensure_success(self) -> "ModalCommandResult":
        if self.returncode != 0:
            raise RuntimeError(self.stderr.strip() or self.stdout.strip() or "Modal command failed")
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "command": self.command,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def run_modal_command(command: list[str], workdir: str | Path | None = None) -> ModalCommandResult:
    completed = subprocess.run(
        command,
        cwd=workdir,
        text=True,
        capture_output=True,
        check=False,
    )
    return ModalCommandResult(
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def stage_result_remote_path(config_path: str | Path, stage: str) -> str:
    experiment = load_experiment_config(config_path)
    return f"/{experiment.name}/{stage}_result.json"


def parse_modal_run_artifact_path(stdout: str) -> str | None:
    for line in reversed(stdout.splitlines()):
        candidate = line.strip()
        if candidate.startswith("/artifacts/"):
            return candidate
    return None


def modal_run_stage(
    config_path: str | Path,
    stage: str,
    modal_file: str | Path = "modal_app.py",
    workdir: str | Path | None = None,
) -> dict[str, object]:
    command = ["modal", "run", str(modal_file), "--config", str(config_path), "--stage", stage]
    result = run_modal_command(command, workdir=workdir).ensure_success()
    return {
        **result.to_dict(),
        "artifact_path": parse_modal_run_artifact_path(result.stdout),
        "stage_result_remote_path": stage_result_remote_path(config_path, stage),
    }


def modal_volume_put(
    volume_name: str,
    local_path: str | Path,
    remote_path: str,
    *,
    workdir: str | Path | None = None,
) -> ModalCommandResult:
    command = ["modal", "volume", "put", volume_name, str(local_path), remote_path]
    return run_modal_command(command, workdir=workdir).ensure_success()


def modal_volume_get(
    volume_name: str,
    remote_path: str,
    local_path: str | Path,
    *,
    workdir: str | Path | None = None,
) -> ModalCommandResult:
    target = Path(local_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = ["modal", "volume", "get", volume_name, remote_path, str(target)]
    return run_modal_command(command, workdir=workdir).ensure_success()


def modal_volume_ls(
    volume_name: str,
    remote_path: str = "/",
    *,
    workdir: str | Path | None = None,
) -> ModalCommandResult:
    command = ["modal", "volume", "ls", volume_name, remote_path]
    return run_modal_command(command, workdir=workdir).ensure_success()


def write_modal_result(path: str | Path, payload: dict[str, object]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True))
