from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class LocalPipelineConfig:
    mode: str = "dcp"
    temporal_alpha: float = 0.15
    enable_desnow: bool = False
    preserve_audio: bool = False


@dataclass(slots=True)
class RemoteResources:
    gpu: str = "A100-80GB"
    cpu: int = 8
    memory_mb: int = 32768
    timeout_minutes: int = 720


@dataclass(slots=True)
class RemoteJobConfig:
    image_name: str = "minor32-train"
    working_dir: str = "/workspace"
    entrypoint: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    secrets: list[str] = field(default_factory=list)
    dataset_mounts: dict[str, str] = field(default_factory=dict)
    artifact_path: str = "/artifacts"
    resources: RemoteResources = field(default_factory=RemoteResources)


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    description: str
    kind: str
    local_pipeline: LocalPipelineConfig = field(default_factory=LocalPipelineConfig)
    remote_job: RemoteJobConfig | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def _coerce_remote_resources(data: dict[str, Any]) -> RemoteResources:
    return RemoteResources(
        gpu=str(data.get("gpu", "A100-80GB")),
        cpu=int(data.get("cpu", 8)),
        memory_mb=int(data.get("memory_mb", 32768)),
        timeout_minutes=int(data.get("timeout_minutes", 720)),
    )


def _coerce_local_pipeline(data: dict[str, Any]) -> LocalPipelineConfig:
    return LocalPipelineConfig(
        mode=str(data.get("mode", "dcp")),
        temporal_alpha=float(data.get("temporal_alpha", 0.15)),
        enable_desnow=bool(data.get("enable_desnow", False)),
        preserve_audio=bool(data.get("preserve_audio", False)),
    )


def _coerce_remote_job(data: dict[str, Any] | None) -> RemoteJobConfig | None:
    if not data:
        return None
    return RemoteJobConfig(
        image_name=str(data.get("image_name", "minor32-train")),
        working_dir=str(data.get("working_dir", "/workspace")),
        entrypoint=[str(value) for value in data.get("entrypoint", [])],
        env={str(key): str(value) for key, value in data.get("env", {}).items()},
        secrets=[str(value) for value in data.get("secrets", [])],
        dataset_mounts={
            str(key): str(value) for key, value in data.get("dataset_mounts", {}).items()
        },
        artifact_path=str(data.get("artifact_path", "/artifacts")),
        resources=_coerce_remote_resources(data.get("resources", {})),
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text()) or {}
    if "name" not in raw:
        raise ValueError(f"{config_path} is missing required key 'name'")
    if "description" not in raw:
        raise ValueError(f"{config_path} is missing required key 'description'")
    return ExperimentConfig(
        name=str(raw["name"]),
        description=str(raw["description"]),
        kind=str(raw.get("kind", "local_baseline")),
        local_pipeline=_coerce_local_pipeline(raw.get("local_pipeline", {})),
        remote_job=_coerce_remote_job(raw.get("remote_job")),
        raw=raw,
    )
