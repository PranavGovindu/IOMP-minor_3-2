from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class UpstreamRepoSpec:
    key: str
    repo_url: str
    repo_ref: str
    install_commands: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    notes: str = ""


UPSTREAM_REPOS: dict[str, UpstreamRepoSpec] = {
    "dehazeformer": UpstreamRepoSpec(
        key="dehazeformer",
        repo_url="https://github.com/IDKiro/DehazeFormer.git",
        repo_ref="5af7c34d6f8e0784a88a2132a7add296bf99ca9c",
        install_commands=(
            (
                "python",
                "-m",
                "pip",
                "install",
                "pytorch-msssim",
                "tensorboardx",
                "timm",
                "tqdm",
            ),
        ),
        notes="Official DehazeFormer repository pinned to the inspected revision, with OpenCV handled by the base runtime to avoid the upstream wheel conflict on Python 3.11.",
    ),
    "map_net": UpstreamRepoSpec(
        key="map_net",
        repo_url="https://github.com/jiaqixuac/MAP-Net.git",
        repo_ref="39ac843d15a1a1fff91e08b530fd5dfb89b514db",
        install_commands=(
            ("python", "-m", "pip", "install", "openmim"),
            ("mim", "install", "mmcv-full"),
            ("python", "-m", "pip", "install", "-e", "."),
        ),
        notes="Official MAP-Net repository pinned for HazeWorld reproduction. Uses the MMEditing/MMCV install path.",
    ),
    "dvd": UpstreamRepoSpec(
        key="dvd",
        repo_url="https://github.com/fanjunkai1/DCL.git",
        repo_ref="4802f45d15a53c49276bebd54f68c58169d71785",
        install_commands=(("python", "-m", "pip", "install", "-r", "requirements.txt"),),
        notes="Driving video dehazing codebase used for the DVD adaptation stage.",
    ),
    "rvsd": UpstreamRepoSpec(
        key="rvsd",
        repo_url="https://github.com/haoyuc/VideoDesnowing.git",
        repo_ref="f53a69cb080b625aaf8e03866d9f6e18b309c13c",
        install_commands=(),
        notes="VideoDesnowing dataset/project page repo. Official training code was not published in the inspected upstream snapshot.",
    ),
}


def list_upstream_repos() -> list[UpstreamRepoSpec]:
    return [UPSTREAM_REPOS[key] for key in sorted(UPSTREAM_REPOS)]


def resolve_upstream_repo(config: dict[str, Any]) -> UpstreamRepoSpec:
    upstream = config.get("upstream") or {}
    key = upstream.get("key")
    if key:
        if key not in UPSTREAM_REPOS:
            raise ValueError(f"Unknown upstream repo key: {key}")
        base = UPSTREAM_REPOS[key]
        repo_url = str(upstream.get("repo_url", base.repo_url))
        repo_ref = str(upstream.get("repo_ref", base.repo_ref))
        install_commands = upstream.get("install_commands")
        if install_commands:
            normalized = tuple(tuple(str(part) for part in command) for command in install_commands)
        else:
            normalized = base.install_commands
        return UpstreamRepoSpec(
            key=base.key,
            repo_url=repo_url,
            repo_ref=repo_ref,
            install_commands=normalized,
            notes=str(upstream.get("notes", base.notes)),
        )
    repo_url = upstream.get("repo_url")
    repo_ref = upstream.get("repo_ref")
    if repo_url and repo_ref:
        install_commands = upstream.get("install_commands") or []
        normalized = tuple(tuple(str(part) for part in command) for command in install_commands)
        return UpstreamRepoSpec(
            key=str(upstream.get("name", "custom")),
            repo_url=str(repo_url),
            repo_ref=str(repo_ref),
            install_commands=normalized,
            notes=str(upstream.get("notes", "")),
        )
    raise ValueError("Config must define upstream.key or upstream.repo_url + upstream.repo_ref")


def run_command(command: list[str], workdir: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=workdir,
        text=True,
        capture_output=True,
        check=False,
    )


def ensure_repo(spec: UpstreamRepoSpec, root: str | Path) -> Path:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    repo_path = root_path / spec.key
    if not repo_path.exists():
        clone = run_command(["git", "clone", spec.repo_url, str(repo_path)])
        if clone.returncode != 0:
            raise RuntimeError(f"git clone failed for {spec.repo_url}: {clone.stderr.strip()}")
    fetch = run_command(["git", "fetch", "--all", "--tags", "--prune"], workdir=repo_path)
    if fetch.returncode != 0:
        raise RuntimeError(f"git fetch failed in {repo_path}: {fetch.stderr.strip()}")
    checkout = run_command(["git", "checkout", spec.repo_ref], workdir=repo_path)
    if checkout.returncode != 0:
        raise RuntimeError(f"git checkout failed in {repo_path}: {checkout.stderr.strip()}")
    return repo_path


def write_repo_metadata(spec: UpstreamRepoSpec, repo_path: str | Path, output_path: str | Path) -> None:
    payload = {
        "key": spec.key,
        "repo_url": spec.repo_url,
        "repo_ref": spec.repo_ref,
        "repo_path": str(repo_path),
        "install_commands": [list(command) for command in spec.install_commands],
        "notes": spec.notes,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True))
