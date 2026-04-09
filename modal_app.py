from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
import modal
import yaml

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

from minor32.reside import prepare_reside_indoor
from minor32.upstream import resolve_upstream_repo

app = modal.App("minor32")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "git-lfs", "ffmpeg", "zip", "unzip")
    .pip_install(
        "huggingface_hub>=0.30.2",
        "modal>=0.73.83",
        "numpy>=1.26,<2",
        "opencv-python-headless==4.10.0.84",
        "PyYAML>=6.0.2",
        "tensorboard>=2.18.0",
        "pillow>=11.1.0",
        "torch==2.5.1",
        "torchvision==0.20.1",
        "torchaudio==2.5.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .add_local_dir("src", remote_path="/root/src", copy=True, ignore=["__pycache__", "*.pyc", "*.egg-info"])
)

ARTIFACTS = modal.Volume.from_name("minor32-artifacts", create_if_missing=True)
CACHE = modal.Volume.from_name("minor32-cache", create_if_missing=True)
DATASETS = modal.Volume.from_name("minor32-datasets", create_if_missing=True)


def _load_config_text(config_path: str) -> dict:
    return yaml.safe_load(Path(config_path).read_text())


def _run(command: list[str], workdir: Path, env: dict[str, str]) -> dict:
    result = subprocess.run(
        command,
        cwd=workdir,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "command": command,
        "working_dir": str(workdir),
    }


def _ensure_upstream_repo(config: dict) -> tuple[dict, Path]:
    spec = resolve_upstream_repo(config)
    upstream_root = Path("/cache/upstream")
    upstream_root.mkdir(parents=True, exist_ok=True)
    repo_path = upstream_root / spec.key
    if not repo_path.exists():
        clone = _run(["git", "clone", spec.repo_url, str(repo_path)], workdir=upstream_root, env=os.environ.copy())
        if clone["returncode"] != 0:
            raise RuntimeError(f"git clone failed: {clone['stderr']}")
    fetch = _run(["git", "fetch", "--all", "--tags", "--prune"], workdir=repo_path, env=os.environ.copy())
    if fetch["returncode"] != 0:
        raise RuntimeError(f"git fetch failed: {fetch['stderr']}")
    checkout = _run(["git", "checkout", spec.repo_ref], workdir=repo_path, env=os.environ.copy())
    if checkout["returncode"] != 0:
        raise RuntimeError(f"git checkout failed: {checkout['stderr']}")

    install_results = []
    env = os.environ.copy()
    for command in spec.install_commands:
        result = _run(list(command), workdir=repo_path, env=env)
        install_results.append(result)
        if result["returncode"] != 0:
            raise RuntimeError(f"install command failed for {spec.key}: {result['stderr']}")
    CACHE.commit()
    return {
        "key": spec.key,
        "repo_url": spec.repo_url,
        "repo_ref": spec.repo_ref,
        "repo_path": str(repo_path),
        "install_results": install_results,
    }, repo_path


def _stage_command(config: dict, stage: str) -> list[str]:
    stage_config = (config.get("stages") or {}).get(stage) or {}
    command = stage_config.get("command")
    if command:
        return [str(part) for part in command]
    remote_job = config.get("remote_job") or {}
    entrypoint = remote_job.get("entrypoint") or []
    if entrypoint:
        return [str(part) for part in entrypoint]
    raise ValueError(f"Config {config.get('name', '<unnamed>')} is missing a command for stage '{stage}'")


def _run_pre_commands(config: dict, stage: str, repo_path: Path, env: dict[str, str]) -> list[dict]:
    stage_config = (config.get("stages") or {}).get(stage) or {}
    commands = stage_config.get("pre_commands") or []
    results = []
    for command in commands:
        result = _run([str(part) for part in command], workdir=repo_path, env=env)
        results.append(result)
        if result["returncode"] != 0:
            raise RuntimeError(f"pre_command failed for stage {stage}: {result['stderr']}")
    return results


def _prepare_dataset_links(config: dict, repo_path: Path) -> list[dict[str, str]]:
    remote_job = config.get("remote_job") or {}
    dataset_links = remote_job.get("dataset_links") or {}
    prepared: list[dict[str, str]] = []
    for relative_link, source_path in dataset_links.items():
        link_path = repo_path / str(relative_link)
        source = Path(str(source_path))
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            if link_path.is_symlink() and os.readlink(link_path) == str(source):
                prepared.append({"link": str(link_path), "source": str(source), "status": "existing"})
                continue
            if link_path.is_dir() and not link_path.is_symlink():
                prepared.append({"link": str(link_path), "source": str(source), "status": "directory_present"})
                continue
            link_path.unlink()
        link_path.symlink_to(source)
        prepared.append({"link": str(link_path), "source": str(source), "status": "linked"})
    return prepared


def _run_stage(config: dict, stage: str) -> dict:
    remote_job = config.get("remote_job") or {}
    upstream_metadata, repo_path = _ensure_upstream_repo(config)
    dataset_links = _prepare_dataset_links(config, repo_path)
    stage_config = (config.get("stages") or {}).get(stage) or {}
    relative_workdir = str(stage_config.get("workdir", remote_job.get("working_dir", ".")))
    working_dir = repo_path if relative_workdir in {".", "./"} else repo_path / relative_workdir
    entrypoint = _stage_command(config, stage)
    env = os.environ.copy()
    env.update({str(key): str(value) for key, value in (remote_job.get("env") or {}).items()})
    env.setdefault("MINOR32_DATASETS_ROOT", "/datasets")
    env.setdefault("MINOR32_ARTIFACTS_ROOT", "/artifacts")
    env.setdefault("MINOR32_UPSTREAM_ROOT", str(repo_path))
    pre_commands = _run_pre_commands(config, stage, repo_path, env)
    result = _run(entrypoint, workdir=working_dir, env=env)
    return {
        "stage": stage,
        "name": config["name"],
        "description": config.get("description", ""),
        "upstream": upstream_metadata,
        "dataset_links": dataset_links,
        "pre_commands": pre_commands,
        "result": result,
        "resources": remote_job.get("resources", {}),
        "env": {key: env[key] for key in sorted(env) if key.startswith("MINOR32_")},
    }


def _write_stage_result(config: dict, stage: str) -> str:
    result = _run_stage(config, stage)
    target = Path("/artifacts") / config["name"] / f"{stage}_result.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2))
    ARTIFACTS.commit()
    if result["result"]["returncode"] != 0:
        raise RuntimeError(f"{stage} failed for {config['name']}; see {target}")
    return str(target)


def _find_dataset_output_path(config: dict, dataset_name: str) -> Path:
    remote_job = config.get("remote_job") or {}
    dataset_links = remote_job.get("dataset_links") or {}
    target = None
    for source_path in dataset_links.values():
        source = Path(str(source_path))
        if source.name == dataset_name:
            target = source
            break
    if target is None:
        target = Path("/datasets") / dataset_name
    target.mkdir(parents=True, exist_ok=True)
    return target


def _count_files(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for path in root.rglob("*") if path.is_file())


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=60 * 60 * 6,
    volumes={"/artifacts": ARTIFACTS, "/cache": CACHE, "/datasets": DATASETS},
)
def prepare_reside_dataset(config_text: str) -> str:
    config = yaml.safe_load(config_text)
    name = str(config["name"])
    downloads_root = Path("/cache/downloads/reside")
    downloads_root.mkdir(parents=True, exist_ok=True)
    print(f"[modal] prepare-reside start name={name}", flush=True)

    indoor_repo = "desonglll/reside-indoor"
    sots_repo = "desonglll/reside-SOTS"
    indoor_files = ["reside-indoor.z01", "reside-indoor.z02", "reside-indoor.zip"]
    local_indoor_files = []
    for filename in indoor_files:
        print(f"[modal] downloading {indoor_repo}:{filename}", flush=True)
        local_indoor_files.append(
            hf_hub_download(
                repo_id=indoor_repo,
                repo_type="dataset",
                filename=filename,
                local_dir=downloads_root / "reside-indoor",
                local_dir_use_symlinks=False,
            )
        )
    print(f"[modal] downloading {sots_repo}:SOTS.zip", flush=True)
    sots_zip = hf_hub_download(
        repo_id=sots_repo,
        repo_type="dataset",
        filename="SOTS.zip",
        local_dir=downloads_root / "sots",
        local_dir_use_symlinks=False,
    )

    output_root = _find_dataset_output_path(config, "RESIDE-IN")
    print(f"[modal] output root {output_root}", flush=True)
    prep = prepare_reside_indoor(
        parts_dir=Path(local_indoor_files[0]).parent,
        work_dir=downloads_root / "work",
        output_root=output_root,
        sots_zip=sots_zip,
    )
    print(f"[modal] dataset prepared at {prep.output_root}", flush=True)

    summary = {
        "stage": "prepare-reside",
        "name": name,
        "dataset_root": str(output_root),
        "combined_zip": str(prep.combined_zip),
        "extracted_root": str(prep.extracted_root),
        "downloaded_files": [str(path) for path in local_indoor_files] + [str(sots_zip)],
        "train_gt_count": _count_files(output_root / "train" / "GT"),
        "train_hazy_count": _count_files(output_root / "train" / "hazy"),
        "test_gt_count": _count_files(output_root / "test" / "GT"),
        "test_hazy_count": _count_files(output_root / "test" / "hazy"),
    }

    target = Path("/artifacts") / name / "prepare-reside_result.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2))
    CACHE.commit()
    DATASETS.commit()
    ARTIFACTS.commit()
    print(f"[modal] wrote summary {target}", flush=True)
    return str(target)


@app.function(
    image=image,
    gpu="H200:4",
    cpu=32,
    memory=131072,
    timeout=60 * 60 * 12,
    volumes={"/artifacts": ARTIFACTS, "/cache": CACHE, "/datasets": DATASETS},
)
def run_train_job(config_text: str) -> str:
    config = yaml.safe_load(config_text)
    return _write_stage_result(config, "train")


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=16384,
    timeout=60 * 60 * 3,
    volumes={"/artifacts": ARTIFACTS, "/cache": CACHE, "/datasets": DATASETS},
)
def run_infer_job(config_text: str) -> str:
    config = yaml.safe_load(config_text)
    return _write_stage_result(config, "infer")


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=16384,
    timeout=60 * 60 * 4,
    volumes={"/artifacts": ARTIFACTS, "/cache": CACHE, "/datasets": DATASETS},
)
def run_eval_job(config_text: str) -> str:
    config = yaml.safe_load(config_text)
    return _write_stage_result(config, "eval")


@app.local_entrypoint()
def main(config: str, stage: str = "train") -> None:
    config_payload = _load_config_text(config)
    config_text = yaml.safe_dump(config_payload)
    if stage == "prepare-reside":
        result = prepare_reside_dataset.remote(config_text)
    elif stage == "train":
        result = run_train_job.remote(config_text)
    elif stage == "eval":
        result = run_eval_job.remote(config_text)
    elif stage == "infer":
        result = run_infer_job.remote(config_text)
    else:
        raise ValueError("stage must be 'prepare-reside', 'train', 'eval', or 'infer'")
    print(result)
