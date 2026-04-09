from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ResidePrepResult:
    combined_zip: Path
    extracted_root: Path
    output_root: Path


def _run(command: list[str], cwd: str | Path | None = None) -> None:
    completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or f"Command failed: {command}")


def combine_split_zip(base_zip: str | Path, output_zip: str | Path) -> Path:
    base = Path(base_zip)
    target = Path(output_zip)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[reside] combining split zip {base} -> {target}", flush=True)
    _run(["zip", "-s", "0", str(base), "--out", str(target)])
    return target


def extract_zip(zip_path: str | Path, destination: str | Path) -> Path:
    archive = Path(zip_path)
    target = Path(destination)
    if target.exists():
        print(f"[reside] clearing existing extract dir {target}", flush=True)
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    print(f"[reside] extracting {archive} -> {target}", flush=True)
    _run(["unzip", "-oq", str(archive), "-d", str(target)])
    return target


def _resolve_dataset_root(extracted_root: Path, expected_name: str) -> Path:
    direct = extracted_root / expected_name
    if direct.exists():
        return direct
    matches = [candidate for candidate in extracted_root.rglob(expected_name) if candidate.is_dir()]
    if matches:
        return sorted(matches, key=lambda path: len(path.parts))[0]
    raise RuntimeError(f"Expected extracted dataset root named {expected_name} under {extracted_root}")


def _find_first_existing(root: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        candidate = root / name
        if candidate.exists():
            return candidate
    return None


def _lookup_gt_path(gt_dir: Path, hazy_name: str) -> Path:
    hazy_path = Path(hazy_name)
    direct = gt_dir / hazy_path.name
    if direct.exists():
        return direct

    stem = hazy_path.stem
    prefix = stem.split("_", 1)[0]
    suffix = hazy_path.suffix
    for candidate_name in (f"{prefix}{suffix}", prefix):
        candidate = gt_dir / candidate_name
        if candidate.exists():
            return candidate

    matches = sorted(gt_dir.glob(f"{prefix}.*"))
    if matches:
        return matches[0]
    raise RuntimeError(f"Could not find GT image for hazy file {hazy_name} under {gt_dir}")


def _copy_split(source_split: Path, output_root: Path, split_name: str) -> None:
    gt_dir = _find_first_existing(source_split, ("GT", "gt"))
    hazy_dir = _find_first_existing(source_split, ("hazy", "haze", "input"))
    if gt_dir is None or hazy_dir is None:
        raise RuntimeError(f"Could not find GT/hazy directories under {source_split}")
    target_split = output_root / split_name
    target_gt_dir = target_split / "GT"
    target_hazy_dir = target_split / "hazy"
    target_gt_dir.mkdir(parents=True, exist_ok=True)
    target_hazy_dir.mkdir(parents=True, exist_ok=True)

    hazy_files = sorted(path for path in hazy_dir.iterdir() if path.is_file())
    print(
        f"[reside] copying split={split_name} from {source_split} with {len(hazy_files)} hazy files",
        flush=True,
    )
    for index, hazy_path in enumerate(hazy_files, start=1):
        target_hazy_path = target_hazy_dir / hazy_path.name
        shutil.copy2(hazy_path, target_hazy_path)

        gt_source = _lookup_gt_path(gt_dir, hazy_path.name)
        target_gt_path = target_gt_dir / hazy_path.name
        shutil.copy2(gt_source, target_gt_path)
        if index == len(hazy_files) or index % 1000 == 0:
            print(
                f"[reside] split={split_name} copied {index}/{len(hazy_files)} pairs",
                flush=True,
            )


def prepare_reside_indoor(
    parts_dir: str | Path,
    work_dir: str | Path,
    output_root: str | Path,
    sots_zip: str | Path | None = None,
) -> ResidePrepResult:
    parts_root = Path(parts_dir)
    work_root = Path(work_dir)
    output = Path(output_root)
    if output.exists():
        print(f"[reside] removing existing output root {output}", flush=True)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    print(f"[reside] preparing RESIDE-IN under {output}", flush=True)
    combined_zip = combine_split_zip(parts_root / "reside-indoor.zip", work_root / "reside-indoor-full.zip")
    extracted_root = extract_zip(combined_zip, work_root / "extracted")

    extracted_dataset_root = _resolve_dataset_root(extracted_root, "reside-indoor")
    print(f"[reside] resolved indoor root {extracted_dataset_root}", flush=True)

    _copy_split(extracted_dataset_root / "train", output, "train")
    _copy_split(extracted_dataset_root / "test", output, "test")

    if sots_zip is not None:
        sots_extract_root = extract_zip(sots_zip, work_root / "sots_extracted")
        sots_root = _resolve_dataset_root(sots_extract_root, "SOTS")
        sots_indoor_root = sots_root / "indoor"
        if sots_indoor_root.exists():
            print(f"[reside] resolved SOTS indoor root {sots_indoor_root}", flush=True)
            _copy_split(sots_indoor_root, output, "test")
        else:
            raise RuntimeError(f"Expected indoor split under {sots_root}")

    return ResidePrepResult(combined_zip=combined_zip, extracted_root=extracted_root, output_root=output)
