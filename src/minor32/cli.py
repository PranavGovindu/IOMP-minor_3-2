from __future__ import annotations

import argparse
import json
from glob import glob
from pathlib import Path

from minor32.benchmark import write_benchmark_outputs
from minor32.config import load_experiment_config
from minor32.manifests import (
    build_image_dir_manifest,
    build_image_pairs_manifest,
    build_video_dir_manifest,
)
from minor32.dehazeformer_runtime import process_image_dir_with_dehazeformer
from minor32.modal_ops import (
    modal_run_stage,
    modal_volume_get,
    modal_volume_ls,
    modal_volume_put,
    stage_result_remote_path,
    write_modal_result,
)
from minor32.pipeline import PipelineOptions, process_video
from minor32.reporting import build_demo_markdown, write_json, write_markdown
from minor32.synthetic import create_synthetic_reside_dataset
from minor32.upstream import ensure_repo, list_upstream_repos, resolve_upstream_repo, write_repo_metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minor32", description="Offline video dehazing workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    show_config = subparsers.add_parser("show-config", help="Print a YAML experiment config as JSON.")
    show_config.add_argument("config", help="Path to a YAML config file.")

    list_upstreams = subparsers.add_parser("list-upstreams", help="List pinned upstream repositories.")
    list_upstreams.add_argument("--json", action="store_true", help="Emit JSON instead of text.")

    bootstrap_upstream = subparsers.add_parser("bootstrap-upstream", help="Clone or update the pinned upstream repo for a config.")
    bootstrap_upstream.add_argument("--config", required=True, help="Experiment config that declares the upstream repo.")
    bootstrap_upstream.add_argument("--root", default="external", help="Directory where upstream repos are stored.")
    bootstrap_upstream.add_argument("--metadata-json", help="Optional output path for repo metadata.")

    build_manifest = subparsers.add_parser("build-manifest", help="Create a dataset manifest JSON.")
    build_manifest.add_argument("--kind", required=True, choices=["image_dir", "video_dir", "image_pairs"], help="Manifest kind.")
    build_manifest.add_argument("--root", help="Root directory for image_dir or video_dir manifests.")
    build_manifest.add_argument("--inputs-root", help="Input root for image_pairs manifests.")
    build_manifest.add_argument("--targets-root", help="Target root for image_pairs manifests.")
    build_manifest.add_argument("--output", required=True, help="Manifest output JSON.")

    synth_dataset = subparsers.add_parser("make-synth-dataset", help="Generate a tiny RESIDE-style synthetic dataset.")
    synth_dataset.add_argument("--output-root", required=True, help="Output root directory.")
    synth_dataset.add_argument("--train-count", type=int, default=24, help="Number of synthetic train pairs.")
    synth_dataset.add_argument("--test-count", type=int, default=8, help="Number of synthetic test pairs.")
    synth_dataset.add_argument("--size", type=int, default=256, help="Square image size.")

    infer_video = subparsers.add_parser("infer-video", help="Run the local dehazing baseline on a video.")
    infer_video.add_argument("--input", required=True, help="Path to the input video.")
    infer_video.add_argument("--output", required=True, help="Path to the enhanced output video.")
    infer_video.add_argument("--config", help="Optional YAML config file.")
    infer_video.add_argument("--reference", help="Optional reference video for PSNR/SSIM.")
    infer_video.add_argument("--mode", default="dcp", help="Local enhancement mode.")
    infer_video.add_argument("--temporal-alpha", type=float, default=0.15, help="Blend factor for temporal smoothing.")
    infer_video.add_argument("--desnow", action="store_true", help="Enable the local desnow heuristic.")
    infer_video.add_argument("--preserve-audio", action="store_true", help="Remux audio if ffmpeg is installed.")
    infer_video.add_argument("--metrics-json", help="Write detailed metrics JSON.")
    infer_video.add_argument("--report-md", help="Write a markdown summary.")

    infer_images = subparsers.add_parser("infer-images", help="Run DehazeFormer on an image directory such as RTTS.")
    infer_images.add_argument("--input-dir", required=True, help="Directory containing hazy input images.")
    infer_images.add_argument("--output-dir", required=True, help="Directory where restored images will be written.")
    infer_images.add_argument("--checkpoint", required=True, help="Path to the trained DehazeFormer checkpoint.")
    infer_images.add_argument("--upstream-root", default="external/dehazeformer", help="Path to the DehazeFormer upstream repo.")
    infer_images.add_argument("--model-name", default="dehazeformer-s", help="DehazeFormer variant name.")
    infer_images.add_argument("--device", help='Override device, for example "cpu" or "cuda".')
    infer_images.add_argument("--limit", type=int, help="Optional limit on number of images to process.")
    infer_images.add_argument("--no-recursive", action="store_true", help="Do not recurse into nested folders.")
    infer_images.add_argument("--metrics-json", help="Write detailed image inference JSON.")
    infer_images.add_argument("--report-md", help="Write a markdown summary.")

    benchmark = subparsers.add_parser("build-benchmark", help="Aggregate multiple metrics JSON files into report tables.")
    benchmark.add_argument("--input-glob", required=True, help="Glob for metrics JSON files.")
    benchmark.add_argument("--output-json", help="Optional aggregated JSON output.")
    benchmark.add_argument("--output-md", help="Optional markdown table output.")
    benchmark.add_argument("--title", default="minor32 benchmark", help="Title for the aggregated report.")

    modal_run = subparsers.add_parser("modal-run", help="Submit a Modal stage for a config.")
    modal_run.add_argument("--config", required=True, help="Experiment config.")
    modal_run.add_argument(
        "--stage",
        required=True,
        choices=["prepare-reside", "train", "eval", "infer"],
        help="Stage to run.",
    )
    modal_run.add_argument("--modal-file", default="modal_app.py", help="Path to the Modal app file.")
    modal_run.add_argument("--metadata-json", help="Optional JSON output for the submitted run metadata.")

    volume_put = subparsers.add_parser("volume-put", help="Upload a local file or directory into a Modal volume.")
    volume_put.add_argument("--volume", required=True, help="Modal volume name.")
    volume_put.add_argument("--local-path", required=True, help="Local file or directory to upload.")
    volume_put.add_argument("--remote-path", required=True, help="Destination path inside the volume.")

    volume_get = subparsers.add_parser("volume-get", help="Download a file from a Modal volume.")
    volume_get.add_argument("--volume", required=True, help="Modal volume name.")
    volume_get.add_argument("--remote-path", required=True, help="Path inside the volume.")
    volume_get.add_argument("--local-path", required=True, help="Local output path.")

    volume_ls = subparsers.add_parser("volume-ls", help="List files in a Modal volume.")
    volume_ls.add_argument("--volume", required=True, help="Modal volume name.")
    volume_ls.add_argument("--remote-path", default="/", help="Path inside the volume to list.")

    fetch_stage = subparsers.add_parser("fetch-stage-result", help="Download the standard stage result JSON for a config.")
    fetch_stage.add_argument("--config", required=True, help="Experiment config.")
    fetch_stage.add_argument(
        "--stage",
        required=True,
        choices=["prepare-reside", "train", "eval", "infer"],
        help="Stage whose result JSON to fetch.",
    )
    fetch_stage.add_argument("--volume", default="minor32-artifacts", help="Artifacts volume name.")
    fetch_stage.add_argument("--local-path", required=True, help="Local destination JSON path.")

    scratch_smoke = subparsers.add_parser(
        "run-scratch-smoke",
        help="Create a synthetic dataset from scratch, upload it, then run train and eval on Modal.",
    )
    scratch_smoke.add_argument("--config", default="configs/dehazeformer_t_synth_smoke.yaml", help="Experiment config.")
    scratch_smoke.add_argument("--output-root", required=True, help="Local output directory for generated metadata and results.")
    scratch_smoke.add_argument("--dataset-volume", default="minor32-datasets", help="Modal volume used for datasets.")
    scratch_smoke.add_argument("--artifacts-volume", default="minor32-artifacts", help="Modal volume used for artifacts.")
    scratch_smoke.add_argument("--dataset-remote-path", default="/RESIDE-IN", help="Dataset destination path in the datasets volume.")
    scratch_smoke.add_argument("--train-count", type=int, default=24, help="Synthetic train image count.")
    scratch_smoke.add_argument("--test-count", type=int, default=8, help="Synthetic test image count.")
    scratch_smoke.add_argument("--size", type=int, default=256, help="Synthetic image size.")

    return parser


def _pipeline_options_from_args(args: argparse.Namespace) -> PipelineOptions:
    if args.config:
        experiment = load_experiment_config(args.config)
        return PipelineOptions(
            mode=experiment.local_pipeline.mode,
            temporal_alpha=experiment.local_pipeline.temporal_alpha,
            enable_desnow=experiment.local_pipeline.enable_desnow or args.desnow,
            preserve_audio=experiment.local_pipeline.preserve_audio or args.preserve_audio,
        )
    return PipelineOptions(
        mode=args.mode,
        temporal_alpha=args.temporal_alpha,
        enable_desnow=args.desnow,
        preserve_audio=args.preserve_audio,
    )


def _run_scratch_smoke(
    config_path: str,
    output_root: str,
    dataset_volume: str,
    artifacts_volume: str,
    dataset_remote_path: str,
    train_count: int,
    test_count: int,
    size: int,
) -> dict[str, object]:
    root = Path(output_root)
    dataset_root = root / "synthetic_dataset"
    create_result = create_synthetic_reside_dataset(
        output_root=dataset_root,
        train_count=train_count,
        test_count=test_count,
        size=size,
    )
    upload_result = modal_volume_put(dataset_volume, create_result.root, dataset_remote_path)

    train_submit = modal_run_stage(config_path, "train")
    train_submit_path = root / "train_submit.json"
    write_modal_result(train_submit_path, train_submit)
    train_result_path = root / "train_result.json"
    modal_volume_get(artifacts_volume, stage_result_remote_path(config_path, "train"), train_result_path)

    eval_submit = modal_run_stage(config_path, "eval")
    eval_submit_path = root / "eval_submit.json"
    write_modal_result(eval_submit_path, eval_submit)
    eval_result_path = root / "eval_result.json"
    modal_volume_get(artifacts_volume, stage_result_remote_path(config_path, "eval"), eval_result_path)

    summary = {
        "config": config_path,
        "dataset_root": str(create_result.root),
        "dataset_upload_remote_path": dataset_remote_path,
        "train_count": create_result.train_count,
        "test_count": create_result.test_count,
        "size": size,
        "train_submit_path": str(train_submit_path),
        "train_result_path": str(train_result_path),
        "eval_submit_path": str(eval_submit_path),
        "eval_result_path": str(eval_result_path),
        "dataset_upload_command": upload_result.command,
    }
    write_json(root / "summary.json", summary)
    return summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "show-config":
        experiment = load_experiment_config(args.config)
        print(json.dumps(experiment.raw, indent=2, sort_keys=True))
        return

    if args.command == "list-upstreams":
        payload = [
            {
                "key": spec.key,
                "repo_url": spec.repo_url,
                "repo_ref": spec.repo_ref,
                "install_commands": [list(command) for command in spec.install_commands],
                "notes": spec.notes,
            }
            for spec in list_upstream_repos()
        ]
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            for spec in payload:
                print(f"{spec['key']}: {spec['repo_url']} @ {spec['repo_ref']}")
        return

    if args.command == "bootstrap-upstream":
        experiment = load_experiment_config(args.config)
        spec = resolve_upstream_repo(experiment.raw)
        repo_path = ensure_repo(spec, args.root)
        if args.metadata_json:
            write_repo_metadata(spec, repo_path, args.metadata_json)
        print(str(repo_path))
        return

    if args.command == "build-manifest":
        if args.kind == "image_dir":
            if not args.root:
                raise SystemExit("--root is required for kind=image_dir")
            result = build_image_dir_manifest(args.root, args.output)
        elif args.kind == "video_dir":
            if not args.root:
                raise SystemExit("--root is required for kind=video_dir")
            result = build_video_dir_manifest(args.root, args.output)
        else:
            if not args.inputs_root or not args.targets_root:
                raise SystemExit("--inputs-root and --targets-root are required for kind=image_pairs")
            result = build_image_pairs_manifest(args.inputs_root, args.targets_root, args.output)
        print(json.dumps({"kind": result.kind, "count": result.count, "path": str(result.path)}, indent=2))
        return

    if args.command == "make-synth-dataset":
        result = create_synthetic_reside_dataset(
            output_root=args.output_root,
            train_count=args.train_count,
            test_count=args.test_count,
            size=args.size,
        )
        print(
            json.dumps(
                {
                    "root": str(result.root),
                    "train_count": result.train_count,
                    "test_count": result.test_count,
                },
                indent=2,
            )
        )
        return

    if args.command == "infer-video":
        options = _pipeline_options_from_args(args)
        payload = process_video(
            input_path=args.input,
            output_path=args.output,
            options=options,
            reference_path=args.reference,
        )
        if args.metrics_json:
            write_json(args.metrics_json, payload)
        if args.report_md:
            title = f"minor32 demo report: {Path(args.output).name}"
            write_markdown(args.report_md, build_demo_markdown(payload, title))
        print(json.dumps(payload["summary"], indent=2, sort_keys=True))
        return

    if args.command == "infer-images":
        payload = process_image_dir_with_dehazeformer(
            input_root=args.input_dir,
            output_root=args.output_dir,
            checkpoint_path=args.checkpoint,
            model_name=args.model_name,
            upstream_root=args.upstream_root,
            device=args.device,
            recursive=not args.no_recursive,
            limit=args.limit,
        )
        if args.metrics_json:
            write_json(args.metrics_json, payload)
        if args.report_md:
            title = f"minor32 image inference report: {Path(args.output_dir).name}"
            write_markdown(args.report_md, build_demo_markdown(payload, title))
        print(json.dumps(payload["summary"], indent=2, sort_keys=True))
        return

    if args.command == "build-benchmark":
        metric_paths = sorted(glob(args.input_glob))
        if not metric_paths:
            raise SystemExit(f"No metrics files matched glob: {args.input_glob}")
        payload = write_benchmark_outputs(
            metric_paths=metric_paths,
            json_output=args.output_json,
            markdown_output=args.output_md,
            title=args.title,
        )
        print(json.dumps({"title": payload["title"], "rows": len(payload["rows"])}, indent=2))
        return

    if args.command == "modal-run":
        payload = modal_run_stage(args.config, args.stage, modal_file=args.modal_file)
        if args.metadata_json:
            write_modal_result(args.metadata_json, payload)
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "artifact_path": payload.get("artifact_path"),
                    "stage_result_remote_path": payload.get("stage_result_remote_path"),
                },
                indent=2,
            )
        )
        return

    if args.command == "volume-put":
        result = modal_volume_put(args.volume, args.local_path, args.remote_path)
        print(json.dumps(result.to_dict(), indent=2))
        return

    if args.command == "volume-get":
        result = modal_volume_get(args.volume, args.remote_path, args.local_path)
        print(json.dumps(result.to_dict(), indent=2))
        return

    if args.command == "volume-ls":
        result = modal_volume_ls(args.volume, args.remote_path)
        print(json.dumps(result.to_dict(), indent=2))
        return

    if args.command == "fetch-stage-result":
        remote_path = stage_result_remote_path(args.config, args.stage)
        result = modal_volume_get(args.volume, remote_path, args.local_path)
        print(
            json.dumps(
                {
                    "volume": args.volume,
                    "remote_path": remote_path,
                    "local_path": args.local_path,
                    "returncode": result.returncode,
                },
                indent=2,
            )
        )
        return

    if args.command == "run-scratch-smoke":
        payload = _run_scratch_smoke(
            config_path=args.config,
            output_root=args.output_root,
            dataset_volume=args.dataset_volume,
            artifacts_volume=args.artifacts_volume,
            dataset_remote_path=args.dataset_remote_path,
            train_count=args.train_count,
            test_count=args.test_count,
            size=args.size,
        )
        print(json.dumps(payload, indent=2))
        return

    raise SystemExit(f"Unknown command: {args.command}")
