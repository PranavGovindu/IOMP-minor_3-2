from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", required=True, type=str, help="Path to upstream DehazeFormer repo")
    parser.add_argument("--model", default="dehazeformer-s", type=str)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--no_autocast", action="store_false", default=True, help="disable autocast")
    parser.add_argument("--save_dir", default="./saved_models/", type=str)
    parser.add_argument("--data_dir", default="./data/", type=str)
    parser.add_argument("--log_dir", default="./logs/", type=str)
    parser.add_argument("--dataset", default="RESIDE-IN", type=str)
    parser.add_argument("--exp", default="indoor", type=str)
    parser.add_argument(
        "--global-batch-size",
        default=None,
        type=int,
        help="Optional global batch size override. Defaults to upstream config batch_size.",
    )
    parser.add_argument(
        "--epochs-override",
        default=None,
        type=int,
        help="Optional override for upstream epoch count.",
    )
    parser.add_argument(
        "--eval-freq-override",
        default=None,
        type=int,
        help="Optional override for upstream eval frequency.",
    )
    return parser.parse_args()


def _is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def _world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def _is_main_process() -> bool:
    return _rank() == 0


def _setup_upstream(upstream_root: Path) -> tuple[object, object, object]:
    if str(upstream_root) not in sys.path:
        sys.path.insert(0, str(upstream_root))
    from datasets.loader import PairLoader
    from models import dehazeformer_b, dehazeformer_d, dehazeformer_l, dehazeformer_m, dehazeformer_s, dehazeformer_t, dehazeformer_w
    from utils import AverageMeter

    model_registry = {
        "dehazeformer-t": dehazeformer_t,
        "dehazeformer-s": dehazeformer_s,
        "dehazeformer-b": dehazeformer_b,
        "dehazeformer-d": dehazeformer_d,
        "dehazeformer-w": dehazeformer_w,
        "dehazeformer-m": dehazeformer_m,
        "dehazeformer-l": dehazeformer_l,
    }
    return PairLoader, AverageMeter, model_registry


def _load_setting(upstream_root: Path, exp: str, model: str) -> dict:
    setting_filename = upstream_root / "configs" / exp / f"{model}.json"
    if not setting_filename.exists():
        setting_filename = upstream_root / "configs" / exp / "default.json"
    return json.loads(setting_filename.read_text())


def _reduce_mean(value: float, count: int, device: torch.device) -> float:
    if not _is_distributed():
        return value / max(count, 1)
    stats = torch.tensor([value, count], device=device, dtype=torch.float64)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return (stats[0] / stats[1].clamp_min(1)).item()


def _train_one_epoch(
    train_loader: DataLoader,
    network: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    autocast_enabled: bool,
    device: torch.device,
) -> float:
    network.train()
    loss_sum = 0.0
    loss_count = 0

    for batch in train_loader:
        source_img = batch["source"].to(device, non_blocking=True)
        target_img = batch["target"].to(device, non_blocking=True)

        with autocast(autocast_enabled):
            output = network(source_img)
            loss = criterion(output, target_img)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = source_img.size(0)
        loss_sum += loss.item() * batch_size
        loss_count += batch_size

    return _reduce_mean(loss_sum, loss_count, device)


def _validate(val_loader: DataLoader, network: nn.Module, device: torch.device) -> float:
    network.eval()
    psnr_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for batch in val_loader:
            source_img = batch["source"].to(device, non_blocking=True)
            target_img = batch["target"].to(device, non_blocking=True)
            output = network(source_img).clamp_(-1, 1)
            mse_loss = F.mse_loss(
                output * 0.5 + 0.5,
                target_img * 0.5 + 0.5,
                reduction="none",
            ).mean((1, 2, 3))
            psnr = 10 * torch.log10(1 / mse_loss)
            psnr_sum += psnr.sum().item()
            sample_count += psnr.numel()

    return _reduce_mean(psnr_sum, sample_count, device)


def main() -> None:
    args = _parse_args()
    upstream_root = Path(args.upstream_root).resolve()
    PairLoader, _, model_registry = _setup_upstream(upstream_root)

    if _is_distributed():
        torch.cuda.set_device(_local_rank())
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", _local_rank())
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    setting = _load_setting(upstream_root, args.exp, args.model)
    if args.epochs_override is not None:
        setting["epochs"] = args.epochs_override
    if args.eval_freq_override is not None:
        setting["eval_freq"] = args.eval_freq_override

    world_size = _world_size()
    configured_global_batch_size = int(args.global_batch_size or setting["batch_size"])
    if configured_global_batch_size < world_size:
        raise ValueError(
            f"Global batch size {configured_global_batch_size} must be >= world size {world_size}"
        )
    if configured_global_batch_size % world_size != 0:
        raise ValueError(
            f"Global batch size {configured_global_batch_size} must be divisible by world size {world_size}"
        )
    per_rank_batch_size = configured_global_batch_size // world_size

    model_ctor = model_registry[args.model]
    network = model_ctor().to(device)
    if _is_distributed():
        network = DDP(network, device_ids=[_local_rank()], output_device=_local_rank())

    criterion = nn.L1Loss().to(device)
    if setting["optimizer"] == "adam":
        optimizer = torch.optim.Adam(network.parameters(), lr=setting["lr"])
    elif setting["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(network.parameters(), lr=setting["lr"])
    else:
        raise ValueError(f"Unsupported optimizer: {setting['optimizer']}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=setting["epochs"],
        eta_min=setting["lr"] * 1e-2,
    )
    scaler = GradScaler()

    dataset_dir = Path(args.data_dir) / args.dataset
    train_dataset = PairLoader(
        str(dataset_dir),
        "train",
        "train",
        setting["patch_size"],
        setting["edge_decay"],
        setting["only_h_flip"],
    )
    val_dataset = PairLoader(str(dataset_dir), "test", setting["valid_mode"], setting["patch_size"])

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if _is_distributed() else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if _is_distributed() else None

    loader_workers = max(1, args.num_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=per_rank_batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=loader_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=loader_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=per_rank_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=loader_workers,
        pin_memory=True,
        persistent_workers=loader_workers > 0,
    )

    save_dir = Path(args.save_dir) / args.exp
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / f"{args.model}.pth"
    if checkpoint_path.exists():
        raise SystemExit("==> Existing trained model")

    writer = None
    if _is_main_process():
        log_dir = Path(args.log_dir) / args.exp / args.model
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))
        print(
            f"==> Start DDP training model={args.model} world_size={world_size} "
            f"global_batch_size={configured_global_batch_size} per_rank_batch_size={per_rank_batch_size} "
            f"epochs={setting['epochs']}",
            flush=True,
        )

    best_psnr = 0.0
    epoch_iter = range(setting["epochs"] + 1)
    if _is_main_process():
        epoch_iter = tqdm(epoch_iter)

    for epoch in epoch_iter:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = _train_one_epoch(
            train_loader=train_loader,
            network=network,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            autocast_enabled=args.no_autocast,
            device=device,
        )

        if writer is not None:
            writer.add_scalar("train_loss", train_loss, epoch)

        scheduler.step()

        if epoch % setting["eval_freq"] == 0:
            avg_psnr = _validate(val_loader, network, device)
            if writer is not None:
                writer.add_scalar("valid_psnr", avg_psnr, epoch)
                if avg_psnr > best_psnr:
                    best_psnr = avg_psnr
                    state_dict = network.module.state_dict() if isinstance(network, DDP) else network.state_dict()
                    prefixed = {f"module.{key}": value.detach().cpu() for key, value in state_dict.items()}
                    torch.save({"state_dict": prefixed}, checkpoint_path)
                writer.add_scalar("best_psnr", best_psnr, epoch)
                print(
                    f"[epoch {epoch:03d}] train_loss={train_loss:.6f} valid_psnr={avg_psnr:.4f} best_psnr={best_psnr:.4f}",
                    flush=True,
                )

    if writer is not None:
        writer.close()

    if _is_distributed():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
