import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dataset_change_aware import XBDChangeAwareDataset
from unet_change_aware import UNetChangeAware

CLASS_NAMES = {
    0: "Background",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed",
}
NUM_CLASSES = 5
DEFAULT_CLASS_WEIGHTS = [0.25, 0.75, 1.50, 1.75, 2.00]


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def git_output(args, cwd):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def get_git_state(cwd):
    head = git_output(["rev-parse", "HEAD"], cwd)
    status = git_output(["status", "--short"], cwd)
    return {
        "head": head,
        "dirty": bool(status) if status is not None else None,
        "status_short": status.splitlines() if status else [],
    }


def set_determinism(seed, deterministic):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as exc:
            return f"torch.use_deterministic_algorithms(True) failed: {exc}"
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return None


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def dice_loss(logits, targets, num_classes=NUM_CLASSES):
    probabilities = torch.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes=num_classes)
    targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
    smooth = 1e-6
    intersection = (probabilities * targets_one_hot).sum(dim=(0, 2, 3))
    denominator = (
        probabilities.sum(dim=(0, 2, 3))
        + targets_one_hot.sum(dim=(0, 2, 3))
    )
    dice = (2 * intersection + smooth) / (denominator + smooth)
    return 1 - dice.mean()


def combined_loss(logits, targets, class_weights, num_classes=NUM_CLASSES):
    ce = F.cross_entropy(logits, targets, weight=class_weights)
    dice = dice_loss(logits, targets, num_classes=num_classes)
    return (0.70 * ce) + (0.30 * dice), ce.detach(), dice.detach()


def update_confusion_matrix(confusion, targets, predictions, num_classes=NUM_CLASSES):
    targets = targets.view(-1).to(torch.int64)
    predictions = predictions.view(-1).to(torch.int64)
    if targets.numel() == 0:
        return confusion
    if torch.any(targets < 0) or torch.any(targets >= num_classes):
        raise ValueError("targets contain values outside [0, num_classes)")
    if torch.any(predictions < 0) or torch.any(predictions >= num_classes):
        raise ValueError("predictions contain values outside [0, num_classes)")
    index = targets * num_classes + predictions
    bincount = torch.bincount(index, minlength=num_classes * num_classes)
    confusion += bincount.reshape(num_classes, num_classes).cpu().numpy().astype(np.int64)
    return confusion


def compute_metrics(confusion, class_names=CLASS_NAMES):
    confusion = np.asarray(confusion, dtype=np.int64)
    num_classes = confusion.shape[0]
    total_pixels = int(confusion.sum())
    correct_pixels = int(np.trace(confusion))
    metrics = []
    for class_id in range(num_classes):
        tp = int(confusion[class_id, class_id])
        fp = int(confusion[:, class_id].sum() - tp)
        fn = int(confusion[class_id, :].sum() - tp)
        precision_den = tp + fp
        recall_den = tp + fn
        union = tp + fp + fn
        precision = tp / precision_den if precision_den > 0 else 0.0
        recall = tp / recall_den if recall_den > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        iou = tp / union if union > 0 else 0.0
        metrics.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou": iou,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": int(confusion[class_id, :].sum()),
                "predicted": int(confusion[:, class_id].sum()),
            }
        )

    def macro_mean(field, class_ids):
        return float(np.mean([metrics[i][field] for i in class_ids]))

    result = {
        "pixel_accuracy": (correct_pixels / total_pixels) if total_pixels > 0 else 0.0,
        "total_pixels": total_pixels,
        "correct_pixels": correct_pixels,
        "per_class": metrics,
        "macro_iou_all_0_4": macro_mean("iou", [0, 1, 2, 3, 4]),
        "macro_iou_foreground_1_4": macro_mean("iou", [1, 2, 3, 4]),
        "macro_iou_damage_2_4": macro_mean("iou", [2, 3, 4]),
        "macro_iou_minority_2_3": macro_mean("iou", [2, 3]),
        "macro_recall_damage_2_4": macro_mean("recall", [2, 3, 4]),
        "macro_recall_minority_2_3": macro_mean("recall", [2, 3]),
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_orientation": "rows=actual_ground_truth, cols=predicted",
    }
    return result


def resolve_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return requested


def ensure_output_dir(path, overwrite):
    if os.path.exists(path):
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {path}. Use a new --run-id or --overwrite."
            )
        # overwrite allowed only for explicit reruns; do not delete recursively
        return
    os.makedirs(path, exist_ok=False)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def write_metrics_csv(path, per_class_rows):
    fieldnames = [
        "class_id",
        "class_name",
        "precision",
        "recall",
        "f1",
        "iou",
        "tp",
        "fp",
        "fn",
        "support",
        "predicted",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_class_rows:
            writer.writerow({k: row[k] for k in fieldnames})


def write_confusion_csv(path, confusion):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted"] + [CLASS_NAMES[i] for i in range(NUM_CLASSES)])
        for i in range(NUM_CLASSES):
            writer.writerow([CLASS_NAMES[i]] + list(confusion[i]))


def evaluate(model, loader, device, class_weights, max_batches=None, num_classes=NUM_CLASSES):
    model.eval()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    total_batches = 0
    total_samples = 0
    start = time.perf_counter()
    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss, _, _ = combined_loss(outputs, targets, class_weights, num_classes=num_classes)
            predictions = torch.argmax(outputs, dim=1)
            confusion = update_confusion_matrix(confusion, targets.cpu(), predictions.cpu(), num_classes)
            total_loss += float(loss.item())
            total_batches += 1
            total_samples += int(targets.size(0))
    metrics = compute_metrics(confusion)
    metrics["loss"] = (total_loss / total_batches) if total_batches > 0 else None
    metrics["batches_evaluated"] = total_batches
    metrics["samples_evaluated"] = total_samples
    metrics["seconds"] = time.perf_counter() - start
    return metrics


def train_one_epoch(model, loader, optimizer, device, class_weights, max_batches=None, num_classes=NUM_CLASSES):
    model.train()
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss = 0.0
    total_batches = 0
    total_samples = 0
    start = time.perf_counter()
    for batch_index, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss, _, _ = combined_loss(outputs, targets, class_weights, num_classes=num_classes)
        loss.backward()
        optimizer.step()
        predictions = torch.argmax(outputs.detach(), dim=1)
        confusion = update_confusion_matrix(confusion, targets.detach().cpu(), predictions.cpu(), num_classes)
        total_loss += float(loss.item())
        total_batches += 1
        total_samples += int(targets.size(0))
    metrics = compute_metrics(confusion)
    metrics["loss"] = (total_loss / total_batches) if total_batches > 0 else None
    metrics["batches_evaluated"] = total_batches
    metrics["samples_evaluated"] = total_samples
    metrics["seconds"] = time.perf_counter() - start
    return metrics


def get_peak_memory_bytes(device):
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    try:
        import psutil  # optional

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def make_loader(dataset, batch_size, shuffle, seed, num_workers):
    generator = make_generator(seed) if shuffle else None
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": False,
    }
    if shuffle:
        kwargs["generator"] = generator
        if num_workers > 0:
            kwargs["worker_init_fn"] = seed_worker
    return DataLoader(**kwargs)


def resolve_path(path, cwd):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(cwd, path))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Step 9.5 reproducible change-aware experiment runner")
    parser.add_argument("--dataset-root", default=r"D:\Projects\Datasets\xBD")
    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--val-csv", default=None)
    parser.add_argument("--split", choices=["val"], default="val", help="Validation split only. Test is intentionally unsupported.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", default=os.path.join("outputs", "experiments_step95"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-wall-clock-seconds", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-checkpoint", action="store_true", help="Save checkpoint inside the run output dir only.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--notes", default="")
    return parser.parse_args(argv)


def run(argv=None):
    args = parse_args(argv)
    cwd = os.getcwd()
    project_root = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

    dataset_root = resolve_path(args.dataset_root, cwd)
    train_csv = resolve_path(args.train_csv, cwd) if args.train_csv else os.path.join(dataset_root, "splits", "train.csv")
    val_csv = resolve_path(args.val_csv, cwd) if args.val_csv else os.path.join(dataset_root, "splits", "val.csv")
    output_root = resolve_path(args.output_root, cwd)

    if args.epochs < 0:
        raise ValueError("epochs must be >= 0")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be > 0")
    for name in ["max_train_batches", "max_val_batches", "max_wall_clock_seconds"]:
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be > 0 when provided")

    run_id = args.run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = os.path.join(output_root, run_id)
    ensure_output_dir(run_dir, overwrite=args.overwrite)

    determinism_warning = set_determinism(args.seed, args.deterministic)
    device = torch.device(resolve_device(args.device))

    config = {
        "run_id": run_id,
        "output_dir": run_dir,
        "dataset_root": dataset_root,
        "train_csv": train_csv,
        "val_csv": val_csv,
        "split_policy": "train/val only; test split is not supported by runner",
        "seed": args.seed,
        "deterministic": args.deterministic,
        "determinism_warning": determinism_warning,
        "device_requested": args.device,
        "device_resolved": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "image_size": args.image_size,
        "num_workers": args.num_workers,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "max_wall_clock_seconds": args.max_wall_clock_seconds,
        "save_checkpoint": args.save_checkpoint,
        "notes": args.notes,
        "model": {
            "name": "UNetChangeAware",
            "in_channels": 9,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "initialization": "default PyTorch/UNetChangeAware module initialization (no checkpoint loaded)",
        },
        "loss": {
            "name": "weighted_cross_entropy_plus_dice",
            "cross_entropy_weight": 0.70,
            "dice_weight": 0.30,
            "class_weights": DEFAULT_CLASS_WEIGHTS,
            "dice_smooth": 1e-6,
        },
        "optimizer": {
            "name": "Adam",
            "lr": args.learning_rate,
        },
        "checkpoint_selection": {
            "production_checkpoint_modified": False,
            "run_checkpoint_path": os.path.join(run_dir, "best_checkpoint.pth") if args.save_checkpoint else None,
            "criteria_logged": [
                "val_loss",
                "macro_iou_minority_2_3",
                "macro_iou_foreground_1_4",
                "macro_iou_damage_2_4",
                "macro_recall_minority_2_3",
                "pixel_accuracy",
            ],
        },
    }

    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "cwd": cwd,
        "git": get_git_state(project_root),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "packages": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        },
        "split_checksums": {
            "train_csv_sha256": sha256_file(train_csv),
            "val_csv_sha256": sha256_file(val_csv),
        },
        "existing_production_checkpoint": {
            "path": os.path.join("ai", "checkpoints", "best_model_change_aware.pth"),
            "sha256": sha256_file(os.path.join(project_root, "ai", "checkpoints", "best_model_change_aware.pth")),
        },
    }

    write_json(os.path.join(run_dir, "config.json"), config)
    write_json(os.path.join(run_dir, "provenance.json"), provenance)

    if args.dry_run:
        summary = {"status": "dry_run", "run_dir": run_dir, "config": config, "provenance": provenance}
        write_json(os.path.join(run_dir, "summary.json"), summary)
        print(json.dumps({"status": "dry_run", "run_dir": run_dir}, indent=2))
        return summary

    train_dataset = XBDChangeAwareDataset(dataset_root, train_csv, image_size=args.image_size)
    val_dataset = XBDChangeAwareDataset(dataset_root, val_csv, image_size=args.image_size)
    train_loader = make_loader(train_dataset, args.batch_size, True, args.seed, args.num_workers)
    val_loader = make_loader(val_dataset, args.batch_size, False, args.seed, args.num_workers)

    model = UNetChangeAware(in_channels=9, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    class_weights = torch.tensor(DEFAULT_CLASS_WEIGHTS, dtype=torch.float32, device=device)

    history = []
    best = None
    wall_start = time.perf_counter()
    stop_reason = "completed"

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        reset_peak_memory(device)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            class_weights,
            max_batches=args.max_train_batches,
            num_classes=NUM_CLASSES,
        )
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            class_weights,
            max_batches=args.max_val_batches,
            num_classes=NUM_CLASSES,
        )
        epoch_seconds = time.perf_counter() - epoch_start
        peak_memory_bytes = get_peak_memory_bytes(device)
        record = {
            "epoch": epoch,
            "epoch_seconds": epoch_seconds,
            "train": train_metrics,
            "val": val_metrics,
            "peak_memory_bytes": peak_memory_bytes,
        }
        history.append(record)

        if args.save_checkpoint:
            is_best = best is None or (val_metrics["loss"] is not None and val_metrics["loss"] < best["val_loss"])
            if is_best:
                checkpoint_path = os.path.join(run_dir, "best_checkpoint.pth")
                best = {
                    "epoch": epoch,
                    "selection_metric": "val_loss_min",
                    "val_loss": val_metrics["loss"],
                    "macro_iou_minority_2_3": val_metrics["macro_iou_minority_2_3"],
                    "macro_iou_foreground_1_4": val_metrics["macro_iou_foreground_1_4"],
                    "pixel_accuracy": val_metrics["pixel_accuracy"],
                    "checkpoint_path": checkpoint_path,
                }
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_metrics["loss"],
                        "val_loss": val_metrics["loss"],
                        "config": config,
                        "selection_metric": "val_loss_min",
                    },
                    checkpoint_path,
                )

        write_json(os.path.join(run_dir, "history.json"), history)
        print(json.dumps({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "val_macro_iou_minority_2_3": val_metrics["macro_iou_minority_2_3"],
            "val_macro_iou_foreground_1_4": val_metrics["macro_iou_foreground_1_4"],
            "val_macro_iou_damage_2_4": val_metrics["macro_iou_damage_2_4"],
            "epoch_seconds": epoch_seconds,
        }, indent=2))

        elapsed = time.perf_counter() - wall_start
        if args.max_wall_clock_seconds is not None and elapsed > args.max_wall_clock_seconds:
            stop_reason = "max_wall_clock_seconds_exceeded"
            break

    final = history[-1] if history else None
    if final is not None:
        write_metrics_csv(os.path.join(run_dir, "val_metrics_final.csv"), final["val"]["per_class"])
        write_confusion_csv(os.path.join(run_dir, "val_confusion_matrix_final.csv"), final["val"]["confusion_matrix"])
        write_metrics_csv(os.path.join(run_dir, "train_metrics_final.csv"), final["train"]["per_class"])
        write_confusion_csv(os.path.join(run_dir, "train_confusion_matrix_final.csv"), final["train"]["confusion_matrix"])

    total_wall_seconds = time.perf_counter() - wall_start
    train_samples = len(train_dataset)
    val_samples = len(val_dataset)
    train_batches_total = len(train_loader)
    val_batches_total = len(val_loader)
    measured_train_batches = final["train"]["batches_evaluated"] if final else 0
    measured_val_batches = final["val"]["batches_evaluated"] if final else 0
    measured_train_seconds = sum(h["train"]["loss"] is not None for h in history)  # placeholder guard
    # estimate from epoch wall-clock proportionally when capped
    estimates = {
        "note": "Estimates only. Based on bounded smoke-test throughput on the same machine/config; not a measured full training run.",
        "train_samples_total": train_samples,
        "val_samples_total": val_samples,
        "train_batches_total": train_batches_total,
        "val_batches_total": val_batches_total,
        "measured_train_batches": measured_train_batches,
        "measured_val_batches": measured_val_batches,
    }
    if final and measured_train_batches > 0 and measured_val_batches > 0:
        epoch_seconds = final["epoch_seconds"]
        train_seconds = final["train"].get("seconds")
        val_seconds = final["val"].get("seconds")
        if train_seconds is not None and val_seconds is not None and measured_train_batches > 0 and measured_val_batches > 0:
            train_sec_est = train_seconds * (train_batches_total / measured_train_batches)
            val_sec_est = val_seconds * (val_batches_total / measured_val_batches)
            full_epoch_est = train_sec_est + val_sec_est
            estimates.update({
                "measured_epoch_seconds": epoch_seconds,
                "measured_train_seconds": train_seconds,
                "measured_val_seconds": val_seconds,
                "estimated_full_train_seconds": train_sec_est,
                "estimated_full_val_seconds": val_sec_est,
                "estimated_full_epoch_seconds": full_epoch_est,
                "estimated_full_epoch_minutes": full_epoch_est / 60,
                "estimated_five_epoch_hours": (full_epoch_est * 5) / 3600,
                "assumptions": [
                    "Linear scaling from capped batches to full split using separate train/val timing",
                    "Same device/load/config as smoke test",
                    "No early stopping, no data/cache warmup effects modeled",
                    "CPU/GPU thermal throttling and background load may change real duration",
                ],
            })
        else:
            # Backward-compatible fallback when per-phase timings are unavailable.
            measured_total_batches = measured_train_batches + measured_val_batches
            train_sec_est = epoch_seconds * (measured_train_batches / measured_total_batches) * (train_batches_total / measured_train_batches)
            val_sec_est = epoch_seconds * (measured_val_batches / measured_total_batches) * (val_batches_total / measured_val_batches)
            full_epoch_est = train_sec_est + val_sec_est
            estimates.update({
                "measured_epoch_seconds": epoch_seconds,
                "estimated_full_epoch_seconds": full_epoch_est,
                "estimated_full_epoch_minutes": full_epoch_est / 60,
                "estimated_five_epoch_hours": (full_epoch_est * 5) / 3600,
                "assumptions": [
                    "Linear scaling from capped batches to full split",
                    "Same device/load/config as smoke test",
                    "No early stopping, no data/cache warmup effects modeled",
                    "CPU/GPU thermal throttling and background load may change real duration",
                ],
            })
    summary = {
        "status": "completed" if stop_reason == "completed" else "stopped",
        "stop_reason": stop_reason,
        "run_dir": run_dir,
        "epochs_completed": len(history),
        "total_wall_seconds": total_wall_seconds,
        "final_epoch": final,
        "best_checkpoint": best,
        "selection_note": "Checkpoint selection metrics are logged only; production checkpoint was not modified.",
        "test_split_used": False,
        "estimates": estimates,
    }
    write_json(os.path.join(run_dir, "summary.json"), summary)
    print(json.dumps({"status": summary["status"], "stop_reason": stop_reason, "run_dir": run_dir}, indent=2))
    return summary


if __name__ == "__main__":
    run()
