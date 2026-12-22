"""Evaluate Cityscapes checkpoints on the public ACDC fog and night splits."""

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.acdc import (
    ACDCDataset,
    ACDCFrame,
    ACDCPair,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    REAL_COUNTS,
    discover_adverse_frames,
    discover_reference_pairs,
)
from src.acdc_cache import (
    FRAME_COLUMNS,
    MODEL_NAMES,
    GRID_METADATA,
    prediction_archive,
)
from src.corruptions import corruption_level, corruption_transform
from src.dataset import IGNORE_INDEX, NUM_CLASSES
from src.inference import predict_logits, read_inference_checkpoint, restore_inference_model
from src.metrics import CITYSCAPES_CLASS_NAMES, calculate_metrics, create_confusion_matrix, update_confusion_matrix
from src.utils import load_yaml, select_device


CORRUPTIONS_PATH = Path(__file__).resolve().parents[1] / "configs" / "corruptions.yaml"


@dataclass(frozen=True)
class EvaluationGroup:
    condition: str
    variant: str
    frames: list[ACDCFrame]
    severity: int = 0
    corruption: str = "clean"
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"synthetic_{self.severity}" if self.severity else self.variant


def _make_groups(
    frames: list[ACDCFrame], pairs: list[ACDCPair] | None,
) -> list[EvaluationGroup]:
    if pairs is None:
        return [
            EvaluationGroup(condition, "real", [f for f in frames if f.condition == condition])
            for condition in REAL_COUNTS
        ]
    config = load_yaml(CORRUPTIONS_PATH)
    groups = []
    for condition, corruption in (("fog", "fog"), ("night", "darkness")):
        selected = [pair for pair in pairs if pair.adverse.condition == condition]
        reference = [pair.reference for pair in selected]
        groups.append(EvaluationGroup(condition, "reference", reference))
        groups.extend(
            EvaluationGroup(
                condition, "synthetic", reference, severity, corruption,
                corruption_level(config, corruption, severity),
            )
            for severity in (1, 2, 3)
        )
        groups.append(EvaluationGroup(condition, "real", [pair.adverse for pair in selected]))
    return groups


def _frame_record(frame: ACDCFrame) -> dict:
    return {
        "condition": frame.condition, "split": frame.split, "frame_key": frame.key,
        "image_id": frame.image_id, "image_path": str(frame.image), "mask_path": str(frame.mask),
    }


def _write_manifest(output: Path, frames: list[ACDCFrame], pairs: list[ACDCPair] | None) -> None:
    if pairs is None:
        records = [_frame_record(frame) for frame in frames]
        path = output / "real_manifest.csv"
    else:
        records = [
            {
                **_frame_record(pair.adverse),
                "reference_image_path": str(pair.reference.image),
                "reference_mask_path": str(pair.reference.mask),
            }
            for pair in pairs
        ]
        path = output / "pairs_manifest.csv"
    pd.DataFrame(records).to_csv(path, index=False)


def _load_model(
    name: str, checkpoint_path: Path, device: torch.device,
) -> tuple[nn.Module, dict, int]:
    if checkpoint_path.name != "best.pt":
        raise ValueError(f"Для {MODEL_NAMES[name]} укажите путь к best.pt: {checkpoint_path}")
    checkpoint = read_inference_checkpoint(checkpoint_path)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"В checkpoint нет сохранённой конфигурации запуска: {checkpoint_path}")
    settings = config.get("model", {})
    if settings.get("name") != name or checkpoint.get("model_name") != name:
        raise ValueError(f"Checkpoint не соответствует модели {MODEL_NAMES[name]}: {checkpoint_path}")
    if config.get("run", {}).get("kind") != "baseline":
        raise ValueError(f"Для {MODEL_NAMES[name]} нужен checkpoint базового запуска: {checkpoint_path}")
    data = config.get("data", {})
    if data.get("num_classes") != NUM_CLASSES or data.get("ignore_index") != IGNORE_INDEX:
        raise ValueError(f"Checkpoint должен использовать 19 Cityscapes trainIds и ignore_index=255: {checkpoint_path}")
    model = restore_inference_model(checkpoint, settings, NUM_CLASSES, device)
    return model, config, int(checkpoint["epoch"])


@torch.inference_mode()
def _evaluate_group(
    model: nn.Module,
    group: EvaluationGroup,
    device: torch.device,
    use_amp: bool,
    batch_size: int,
    num_workers: int,
    output: Path,
    record: dict,
    writer: csv.DictWriter,
    source_root: Path,
) -> torch.Tensor:
    corruption = corruption_transform(group.corruption, group.parameters) if group.severity else None
    loader = DataLoader(
        ACDCDataset(group.frames, corruption),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=list,
    )
    confusion = create_confusion_matrix(NUM_CLASSES, device=device)
    label = f"{MODEL_NAMES[record['model']]} / {group.condition} / {group.name}"
    cache_path = prediction_archive(record["model"], group.condition, group.name)
    (output / cache_path).parent.mkdir(parents=True, exist_ok=True)
    shape = (NUM_CLASSES, INPUT_HEIGHT, INPUT_WIDTH)
    with ZipFile(output / cache_path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for batch_index, batch in enumerate(tqdm(loader, desc=label, unit="батч", leave=False)):
            logits = predict_logits(model, torch.stack([item["image"] for item in batch]), device, use_amp)
            if logits.shape != (len(batch), *shape):
                raise ValueError(f"{label}: ожидались логиты размера {(len(batch), *shape)}, получено {tuple(logits.shape)}.")
            predictions = logits.argmax(dim=1)
            matrices = []
            for item, prediction in zip(batch, predictions, strict=True):
                matrix = create_confusion_matrix(NUM_CLASSES, device=device)
                update_confusion_matrix(matrix, prediction, item["target"], ignore_index=IGNORE_INDEX)
                confusion += matrix
                matrices.append(matrix)

            member = f"{batch_index:05d}.npy"
            with archive.open(member, "w") as buffer:
                np.save(buffer, predictions.to(device="cpu", dtype=torch.uint8).numpy(), allow_pickle=False)
            for index, (item, matrix) in enumerate(zip(batch, torch.stack(matrices).cpu(), strict=True)):
                frame = group.frames[item["index"]]
                score = calculate_metrics(matrix)["miou"]
                writer.writerow({
                    **record, **_frame_record(frame), "miou": score if math.isfinite(score) else "",
                    "image_member": frame.image.relative_to(source_root).as_posix(),
                    "mask_member": frame.mask.relative_to(source_root).as_posix(),
                    "cache_path": cache_path.as_posix(), "cache_member": member, "cache_index": index,
                })
    return confusion.cpu()


def evaluate_acdc(
    acdc_root: Path,
    reference_root: Path | None,
    checkpoints: dict[str, Path],
    output: Path,
    experiment: str,
    *,
    device_name: str = "auto",
    batch_size: int = 8,
    num_workers: int = 0,
) -> Path:
    if experiment not in {"real", "paired"}:
        raise ValueError("Укажите experiment=real или experiment=paired.")
    if set(checkpoints) != set(MODEL_NAMES):
        raise ValueError("Укажите по одному best.pt для U-Net, PSPNet, DeepLabV3+ и SegFormer-B2.")
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size должен быть положительным, num_workers не может быть отрицательным.")
    if output.exists():
        raise FileExistsError(f"Каталог результатов уже существует: {output}")
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Best checkpoint не найден: {path}")

    frames = []
    pairs = None
    if experiment == "paired":
        if reference_root is None:
            raise ValueError("Для парного эксперимента укажите каталог ACDC-Reference.")
        pairs = discover_reference_pairs(acdc_root, reference_root)
    else:
        frames = discover_adverse_frames(acdc_root)
    groups = _make_groups(frames, pairs)
    device = select_device(device_name)
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    per_class = []
    with TemporaryDirectory(prefix=".acdc-", dir=output.parent) as temporary:
        stage = Path(temporary)
        _write_manifest(stage, frames, pairs)
        with (stage / "frame_metrics.csv").open("w", newline="", encoding="utf-8") as frame_csv:
            writer = csv.DictWriter(frame_csv, fieldnames=FRAME_COLUMNS)
            writer.writeheader()
            for model_name in MODEL_NAMES:
                checkpoint_path = checkpoints[model_name]
                model, config, epoch = _load_model(model_name, checkpoint_path, device)
                use_amp = bool(config.get("training", {}).get("mixed_precision", True))
                reference_miou = {}
                for group in groups:
                    key = {
                        "model": model_name, "checkpoint_epoch": epoch, "condition": group.condition,
                        "variant": group.variant, "severity": group.severity,
                    }
                    record = {
                        **key, "checkpoint_path": str(checkpoint_path), "input_variant": group.name,
                        "corruption": group.corruption, "corruption_parameters": json.dumps(group.parameters),
                    }
                    source_root = acdc_root if group.variant == "real" else reference_root
                    confusion = _evaluate_group(
                        model, group, device, use_amp, batch_size, num_workers, stage, record, writer,
                        source_root,
                    )
                    metrics = calculate_metrics(confusion)
                    if not math.isfinite(metrics["miou"]):
                        raise ValueError(f"{model_name} / {group.condition} / {group.name}: нет размеченных пикселей.")
                    matrix_path = Path("confusion_matrices") / model_name / group.condition / f"{group.name}.csv"
                    (stage / matrix_path).parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(
                        confusion.numpy(), index=CITYSCAPES_CLASS_NAMES, columns=CITYSCAPES_CLASS_NAMES,
                    ).to_csv(stage / matrix_path, index_label="target_class")
                    splits = Counter(frame.split for frame in group.frames)
                    row = {
                        **key, "run_name": config["run"]["name"], "checkpoint_path": str(checkpoint_path),
                        "corruption": record["corruption"], "corruption_parameters": record["corruption_parameters"],
                        "train_count": splits["train"], "val_count": splits["val"],
                        "num_images": len(group.frames), "num_valid_pixels": int(confusion.sum()),
                        "miou": metrics["miou"], "macro_dice": metrics["macro_dice"],
                        "pixel_accuracy": metrics["pixel_accuracy"],
                        "confusion_matrix": matrix_path.as_posix(),
                    }
                    if experiment == "paired":
                        if group.variant == "reference":
                            reference_miou[group.condition] = row["miou"]
                        row["reference_miou"] = reference_miou[group.condition]
                        row["miou_drop"] = row["reference_miou"] - row["miou"]
                    summaries.append(row)
                    per_class.extend(
                        {**key, "class_id": i, "class_name": name, "iou": iou}
                        for i, (name, iou) in enumerate(zip(CITYSCAPES_CLASS_NAMES, metrics["iou_per_class"]))
                    )
                del model
        pd.DataFrame(summaries).to_csv(stage / "metrics.csv", index=False)
        pd.DataFrame(per_class).to_csv(stage / "per_class_iou.csv", index=False)
        metadata = {
            **GRID_METADATA, "experiment": experiment,
            "models": list(MODEL_NAMES),
            "frame_counts": {group.condition: len(group.frames) for group in groups if group.variant == "real"},
        }
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Результаты ACDC: {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=("real", "paired"))
    parser.add_argument("--acdc-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    for name in MODEL_NAMES:
        parser.add_argument(f"--{name}-best", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    evaluate_acdc(
        args.acdc_root, args.reference_root,
        {name: getattr(args, f"{name}_best") for name in MODEL_NAMES},
        args.output, args.experiment, device_name=args.device,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
