"""Evaluate Cityscapes checkpoints on the public ACDC fog and night splits."""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
from src.corruptions import corruption_level, corruption_transform
from src.dataset import IGNORE_INDEX, NUM_CLASSES
from src.inference import predict_logits, read_inference_checkpoint, restore_inference_model
from src.metrics import CITYSCAPES_CLASS_NAMES, calculate_metrics, create_confusion_matrix, update_confusion_matrix
from src.qualitative import save_qualitative_sample, upsert_manifest, write_class_schema
from src.utils import load_yaml, select_device
from src.visualization import rgb_segmentation_components


MODEL_NAMES = {"unet": "U-Net", "pspnet": "PSPNet", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer-B2"}
CONDITION_NAMES = {"fog": "Туман", "night": "Ночь"}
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


@dataclass
class GroupResult:
    metrics: dict
    confusion: torch.Tensor
    example_index: int
    components: dict[str, np.ndarray]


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


def prediction_at_mask_size(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Interpolate class scores to the mask grid before choosing any labels."""
    resized = F.interpolate(
        logits.unsqueeze(0).float(), size=size, mode="bilinear", align_corners=False,
    )
    return resized[0].argmax(dim=0)


@torch.inference_mode()
def _evaluate_group(
    model: nn.Module,
    model_name: str,
    group: EvaluationGroup,
    device: torch.device,
    use_amp: bool,
    batch_size: int,
    num_workers: int,
) -> GroupResult:
    corruption = (
        corruption_transform(group.corruption, group.parameters) if group.severity else None
    )
    loader = DataLoader(
        ACDCDataset(group.frames, corruption),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=list,
    )
    confusion = create_confusion_matrix(NUM_CLASSES, device=device)
    example_index = next(i for i, frame in enumerate(group.frames) if frame.split == "val")
    example = None
    label = f"{MODEL_NAMES[model_name]} / {group.condition} / {group.name}"
    for batch in tqdm(loader, desc=label, unit="батч", leave=False):
        logits = predict_logits(model, torch.stack([item["image"] for item in batch]), device, use_amp)
        for item, image_logits in zip(batch, logits, strict=True):
            target = item["target"]
            prediction = prediction_at_mask_size(image_logits, tuple(target.shape))
            try:
                update_confusion_matrix(confusion, prediction, target, ignore_index=IGNORE_INDEX)
            except ValueError as error:
                raise ValueError(f"{group.frames[item['index']].mask}: {error}") from error
            if item["index"] == example_index:
                height, width = target.shape
                rgb = cv2.resize(item["display_rgb"], (width, height), interpolation=cv2.INTER_LINEAR)
                example = rgb_segmentation_components(
                    rgb.astype(np.float32) / 255.0, target.numpy(), prediction.cpu().numpy(),
                )
    confusion = confusion.cpu()
    metrics = calculate_metrics(confusion)
    if not math.isfinite(float(metrics["miou"])):
        raise ValueError(f"{label}: в группе нет размеченных пикселей.")
    if example is None:
        raise RuntimeError(f"{label}: не удалось подготовить пример из val.")
    return GroupResult(metrics, confusion, example_index, example)


def _export_example(
    root: Path,
    group: EvaluationGroup,
    result: GroupResult,
    config: dict,
    epoch: int,
    experiment: str,
) -> dict[str, np.ndarray]:
    frame = group.frames[result.example_index]
    image_id = frame.image_id if group.variant == "real" else f"{frame.image_id}_ref"
    height, width = result.components["prediction_trainid"].shape
    metadata = {
        "run": config["run"],
        "model": config["model"],
        "checkpoint": {"name": "best.pt", "epoch": epoch},
        "dataset": {
            "name": "ACDC", "split": frame.split, "index": result.example_index, "image_id": image_id,
            "city": "", "sequence": Path(frame.key).parent.name, "frame": frame.image_id.rsplit("_", 1)[-1],
            "image_path": str(frame.image), "mask_path": str(frame.mask),
        },
        "condition": {
            "name": group.corruption, "severity": group.severity or None, "parameters": group.parameters,
        },
        "image_width": width, "image_height": height,
        "model_input_width": INPUT_WIDTH, "model_input_height": INPUT_HEIGHT,
        "acdc_condition": group.condition, "experiment": experiment,
        "variant": group.variant, "frame_key": frame.key,
    }
    row = save_qualitative_sample(
        root, result.example_index, image_id, group.corruption, group.severity or None,
        result.components, metadata,
    )
    upsert_manifest([row], root / "manifest.csv")
    return {
        name: cv2.resize(
            result.components[name], (INPUT_WIDTH, INPUT_HEIGHT), interpolation=interpolation,
        )
        for name, interpolation in (
            ("input", cv2.INTER_LINEAR), ("ground_truth_color", cv2.INTER_NEAREST),
            ("prediction_color", cv2.INTER_NEAREST),
        )
    }


def _save_panel(
    path: Path, title: str, columns: list[str], rows: list[list[np.ndarray]], labels: list[str],
) -> None:
    figure, axes = plt.subplots(
        len(rows), len(columns), figsize=(3 * len(columns), 1.65 * len(rows) + 0.6),
        squeeze=False, layout="constrained",
    )
    try:
        for row, label, row_axes in zip(rows, labels, axes, strict=True):
            for image, axis in zip(row, row_axes, strict=True):
                axis.imshow(image)
                axis.set_axis_off()
            if label:
                row_axes[0].text(
                    -0.02, 0.5, label, transform=row_axes[0].transAxes, ha="right", va="center",
                )
        for heading, axis in zip(columns, axes[0], strict=True):
            axis.set_title(heading)
        figure.suptitle(title)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def _write_panels(output: Path, experiment: str, previews: dict) -> None:
    for condition, models in previews.items():
        name = CONDITION_NAMES[condition]
        if experiment == "real":
            examples = [variants["real"] for variants in models.values()]
            row = [examples[0]["input"], examples[0]["ground_truth_color"]]
            row.extend(example["prediction_color"] for example in examples)
            _save_panel(
                output / "comparisons" / f"{condition}.png",
                f"ACDC. {name}", ["Кадр", "Разметка", *(MODEL_NAMES[k] for k in models)],
                [row], [""],
            )
        else:
            for model, variants in models.items():
                rows = [
                    [example[key] for example in variants.values()]
                    for key in ("input", "ground_truth_color", "prediction_color")
                ]
                _save_panel(
                    output / "comparisons" / condition / f"{model}.png",
                    f"ACDC. {name}, {MODEL_NAMES[model]}",
                    ["Ясный", "Синтетика 1", "Синтетика 2", "Синтетика 3", "Реальный"],
                    rows, ["Кадр", "Разметка", "Предсказание"],
                )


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
    previews: dict = {condition: {} for condition in REAL_COUNTS}
    with TemporaryDirectory(prefix=".acdc-", dir=output.parent) as temporary:
        stage = Path(temporary)
        _write_manifest(stage, frames, pairs)
        for model_name in MODEL_NAMES:
            checkpoint_path = checkpoints[model_name]
            model, config, epoch = _load_model(model_name, checkpoint_path, device)
            use_amp = bool(config.get("training", {}).get("mixed_precision", True))
            reference_miou = {}
            for group in groups:
                result = _evaluate_group(model, model_name, group, device, use_amp, batch_size, num_workers)
                key = {
                    "model": model_name, "checkpoint_epoch": epoch, "condition": group.condition,
                    "variant": group.variant, "severity": group.severity,
                }
                matrix_path = Path("confusion_matrices") / model_name / group.condition / f"{group.name}.csv"
                (stage / matrix_path).parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    result.confusion.numpy(), index=CITYSCAPES_CLASS_NAMES, columns=CITYSCAPES_CLASS_NAMES,
                ).to_csv(stage / matrix_path, index_label="target_class")
                splits = Counter(frame.split for frame in group.frames)
                row = {
                    **key, "run_name": config["run"]["name"], "checkpoint_path": str(checkpoint_path),
                    "corruption": group.corruption, "corruption_parameters": json.dumps(group.parameters),
                    "train_count": splits["train"], "val_count": splits["val"],
                    "num_images": len(group.frames), "num_valid_pixels": int(result.confusion.sum()),
                    "miou": result.metrics["miou"], "macro_dice": result.metrics["macro_dice"],
                    "pixel_accuracy": result.metrics["pixel_accuracy"],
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
                    for i, (name, iou) in enumerate(zip(CITYSCAPES_CLASS_NAMES, result.metrics["iou_per_class"]))
                )
                example_root = stage / "qualitative" / model_name / group.condition
                if not (example_root / "class_schema.json").is_file():
                    write_class_schema(example_root)
                previews[group.condition].setdefault(model_name, {})[group.name] = _export_example(
                    example_root, group, result, config, epoch, experiment,
                )
            del model
        _write_panels(stage, experiment, previews)
        pd.DataFrame(summaries).to_csv(stage / "metrics.csv", index=False)
        pd.DataFrame(per_class).to_csv(stage / "per_class_iou.csv", index=False)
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
