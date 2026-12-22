"""Render ACDC panels on CPU from an existing evaluation directory."""

import argparse
import json
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.acdc import ACDCFrame, INPUT_HEIGHT, INPUT_WIDTH, prepare_acdc_input
from src.acdc_cache import (
    CONDITION_NAMES,
    FRAME_COLUMNS,
    GRID_METADATA,
    MODEL_NAMES,
    VARIANTS,
    prediction_archive,
)
from src.corruptions import corruption_transform
from src.dataset import NUM_CLASSES, build_resize, read_mask, read_rgb_image
from src.visualization import colorize_mask


CATEGORIES = {"best": "Лучший", "median": "Средний", "worst": "Худший"}
VARIANT_NAMES = {
    "reference": "Ясный", "synthetic_1": "Синтетика 1", "synthetic_2": "Синтетика 2",
    "synthetic_3": "Синтетика 3", "real": "Реальный",
}


def _require_entries(expected, actual, label: str) -> None:
    missing = expected - actual
    if missing:
        sample = ", ".join(map(str, sorted(missing)[:3]))
        raise ValueError(f"{label}: не хватает {len(missing)} записей. Например, {sample}.")


def _read_cache(root: Path, experiment: str) -> pd.DataFrame:
    metadata_path = root / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Нет {metadata_path}. Нужен каталог новой оценки ACDC с полями.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if any(metadata.get(key) != value for key, value in GRID_METADATA.items()):
        raise ValueError(f"{root}: ожидается протокол {GRID_METADATA['protocol']}.")
    if metadata.get("experiment") != experiment or metadata.get("models") != list(MODEL_NAMES):
        raise ValueError(f"{root}: ожидался кэш эксперимента {experiment} для четырёх моделей.")

    manifest = pd.read_csv(root / ("pairs_manifest.csv" if experiment == "paired" else "real_manifest.csv"))
    keys = list(zip(manifest["condition"], manifest["frame_key"], strict=True))
    counts = manifest.groupby("condition").size().to_dict()
    if counts != metadata.get("frame_counts") or len(set(keys)) != len(keys):
        raise ValueError(f"{root}: манифест неполный или содержит повторяющиеся кадры.")
    variants = VARIANTS[experiment]
    frames = pd.read_csv(root / "frame_metrics.csv", float_precision="round_trip")
    _require_entries(set(FRAME_COLUMNS), set(frames.columns), "frame_metrics.csv")
    required_values = [name for name in FRAME_COLUMNS if name != "miou"]
    empty_columns = frames[required_values].isna().any()
    if empty_columns.any():
        raise ValueError(f"В frame_metrics.csv пропущены значения в полях: {', '.join(empty_columns[empty_columns].index)}.")
    identity = ["model", "condition", "frame_key", "input_variant"]
    expected = {(model, c, key, v) for model, (c, key), v in product(MODEL_NAMES, keys, variants)}
    actual = set(frames[identity].itertuples(index=False, name=None))
    _require_entries(expected, actual, "frame_metrics.csv")
    if len(actual) != len(frames) or actual != expected:
        raise ValueError("frame_metrics.csv содержит лишние или повторяющиеся записи.")

    for (model, condition, variant), group in frames.groupby(["model", "condition", "input_variant"]):
        relative = prediction_archive(model, condition, variant)
        if not (group["cache_path"] == relative.as_posix()).all():
            raise ValueError(f"{relative}: неверная ссылка на архив в frame_metrics.csv.")
        with ZipFile(root / relative) as archive:
            members = set(group["cache_member"])
            _require_entries(members, set(archive.namelist()), relative.as_posix())
            for member, batch in group.groupby("cache_member"):
                indices = sorted(batch["cache_index"])
                if indices != list(range(len(indices))):
                    raise ValueError(f"{relative}/{member}: в CSV пропущены или повторяются индексы масок.")
                if archive.getinfo(member).file_size < len(indices) * INPUT_WIDTH * INPUT_HEIGHT:
                    raise ValueError(f"{relative}/{member}: сохранено меньше масок, чем указано в CSV.")
    return frames


def _select_examples(frames: pd.DataFrame) -> list[dict]:
    real = frames.loc[(frames["input_variant"] == "real") & np.isfinite(frames["miou"])]
    ids = sorted(real["image_id"].unique())
    columns = {image_id: i for i, image_id in enumerate(ids)}
    slots = list(product(CONDITION_NAMES, CATEGORIES, MODEL_NAMES))
    costs = np.full((len(slots), len(ids)), np.inf)
    candidates = {}
    for i, (condition, category, model) in enumerate(slots):
        group = real.loc[(real["condition"] == condition) & (real["model"] == model)]
        if len(group) < len(CATEGORIES) or group["image_id"].duplicated().any():
            raise ValueError(f"{MODEL_NAMES[model]} / {CONDITION_NAMES[condition]}: ожидались разные кадры с определённым mIoU.")
        median = float(group["miou"].median())
        target = {"best": group["miou"].max(), "median": median, "worst": group["miou"].min()}[category]
        for frame in group.itertuples(index=False):
            j = columns[frame.image_id]
            costs[i, j] = abs(frame.miou - target)
            candidates[i, j] = {
                "condition": condition, "category": category, "model": model,
                "frame_key": frame.frame_key, "image_id": frame.image_id, "split": frame.split,
                "miou": frame.miou, "median_miou": median,
            }
    try:
        row_ids, col_ids = linear_sum_assignment(costs)
    except ValueError as error:
        raise ValueError("Не хватает разных кадров с определённым mIoU для всех 24 позиций.") from error
    if len(row_ids) != len(slots):
        raise ValueError("Не хватает 24 уникальных кадров с определённым mIoU.")
    return [candidates[i, j] for i, j in zip(row_ids, col_ids, strict=True)]


def _read_original(path: Path, member: str, archive: ZipFile | None, *, rgb: bool) -> np.ndarray:
    if path.is_file():
        return read_rgb_image(path) if rgb else read_mask(path, validate_values=False)
    if archive is None:
        raise FileNotFoundError(f"Исходный файл {path} не найден. Укажите распакованные данные или каталог ZIP ACDC.")
    try:
        data = archive.read(member)
    except KeyError as error:
        raise FileNotFoundError(f"В {archive.filename} не найден исходный файл {member}.") from error
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR if rgb else cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Не удалось прочитать {member} в {archive.filename}.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if rgb else image


def _read_panel_input(
    root: Path, row, data_roots: dict[str, Path | None], archives: dict[str, ZipFile], resize,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kind = "real" if row.input_variant == "real" else "reference"
    data_root = data_roots[kind]
    image_path = Path(row.image_path) if data_root is None else data_root / row.image_member
    mask_path = Path(row.mask_path) if data_root is None else data_root / row.mask_member
    frame = ACDCFrame(row.frame_key, row.condition, row.split, image_path, mask_path)
    transform = corruption_transform(row.corruption, json.loads(row.corruption_parameters)) if row.severity else None
    content, mask = prepare_acdc_input(
        frame,
        _read_original(image_path, row.image_member, archives.get("rgb"), rgb=True),
        _read_original(mask_path, row.mask_member, archives.get(kind), rgb=False),
        resize, transform,
    )
    shape = (INPUT_HEIGHT, INPUT_WIDTH)
    with ZipFile(root / row.cache_path) as archive, archive.open(row.cache_member) as buffer:
        batch = np.load(buffer, allow_pickle=False)
    if (batch.ndim != 3 or batch.shape[1:] != shape or batch.dtype != np.uint8
            or not 0 <= row.cache_index < len(batch)):
        raise ValueError(f"Некорректный блок предсказаний {row.cache_path}/{row.cache_member}.")
    prediction = batch[row.cache_index]
    if prediction.max() >= NUM_CLASSES:
        raise ValueError(f"Предсказание содержит недопустимый trainId: {row.cache_path}/{row.cache_member}.")
    return content, colorize_mask(mask), colorize_mask(prediction)


def _format_miou(score: float) -> str:
    return f"mIoU {score:.2%}" if np.isfinite(score) else "mIoU не определён"


def _save_panel(
    path: Path, title: str, inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], columns: list[str],
) -> None:
    if len(inputs) == 1:
        images = [list(inputs[0])]
        labels = ["Кадр", "Эталонная маска", "Предсказание"]
        row_labels = [""]
        title += f" · {columns[0]}"
    else:
        images = list(zip(*inputs, strict=True))
        labels = columns
        row_labels = ["Кадр", "Маска", "Предсказание"]
    figure, axes = plt.subplots(
        len(images), len(labels), figsize=(3.25 * len(labels), 1.75 * len(images) + 0.8),
        squeeze=False, layout="constrained",
    )
    try:
        for image_row, label, axis_row in zip(images, row_labels, axes, strict=True):
            for image, axis in zip(image_row, axis_row, strict=True):
                axis.imshow(image, interpolation="nearest")
                axis.set_axis_off()
            if label:
                axis_row[0].text(-0.02, 0.5, label, transform=axis_row[0].transAxes, ha="right", va="center")
        for heading, axis in zip(labels, axes[0], strict=True):
            axis.set_title(heading)
        figure.suptitle(title)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def render_acdc(
    results: Path,
    output: Path,
    experiment: str,
    *,
    acdc_root: Path | None = None,
    reference_root: Path | None = None,
    archives_dir: Path | None = None,
) -> Path:
    if experiment not in VARIANTS:
        raise ValueError("Укажите experiment=real или experiment=paired.")
    if output.exists():
        raise FileExistsError(f"Каталог иллюстраций уже существует: {output}")
    frames = _read_cache(results, experiment)
    selected = _select_examples(frames)
    samples = {
        (row.model, row.condition, row.frame_key, row.input_variant): row
        for row in frames.itertuples(index=False)
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    archive_names = {
        "rgb": "rgb_anon_trainvaltest_fog_night.zip",
        "real": "gt_trainval.zip",
        "reference": "gt_trainval_ref.zip",
    }
    data_roots = {"real": acdc_root, "reference": reference_root}
    resize = build_resize(INPUT_WIDTH, INPUT_HEIGHT)
    with TemporaryDirectory(prefix=".acdc-figures-", dir=output.parent) as temp, ExitStack() as stack:
        stage = Path(temp)
        archives = {}
        if archives_dir is not None:
            for kind, name in archive_names.items():
                path = archives_dir / name
                if path.is_file() and (kind != "reference" or experiment == "paired"):
                    archives[kind] = stack.enter_context(ZipFile(path))
        for example in selected:
            model, condition, key, category = (example[name] for name in ("model", "condition", "frame_key", "category"))
            variants = VARIANTS[experiment]
            rows = [samples[model, condition, key, variant] for variant in variants]
            inputs = [_read_panel_input(results, row, data_roots, archives, resize) for row in rows]
            headings = (
                [_format_miou(rows[0].miou)] if experiment == "real"
                else [f"{VARIANT_NAMES[row.input_variant]}\n{_format_miou(row.miou)}" for row in rows]
            )
            image_id = example["image_id"]
            title = f"{MODEL_NAMES[model]} · {CONDITION_NAMES[condition]} · {CATEGORIES[category]} · {image_id}"
            relative = Path(condition) / category / f"{model}_{image_id}.png"
            _save_panel(stage / relative, title, inputs, headings)
            example["png"] = relative.as_posix()
        pd.DataFrame(selected).to_csv(stage / "selection.csv", index=False)
        stage.rename(output)
    print(f"Сохранено {len(selected)} иллюстраций в {output}.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=tuple(VARIANTS))
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--acdc-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--archives-dir", type=Path)
    args = parser.parse_args()
    render_acdc(
        args.results, args.output, args.experiment, acdc_root=args.acdc_root,
        reference_root=args.reference_root, archives_dir=args.archives_dir,
    )


if __name__ == "__main__":
    main()
