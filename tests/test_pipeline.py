"""Fast tests for the independent segmentation pipeline."""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as functional
import yaml

from scripts.create_split import validate_manifest
from scripts.evaluate_model import append_csv
from src.corruptions import (
    BRIGHTNESS_LEVELS,
    DARKNESS_LEVELS,
    FOG_LEVELS,
    GAUSSIAN_BLUR_LEVELS,
    GAUSSIAN_NOISE_LEVELS,
    JPEG_COMPRESSION_LEVELS,
    SUPPORTED_CORRUPTIONS,
    apply_brightness,
    apply_darkness,
    apply_fog,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    corruption_transform,
    darkness_transform,
)
from src.dataset import (
    CityscapesDataset,
    IMAGE_SUFFIX,
    MASK_SUFFIX,
    build_transform,
    cityscapes_manifest_dataset,
    discover_cityscapes_layout,
    find_cityscapes_pairs,
    prepare_train_id_masks,
    read_mask,
    validate_mask,
)
from src.experiment import load_run
from src.metrics import calculate_metrics, create_confusion_matrix, update_confusion_matrix
from src.models import MODEL_BUILDERS
from src.qualitative import (
    QUALITATIVE_SCHEMA_VERSION,
    save_qualitative_sample,
    upsert_manifest,
    write_class_schema,
)
from src.train import create_grad_scaler, train_model
from src.training_plan import (
    TRAINING_PLAN_COLUMNS,
    TrainingPlanSampler,
    apply_training_plan_corruption,
    generate_training_plan,
    prepare_training_plan,
    validate_training_plan,
)
from src.visualization import (
    colorize_mask,
    create_segmentation_preview,
    create_training_curve_figures,
)


@pytest.fixture()
def tiny_cityscapes(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "cityscapes"
    samples = [
        ("aachen", "000001", "000001", "train"),
        ("aachen", "000001", "000002", "train"),
        ("bochum", "000002", "000001", "dev"),
        ("bochum", "000002", "000002", "dev"),
    ]
    rows = []
    for number, (city, sequence, frame, split) in enumerate(samples):
        image_id = f"{city}_{sequence}_{frame}"
        image_dir = root / "leftImg8bit" / "train" / city
        mask_dir = root / "gtFine" / "train" / city
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        image = np.zeros((24, 48, 3), dtype=np.uint8)
        image[..., 0] = np.arange(48, dtype=np.uint8)[None, :] * 5
        image[..., 1] = 40 + number * 20
        image[..., 2] = np.arange(24, dtype=np.uint8)[:, None] * 8
        mask = np.zeros((24, 48), dtype=np.uint8)
        mask[:, 12:24] = 1
        mask[:, 24:36] = 18
        mask[:, 36:] = 255
        image_path = image_dir / f"{image_id}{IMAGE_SUFFIX}"
        mask_path = mask_dir / f"{image_id}{MASK_SUFFIX}"
        assert cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        assert cv2.imwrite(str(mask_path), mask)
        rows.append(
            {
                "image_id": image_id,
                "image_path": image_path.relative_to(root).as_posix(),
                "mask_path": mask_path.relative_to(root).as_posix(),
                "city": city,
                "sequence": sequence,
                "split": split,
            }
        )
    manifest = tmp_path / "split_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return {"root": root, "manifest": manifest}


def make_dataset(
    paths: dict[str, Path],
    split: str = "dev",
    image_corruption=None,
) -> CityscapesDataset:
    return CityscapesDataset(
        manifest_path=paths["manifest"],
        dataset_root=paths["root"],
        split=split,
        train=False,
        width=384,
        height=192,
        image_corruption=image_corruption,
    )


def test_dataset_pairs_and_split(tiny_cityscapes: dict[str, Path]) -> None:
    pairs = find_cityscapes_pairs(
        tiny_cityscapes["root"], "leftImg8bit/train", "gtFine/train"
    )
    assert len(pairs) == 4
    frame = pd.read_csv(tiny_cityscapes["manifest"], dtype={"sequence": str})
    validate_manifest(frame)
    train_ids = set(frame.loc[frame["split"] == "train", "image_id"])
    dev_ids = set(frame.loc[frame["split"] == "dev", "image_id"])
    assert train_ids.isdisjoint(dev_ids)


def test_manifest_dataset_helper_writes_selected_split(
    tiny_cityscapes: dict[str, Path],
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "official_val_manifest.csv"
    dataset = cityscapes_manifest_dataset(
        dataset_root=tiny_cityscapes["root"],
        images_dir="leftImg8bit/train",
        masks_dir="gtFine/train",
        manifest_path=manifest,
        split="val",
        width=384,
        height=192,
        expected_count=4,
    )
    frame = pd.read_csv(manifest)
    assert len(dataset) == 4
    assert set(frame["split"]) == {"val"}
    assert frame["image_id"].iloc[0].startswith("aachen")


def test_dataset_shapes_dtypes_and_mask_resize(
    tiny_cityscapes: dict[str, Path],
) -> None:
    sample = make_dataset(tiny_cityscapes)[0]
    assert tuple(sample["image"].shape) == (3, 192, 384)
    assert tuple(sample["mask"].shape) == (192, 384)
    assert sample["image"].dtype == torch.float32
    assert sample["mask"].dtype == torch.int64
    assert set(torch.unique(sample["mask"]).tolist()) == {0, 1, 18, 255}


def test_baseline_train_transform_is_deterministic_without_augmentation() -> None:
    image = np.zeros((24, 48, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(48, dtype=np.uint8)[None, :] * 5
    mask = np.zeros((24, 48), dtype=np.uint8)
    mask[:, 24:] = 18
    transform = build_transform(train=True, width=48, height=24)

    first = transform(image=image, mask=mask)
    second = transform(image=image, mask=mask)

    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["mask"], second["mask"])
    assert torch.equal(first["mask"], torch.from_numpy(mask.astype(np.int64)))
    assert "HorizontalFlip" not in {
        type(item).__name__ for item in transform.transforms
    }


def robust_augmentation(fraction: float = 0.5) -> dict:
    return {
        "policy": "robust",
        "corrupted_fraction": fraction,
        "darkness": {
            "enabled": True,
            "min_factor": 0.55,
            "max_factor": 0.95,
        },
        "brightness": {
            "enabled": True,
            "min_factor": 1.05,
            "max_factor": 1.60,
        },
        "gaussian_blur": {
            "enabled": True,
            "kernel_sizes": [3, 5],
            "sigma_min": 0.3,
            "sigma_max": 1.2,
        },
        "gaussian_noise": {
            "enabled": True,
            "sigma_min": 3.0,
            "sigma_max": 10.0,
        },
        "jpeg_compression": {
            "enabled": True,
            "quality_min": 40,
            "quality_max": 85,
        },
    }


def test_training_plan_is_deterministic_complete_and_unique() -> None:
    image_ids = [f"image_{index:03d}" for index in range(10)]
    first = generate_training_plan(image_ids, epochs=4, seed=42)
    second = generate_training_plan(list(reversed(image_ids)), epochs=4, seed=42)

    pd.testing.assert_frame_equal(first, second)
    validate_training_plan(first, image_ids, epochs=4)
    assert list(first.columns) == list(TRAINING_PLAN_COLUMNS)
    assert set(first["corruption"]) == {"clean"}
    orders = [
        tuple(
            first.loc[first["epoch"] == epoch]
            .sort_values("position")["image_id"]
            .tolist()
        )
        for epoch in range(1, 5)
    ]
    assert len(set(orders)) == 4
    assert all(set(order) == set(image_ids) for order in orders)


def test_training_plan_sampler_selects_absolute_epoch_order() -> None:
    image_ids = [f"image_{index:03d}" for index in range(10)]
    dataset_order = list(reversed(image_ids))
    plan = generate_training_plan(image_ids, epochs=4, seed=42)
    sampler = TrainingPlanSampler(plan, dataset_order)
    sampler.set_epoch(3)

    sampled_ids = [dataset_order[index] for epoch, index in sampler]
    expected_ids = (
        plan.loc[plan["epoch"] == 3]
        .sort_values("position")["image_id"]
        .tolist()
    )
    assert sampled_ids == expected_ids
    assert all(epoch == 3 for epoch, _ in sampler)


def test_training_plan_continue_matches_direct_generation() -> None:
    image_ids = [f"image_{index:03d}" for index in range(10)]
    prefix = generate_training_plan(image_ids, epochs=2, seed=42)
    continued = generate_training_plan(
        image_ids,
        epochs=4,
        seed=42,
        prefix=prefix,
    )
    direct = generate_training_plan(image_ids, epochs=4, seed=42)
    pd.testing.assert_frame_equal(continued.reset_index(drop=True), direct)


def test_training_plan_files_support_resume_and_continue(tmp_path: Path) -> None:
    image_ids = [f"image_{index:03d}" for index in range(10)]
    manifest = tmp_path / "split_manifest.csv"
    pd.DataFrame(
        {
            "image_id": image_ids + ["official_val_000"],
            "split": ["train"] * len(image_ids) + ["val"],
        }
    ).to_csv(manifest, index=False)

    source_path = tmp_path / "source" / "training_plan.csv"
    source = prepare_training_plan(source_path, manifest, epochs=2, seed=42)
    resumed = prepare_training_plan(
        source_path,
        manifest,
        epochs=2,
        seed=42,
        resume=True,
    )
    pd.testing.assert_frame_equal(source, resumed)

    continued_path = tmp_path / "continued" / "training_plan.csv"
    continued = prepare_training_plan(
        continued_path,
        manifest,
        epochs=4,
        seed=42,
        source_plan=source_path,
        initial_epoch=2,
    )
    direct = generate_training_plan(image_ids, epochs=4, seed=42)
    pd.testing.assert_frame_equal(continued.reset_index(drop=True), direct)


def test_robust_training_plan_is_balanced_and_reproducible() -> None:
    image_ids = [f"image_{index:03d}" for index in range(20)]
    plan = generate_training_plan(
        image_ids,
        epochs=5,
        seed=42,
        augmentation=robust_augmentation(),
    )
    repeated = generate_training_plan(
        image_ids,
        epochs=5,
        seed=42,
        augmentation=robust_augmentation(),
    )
    pd.testing.assert_frame_equal(plan, repeated)
    baseline = generate_training_plan(image_ids, epochs=5, seed=42)
    pd.testing.assert_frame_equal(
        plan.loc[:, ["epoch", "position", "image_id"]],
        baseline.loc[:, ["epoch", "position", "image_id"]],
    )

    for epoch in range(1, 6):
        counts = plan.loc[plan["epoch"] == epoch, "corruption"].value_counts()
        assert counts["clean"] == 10
        assert counts.drop("clean").to_dict() == {
            "darkness": 2,
            "brightness": 2,
            "gaussian_blur": 2,
            "gaussian_noise": 2,
            "jpeg_compression": 2,
        }

    noise_row = plan.loc[plan["corruption"] == "gaussian_noise"].iloc[0]
    image = np.full((24, 48, 3), 120, dtype=np.uint8)
    first_noise = apply_training_plan_corruption(image, noise_row)
    second_noise = apply_training_plan_corruption(image, noise_row)
    assert np.array_equal(first_noise, second_noise)
    assert not np.array_equal(first_noise, image)


def test_training_plan_corruption_changes_only_train_image(
    tiny_cityscapes: dict[str, Path],
) -> None:
    manifest = pd.read_csv(tiny_cityscapes["manifest"])
    train_ids = sorted(manifest.loc[manifest["split"] == "train", "image_id"])
    settings = robust_augmentation(fraction=1.0)
    for name in (
        "brightness",
        "gaussian_blur",
        "gaussian_noise",
        "jpeg_compression",
    ):
        settings[name]["enabled"] = False
    robust_plan = generate_training_plan(
        train_ids,
        epochs=2,
        seed=42,
        augmentation=settings,
    )
    baseline_plan = generate_training_plan(train_ids, epochs=2, seed=42)
    robust_dataset = CityscapesDataset(
        manifest_path=tiny_cityscapes["manifest"],
        dataset_root=tiny_cityscapes["root"],
        split="train",
        train=True,
        width=48,
        height=24,
        training_plan=robust_plan,
    )
    baseline_dataset = CityscapesDataset(
        manifest_path=tiny_cityscapes["manifest"],
        dataset_root=tiny_cityscapes["root"],
        split="train",
        train=True,
        width=48,
        height=24,
        training_plan=baseline_plan,
    )

    robust_sample = robust_dataset[(1, 0)]
    baseline_sample = baseline_dataset[(1, 0)]
    assert torch.equal(robust_sample["mask"], baseline_sample["mask"])
    assert not torch.equal(robust_sample["image"], baseline_sample["image"])


def test_mask_validation_and_ignore_index() -> None:
    validate_mask(np.array([[0, 1, 18, 255]], dtype=np.uint8), "valid.png")
    with pytest.raises(ValueError, match="вне 0..18"):
        validate_mask(np.array([[19]], dtype=np.uint8), "invalid.png")
    target = torch.tensor([[[0, 255], [1, 18]]], dtype=torch.int64)
    logits = torch.zeros((1, 19, 2, 2), dtype=torch.float32)
    changed = logits.clone()
    changed[0, :, 0, 1] = torch.linspace(-50, 50, 19)
    assert torch.equal(
        functional.cross_entropy(logits, target, ignore_index=255, reduction="sum"),
        functional.cross_entropy(changed, target, ignore_index=255, reduction="sum"),
    )


def test_metrics_accumulate_across_batches() -> None:
    targets = torch.tensor([[0, 0, 1, 1, 255]], dtype=torch.int64)
    predictions = torch.tensor([[0, 1, 1, 1, 18]], dtype=torch.int64)
    complete = create_confusion_matrix(19)
    update_confusion_matrix(complete, predictions, targets, ignore_index=255)
    accumulated = create_confusion_matrix(19)
    update_confusion_matrix(accumulated, predictions[:, :2], targets[:, :2], 255)
    update_confusion_matrix(accumulated, predictions[:, 2:], targets[:, 2:], 255)
    assert torch.equal(complete, accumulated)
    metrics = calculate_metrics(complete)
    assert metrics["miou"] == pytest.approx((0.5 + 2.0 / 3.0) / 2.0)
    assert metrics["pixel_accuracy"] == pytest.approx(0.75)


def test_nested_layout_and_label_conversion(tmp_path: Path) -> None:
    root = tmp_path / "download"
    image_root = root / "Cityscape Dataset" / "leftImg8bit"
    mask_root = root / "Fine Annotations" / "gtFine"
    for split in ("train", "val"):
        (image_root / split / "aachen").mkdir(parents=True)
        (mask_root / split / "aachen").mkdir(parents=True)
    layout = discover_cityscapes_layout(root)
    assert layout["train_images"] == image_root / "train"
    source = mask_root / "train" / "aachen" / "aachen_000001_000001_gtFine_labelIds.png"
    assert cv2.imwrite(str(source), np.array([[0, 7, 8, 33]], dtype=np.uint8))
    prepared = prepare_train_id_masks(mask_root / "train", tmp_path / "prepared")
    converted = read_mask(
        prepared / "aachen" / "aachen_000001_000001_gtFine_labelTrainIds.png"
    )
    assert converted.tolist() == [[255, 0, 1, 18]]


def test_expected_models_are_registered() -> None:
    assert set(MODEL_BUILDERS) == {"unet", "deeplabv3plus", "pspnet", "segformer"}


def test_supported_corruptions_are_deterministic_and_shape_safe(
    tiny_cityscapes: dict[str, Path],
) -> None:
    assert SUPPORTED_CORRUPTIONS == (
        "darkness",
        "brightness",
        "gaussian_blur",
        "gaussian_noise",
        "jpeg_compression",
        "fog",
    )
    assert DARKNESS_LEVELS == {1: 0.75, 2: 0.55, 3: 0.35}
    assert BRIGHTNESS_LEVELS == {1: 1.25, 2: 1.60, 3: 2.00}
    assert GAUSSIAN_BLUR_LEVELS == {
        1: {"kernel_size": 3, "sigma": 0.7},
        2: {"kernel_size": 5, "sigma": 1.2},
        3: {"kernel_size": 9, "sigma": 2.0},
    }
    assert GAUSSIAN_NOISE_LEVELS == {1: 5.0, 2: 10.0, 3: 20.0}
    assert JPEG_COMPRESSION_LEVELS == {1: 70, 2: 40, 3: 15}
    assert FOG_LEVELS == {1: 0.15, 2: 0.30, 3: 0.45}

    image = np.full((4, 5, 3), 200, dtype=np.uint8)
    dark_outputs = [apply_darkness(image, factor) for factor in DARKNESS_LEVELS.values()]
    assert [int(output[0, 0, 0]) for output in dark_outputs] == [150, 110, 70]

    bright_outputs = [
        apply_brightness(image, factor) for factor in BRIGHTNESS_LEVELS.values()
    ]
    assert [int(output[0, 0, 0]) for output in bright_outputs] == [250, 255, 255]

    blur = apply_gaussian_blur(image, kernel_size=3, sigma=0.7)
    noise_a = apply_gaussian_noise(image, sigma=5.0, image_id="sample")
    noise_b = apply_gaussian_noise(image, sigma=5.0, image_id="sample")
    jpeg = apply_jpeg_compression(image, quality=70)
    fog = apply_fog(image, alpha=0.30)
    outputs = [*dark_outputs, *bright_outputs, blur, noise_a, jpeg, fog]
    assert all(output.dtype == np.uint8 and output.shape == image.shape for output in outputs)
    assert np.array_equal(noise_a, noise_b)
    assert not np.array_equal(noise_a, image)
    assert int(fog[0, 0, 0]) > int(image[0, 0, 0])

    transform = corruption_transform(
        "gaussian_noise",
        {"sigma": GAUSSIAN_NOISE_LEVELS[1]},
    )
    assert np.array_equal(transform(image, "sample"), noise_a)

    clean = make_dataset(tiny_cityscapes)[0]
    dark = make_dataset(
        tiny_cityscapes,
        image_corruption=darkness_transform(DARKNESS_LEVELS[2]),
    )[0]
    assert torch.equal(clean["mask"], dark["mask"])
    assert not torch.equal(clean["image"], dark["image"])


def test_completed_resume_keeps_history(tmp_path: Path) -> None:
    model = torch.nn.Conv2d(3, 19, kernel_size=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    scaler = create_grad_scaler(torch.device("cpu"), enabled=False)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = {
        "epoch": 8,
        "model_name": "unet",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_miou": 0.25,
        "config": {},
    }
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    torch.save(checkpoint, best_path)
    torch.save(checkpoint, last_path)
    history_path = tmp_path / "training_history.csv"
    pd.DataFrame({"epoch": range(1, 9), "dev_miou": [0.25] * 8}).to_csv(
        history_path, index=False
    )
    history, returned_best, returned_last = train_model(
        model=model,
        model_name="unet",
        train_loader=[],
        dev_loader=[],
        optimizer=optimizer,
        criterion=torch.nn.CrossEntropyLoss(ignore_index=255),
        device=torch.device("cpu"),
        epochs=8,
        checkpoint_dir=checkpoint_dir,
        history_path=history_path,
        config={"training": {"log_interval": 1}},
        resume_path=last_path,
    )
    assert len(history) == 8
    assert returned_best == best_path
    assert returned_last == last_path


def test_run_paths_are_isolated(tmp_path: Path) -> None:
    template = {
        "data": {},
        "model": {"name": "unet"},
        "training": {},
        "evaluation": {},
    }
    paths = []
    for name in ("run_a", "run_b"):
        config = {
            **template,
            "run": {
                "name": name,
                "output_dir": str(tmp_path / "runs" / name),
                "model_dir": str(tmp_path / "models" / name),
            },
        }
        config_path = tmp_path / f"{name}.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        _, _, run_paths = load_run(config_path)
        paths.append(run_paths)
    assert paths[0].root != paths[1].root
    assert paths[0].history != paths[1].history
    assert paths[0].training_plan != paths[1].training_plan
    assert paths[0].training_plan.parent == paths[0].root
    assert paths[0].best_checkpoint != paths[1].best_checkpoint
    assert paths[0].root.parent.name == "runs"
    assert paths[0].checkpoints.parent.name == "models"
    assert not paths[0].best_checkpoint.is_relative_to(paths[0].root)
    paths[0].create()
    assert not paths[0].predictions.exists()
    assert not (paths[0].root / "figures").exists()


def test_repeated_csv_results_are_appended(tmp_path: Path) -> None:
    destination = tmp_path / "evaluation_results.csv"
    append_csv([{"evaluation_id": "first", "miou": 0.1}], destination)
    append_csv([{"evaluation_id": "second", "miou": 0.2}], destination)
    result = pd.read_csv(destination)
    assert result["evaluation_id"].tolist() == ["first", "second"]


def test_replace_existing_csv_results(tmp_path: Path) -> None:
    destination = tmp_path / "evaluation_results.csv"
    replace_columns = ("run_name", "model", "condition", "severity")
    append_csv(
        [
            {
                "evaluation_id": "old_clean",
                "run_name": "run_a",
                "model": "unet",
                "condition": "clean",
                "severity": 0,
                "miou": 0.1,
            },
            {
                "evaluation_id": "old_brightness",
                "run_name": "run_a",
                "model": "unet",
                "condition": "brightness",
                "severity": 1,
                "miou": 0.2,
            },
        ],
        destination,
    )
    append_csv(
        [
            {
                "evaluation_id": "new_brightness",
                "run_name": "run_a",
                "model": "unet",
                "condition": "brightness",
                "severity": 1,
                "miou": 0.3,
            }
        ],
        destination,
        replace_existing=True,
        replace_columns=replace_columns,
    )
    result = pd.read_csv(destination)
    assert result["evaluation_id"].tolist() == ["old_clean", "new_brightness"]
    assert result["miou"].tolist() == [0.1, 0.3]


def test_preview_palette_handles_ignore_index() -> None:
    colored = colorize_mask(torch.tensor([[0, 18, 255]], dtype=torch.int64))
    assert colored.shape == (1, 3, 3)
    assert colored[0, 2].tolist() == [0, 0, 0]


def test_segmentation_preview_is_built_in_memory(tmp_path: Path) -> None:
    image = torch.zeros((3, 2, 3), dtype=torch.float32)
    target = torch.tensor([[0, 1, 255], [18, 1, 0]], dtype=torch.int64)
    prediction = torch.tensor([[0, 1, 1], [18, 0, 0]], dtype=torch.int64)
    figure = create_segmentation_preview(image, target, prediction, "sample")
    assert len(figure.axes) == 4
    assert list(tmp_path.iterdir()) == []
    plt.close(figure)


def test_training_curves_are_built_without_png_files(tmp_path: Path) -> None:
    history = pd.DataFrame(
        {
            "epoch": [1, 2],
            "train_loss": [1.0, 0.8],
            "dev_loss": [1.1, 0.9],
            "dev_miou": [0.2, 0.3],
            **{f"dev_iou_{name}": [0.1, 0.2] for name in ("road", "sidewalk")},
        }
    )
    figures = create_training_curve_figures(history)
    assert [figure.axes[0].get_title() for figure in figures] == [
        "Training and dev loss",
        "Dev mIoU",
        "Dev per-class IoU",
    ]
    assert list(tmp_path.iterdir()) == []
    for figure in figures:
        plt.close(figure)


def test_qualitative_export_is_self_describing_and_replaces_manifest_row(
    tmp_path: Path,
) -> None:
    export_root = tmp_path / "predictions" / "qualitative"
    schema_path = write_class_schema(export_root)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["schema_version"] == QUALITATIVE_SCHEMA_VERSION
    assert schema["num_classes"] == 19

    image_id = "frankfurt_000000_000294"
    ground_truth = np.array([[0, 18], [255, 1]], dtype=np.uint8)
    components = {
        "input": np.full((2, 2, 3), 100, dtype=np.uint8),
        "ground_truth_trainid": ground_truth,
        "prediction_trainid": np.array([[0, 18], [1, 1]], dtype=np.uint8),
        "overlay": np.full((2, 2, 3), 120, dtype=np.uint8),
    }
    metadata = {
        "run": {"name": "run_a", "kind": "baseline"},
        "model": {"name": "unet", "encoder_name": "resnet34"},
        "checkpoint": {"name": "best.pt", "epoch": 8},
        "dataset": {
            "split": "official_val",
            "index": 0,
            "image_id": image_id,
            "city": "frankfurt",
            "sequence": "000000",
            "frame": "000294",
        },
        "condition": {"name": "clean", "severity": None, "parameters": {}},
        "image_width": 2,
        "image_height": 2,
    }
    first_row = save_qualitative_sample(
        export_root,
        dataset_index=0,
        image_id=image_id,
        condition="clean",
        severity=None,
        components=components,
        metadata=metadata,
    )
    manifest_path = upsert_manifest([first_row], export_root / "manifest.csv")
    ground_truth_path = export_root / first_row["ground_truth_path"]
    assert cv2.imread(str(ground_truth_path), cv2.IMREAD_UNCHANGED).tolist() == [
        [0, 18],
        [255, 1],
    ]

    components["input"] = np.full((2, 2, 3), 200, dtype=np.uint8)
    second_row = save_qualitative_sample(
        export_root,
        dataset_index=0,
        image_id=image_id,
        condition="clean",
        severity=None,
        components=components,
        metadata=metadata,
    )
    upsert_manifest([second_row], manifest_path)
    manifest = pd.read_csv(
        manifest_path,
        dtype={"sequence": str, "frame": str},
    )
    assert len(manifest) == 1
    assert manifest.loc[0, "sequence"] == "000000"
    assert manifest.loc[0, "frame"] == "000294"
    assert first_row["input_sha256"] != second_row["input_sha256"]
    saved_metadata = json.loads(
        (export_root / second_row["metadata_path"]).read_text(encoding="utf-8")
    )
    assert saved_metadata["condition"]["severity"] is None
    assert saved_metadata["files"]["ground_truth_trainid"].endswith(
        "ground_truth_trainid.png"
    )
