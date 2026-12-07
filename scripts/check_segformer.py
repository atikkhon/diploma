"""Verify ImageNet initialization and a synthetic SegFormer training step."""

import argparse
import sys
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import create_model  # noqa: E402
from src.train import create_grad_scaler  # noqa: E402
from src.utils import load_yaml, seed_everything, select_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/segformer_baseline.yaml")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()

    config = load_yaml(args.config)
    data, training, settings = (config[key] for key in ("data", "training", "model"))
    if smp.__version__ != "0.5.0" or settings != {
        "name": "segformer",
        "encoder_name": "mit_b2",
        "encoder_weights": "imagenet",
    }:
        raise ValueError("Для проверки нужны SMP 0.5.0 и SegFormer с MiT-B2 ImageNet.")

    device = select_device(args.device or training["device"])
    batch_size = args.batch_size if args.batch_size is not None else training["batch_size"]
    if batch_size <= 0:
        raise ValueError("batch_size должен быть положительным")
    classes, ignore_index = data["num_classes"], data["ignore_index"]
    height, width = data["image_height"], data["image_width"]
    amp = device.type == "cuda" and training["mixed_precision"]
    seed_everything(config["seed"])

    model = create_model("segformer", classes, settings).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    scaler = create_grad_scaler(device, amp)
    images = torch.randn(batch_size, 3, height, width, device=device)
    targets = torch.randint(classes, (batch_size, height, width), device=device)
    targets[:, 0] = ignore_index
    encoder_param = next(model.encoder.parameters())
    head_param = next(model.segmentation_head.parameters())
    before = [parameter.detach().clone() for parameter in (encoder_param, head_param)]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # GradScaler may skip a first step while it adjusts the initial loss scale.
    for _ in range(8 if amp else 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            expected_shape = (batch_size, classes, height, width)
            if logits.shape != expected_shape:
                raise RuntimeError(f"Форма logits {tuple(logits.shape)}, ожидалась {expected_shape}")
            loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Loss не является конечным")
        # Removing the ignored row explicitly must give the same loss.
        with torch.no_grad():
            cropped_loss = criterion(logits.detach().float()[:, :, 1:], targets[:, 1:])
            torch.testing.assert_close(loss, cropped_loss)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            and not torch.equal(parameter, old_value)
            for parameter, old_value in zip((encoder_param, head_param), before)
        ):
            break
    else:
        raise RuntimeError("AdamW не обновил энкодер и сегментационную голову с конечными градиентами")

    print(f"SMP {smp.__version__}, PyTorch {torch.__version__}, MiT-B2 ImageNet loaded")
    print(f"Logits: {tuple(logits.shape)}, loss: {loss.item():.6f}, AMP: {amp}")
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
        print(f"GPU: {gpu.name}, peak allocated: {peak_mib:.1f} MiB, total: {gpu.total_memory / 1024**2:.0f} MiB")
    else:
        print("Device: CPU")


if __name__ == "__main__":
    main()
