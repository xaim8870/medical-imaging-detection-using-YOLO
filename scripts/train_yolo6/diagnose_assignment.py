from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any

import torch


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
YOLOV6_ROOT = PROJECT_ROOT / "external" / "YOLOv6"
YOLOV6_PACKAGE = YOLOV6_ROOT / "yolov6"


def load_yolov6_dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
    """
    Load the vendored YOLOv6 package after adding external/YOLOv6 to sys.path.

    Dynamic imports are intentional:
    - Python can import the vendored package at runtime.
    - Pylance does not emit reportMissingImports for static `from yolov6...`
      imports when external/YOLOv6 is not configured in extraPaths.
    """
    if not YOLOV6_PACKAGE.is_dir():
        raise FileNotFoundError(
            "YOLOv6 package directory was not found.\n"
            f"Expected: {YOLOV6_PACKAGE}"
        )

    yolo_root = str(YOLOV6_ROOT)
    if yolo_root not in sys.path:
        sys.path.insert(0, yolo_root)

    try:
        create_dataloader = importlib.import_module(
            "yolov6.data.data_load"
        ).create_dataloader
        compute_loss = importlib.import_module(
            "yolov6.models.losses.loss"
        ).ComputeLoss
        build_model = importlib.import_module(
            "yolov6.models.yolo"
        ).build_model
        load_state_dict = importlib.import_module(
            "yolov6.utils.checkpoint"
        ).load_state_dict
        config_class = importlib.import_module(
            "yolov6.utils.config"
        ).Config
        load_yaml = importlib.import_module(
            "yolov6.utils.events"
        ).load_yaml
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "YOLOv6 could not be imported from the vendored repository.\n"
            f"YOLOv6 root: {YOLOV6_ROOT}\n"
            f"Python executable: {sys.executable}\n"
            "Confirm that external/YOLOv6 contains the yolov6 package and "
            "that the active environment has YOLOv6 dependencies installed."
        ) from exc

    return (
        create_dataloader,
        compute_loss,
        build_model,
        load_state_dict,
        config_class,
        load_yaml,
    )


(
    create_dataloader,
    ComputeLoss,
    build_model,
    load_state_dict,
    Config,
    load_yaml,
) = load_yolov6_dependencies()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose YOLOv6 target loading and positive assignment."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=(
            PROJECT_ROOT
            / "configs"
            / "datasets"
            / "kidney-stone-yolov6.yaml"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=YOLOV6_ROOT / "configs" / "yolov6n_kidney_ct.py",
    )
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index, for example 0.",
    )
    return parser.parse_args()


def resolve_pretrained(path_value: str | Path | None) -> Path | None:
    if not path_value:
        return None

    path = Path(path_value)
    if path.is_absolute():
        return path

    candidates = (
        PROJECT_ROOT / path,
        YOLOV6_ROOT / path,
        Path.cwd() / path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return (PROJECT_ROOT / path).resolve()


def summarize(values: torch.Tensor) -> str:
    if values.numel() == 0:
        return "none"

    values = values.detach().float().cpu()
    return (
        f"min={values.min().item():.3f}, "
        f"median={values.median().item():.3f}, "
        f"max={values.max().item():.3f}"
    )


def percentage_below(values: torch.Tensor, threshold: float) -> float:
    if values.numel() == 0:
        return 0.0

    return float((values < threshold).float().mean().item() * 100.0)


def wrap_assigner(name: str, assigner: torch.nn.Module) -> None:
    original_forward = assigner.forward

    def debug_forward(*args: Any, **kwargs: Any) -> Any:
        outputs = original_forward(*args, **kwargs)

        if not isinstance(outputs, (tuple, list)) or len(outputs) < 4:
            print(
                f"  {name}: unexpected output type/length; "
                "unable to inspect assignments."
            )
            return outputs

        target_scores = outputs[-2]
        foreground_mask = outputs[-1]

        positive_count = int(foreground_mask.sum().item())
        score_sum = float(target_scores.sum().item())

        print(
            f"  {name}: "
            f"positive assignments={positive_count}, "
            f"target score sum={score_sum:.6f}"
        )
        return outputs

    assigner.forward = debug_forward  # type: ignore[method-assign]


def checkpoint_state_dict(checkpoint: Any) -> dict[str, torch.Tensor] | None:
    candidate = checkpoint

    if isinstance(checkpoint, dict):
        candidate = (
            checkpoint.get("ema")
            or checkpoint.get("model")
            or checkpoint.get("state_dict")
            or checkpoint
        )

    if hasattr(candidate, "float") and hasattr(candidate, "state_dict"):
        return candidate.float().state_dict()

    if isinstance(candidate, dict):
        if "state_dict" in candidate and isinstance(candidate["state_dict"], dict):
            candidate = candidate["state_dict"]

        tensor_state = {
            str(key).removeprefix("module."): value
            for key, value in candidate.items()
            if isinstance(value, torch.Tensor)
        }
        return tensor_state or None

    return None


def count_matching_checkpoint_tensors(
    checkpoint_path: Path,
    model: torch.nn.Module,
) -> None:
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    checkpoint_state = checkpoint_state_dict(checkpoint)
    if checkpoint_state is None:
        print("\n[CHECKPOINT COMPATIBILITY]")
        print("Could not extract a tensor state dictionary from the checkpoint.")
        return

    model_state = model.state_dict()

    matched = {
        key
        for key, value in checkpoint_state.items()
        if key in model_state and value.shape == model_state[key].shape
    }
    checkpoint_keys = set(checkpoint_state)
    model_keys = set(model_state)

    head_keys = {
        key
        for key in model_keys
        if any(
            token in key.lower()
            for token in ("detect", "head", "cls", "reg")
        )
    }
    matched_head = matched & head_keys

    print("\n[CHECKPOINT COMPATIBILITY]")
    print(f"Checkpoint tensors: {len(checkpoint_keys)}")
    print(f"Current model tensors: {len(model_keys)}")
    print(f"Matched tensors: {len(matched)}/{len(model_keys)}")
    print(
        "Matched head-like tensors: "
        f"{len(matched_head)}/{len(head_keys)}"
    )
    print(f"Unmatched current-model tensors: {len(model_keys - matched)}")


def main() -> None:
    args = parse_args()

    data_path = args.data.expanduser().resolve()
    config_path = args.config.expanduser().resolve()

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This YOLOv6 loss implementation creates "
            "CUDA loss modules directly, so run the diagnostic in a CUDA-enabled "
            "PyTorch environment."
        )

    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise ValueError(
            f"Invalid CUDA device index {args.device}. "
            f"Available CUDA devices: {torch.cuda.device_count()}."
        )

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(args.device)

    os.chdir(PROJECT_ROOT)

    cfg = Config.fromfile(str(config_path))

    # Match the initialization performed by YOLOv6 tools/train.py.
    # Custom configs often omit this top-level field.
    if not hasattr(cfg, "training_mode"):
        setattr(cfg, "training_mode", "repvgg")
        training_mode_source = "defaulted by diagnostic"
    else:
        training_mode_source = "from config"

    data_dict = load_yaml(str(data_path))
    class_count = int(data_dict["nc"])
    class_names = data_dict.get("names", [])

    head_cfg = cfg.model.head
    warmup_epochs = int(getattr(head_cfg, "atss_warmup_epoch", 0))
    pretrained_value = getattr(cfg.model, "pretrained", None)

    print("=" * 78)
    print("YOLOv6 ASSIGNMENT DIAGNOSTIC")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"YOLOv6 root: {YOLOV6_ROOT}")
    print(f"Dataset YAML: {data_path}")
    print(f"Config: {config_path}")
    print(f"Classes: {class_count} — {class_names}")
    print(
        f"Training mode: {cfg.training_mode} "
        f"({training_mode_source})"
    )
    print(f"ATSS warm-up epochs: {warmup_epochs}")
    print(f"Input size: {args.img_size}")
    print(f"CUDA device: {device} — {torch.cuda.get_device_name(args.device)}")
    print("Augmentation: disabled for this diagnostic")

    model = build_model(
        cfg,
        class_count,
        device,
        fuse_ab=False,
        distill_ns=False,
    ).to(device)

    pretrained = resolve_pretrained(pretrained_value)
    if pretrained is not None:
        print(f"Pretrained checkpoint: {pretrained}")
        if not pretrained.is_file():
            raise FileNotFoundError(
                f"Pretrained checkpoint was not found: {pretrained}"
            )

        count_matching_checkpoint_tensors(pretrained, model)
        model = load_state_dict(
            str(pretrained),
            model,
            map_location=device,
        )
    else:
        print("Pretrained checkpoint: none")

    model.train()

    strides = list(head_cfg.strides)
    stride = max(int(max(strides)), 32)

    loader = create_dataloader(
        data_dict["train"],
        args.img_size,
        args.batch_size,
        stride,
        hyp=dict(cfg.data_aug),
        augment=False,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        check_images=True,
        check_labels=True,
        data_dict=data_dict,
        task="train",
        specific_shape=False,
        height=None,
        width=None,
        cache_ram=False,
    )[0]

    loss_fn = ComputeLoss(
        num_classes=class_count,
        ori_img_size=args.img_size,
        warmup_epoch=warmup_epochs,
        use_dfl=head_cfg.use_dfl,
        reg_max=head_cfg.reg_max,
        iou_type=head_cfg.iou_type,
        fpn_strides=strides,
    )

    wrap_assigner(
        "ATSS warm-up assigner",
        loss_fn.warmup_assigner,
    )
    wrap_assigner(
        "Task-aligned assigner",
        loss_fn.formal_assigner,
    )

    print("\n[BATCH AND ASSIGNMENT CHECK]")

    processed_batches = 0

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index >= args.batches:
                break

            processed_batches += 1

            images = batch[0].to(
                device,
                non_blocking=True,
            ).float() / 255.0
            targets = batch[1].to(device, non_blocking=True)

            batch_height = int(images.shape[2])
            batch_width = int(images.shape[3])

            if targets.numel() > 0:
                box_width_pixels = targets[:, 4] * batch_width
                box_height_pixels = targets[:, 5] * batch_height
                smallest_side = torch.minimum(
                    box_width_pixels,
                    box_height_pixels,
                )
                classes = torch.unique(targets[:, 1]).detach().cpu().tolist()
            else:
                box_width_pixels = torch.empty(0, device=device)
                box_height_pixels = torch.empty(0, device=device)
                smallest_side = torch.empty(0, device=device)
                classes = []

            print(f"\nBatch {batch_index}")
            print(f"  image tensor: {tuple(images.shape)}")
            print(f"  ground-truth objects: {targets.shape[0]}")
            print(f"  classes: {classes}")
            print(f"  resized box widths: {summarize(box_width_pixels)}")
            print(f"  resized box heights: {summarize(box_height_pixels)}")
            print(
                "  smallest box side below threshold: "
                f"<4 px={percentage_below(smallest_side, 4):.1f}%, "
                f"<8 px={percentage_below(smallest_side, 8):.1f}%, "
                f"<16 px={percentage_below(smallest_side, 16):.1f}%"
            )

            model_output = model(images)
            if (
                isinstance(model_output, (tuple, list))
                and len(model_output) == 2
            ):
                predictions = model_output[0]
            else:
                predictions = model_output

            total_loss, loss_items = loss_fn(
                predictions,
                targets,
                0,
                batch_index,
                batch_height,
                batch_width,
            )

            print(
                "  losses: "
                f"IoU={loss_items[0].item():.8f}, "
                f"DFL={loss_items[1].item():.8f}, "
                f"CLS={loss_items[2].item():.8f}, "
                f"total={total_loss.item():.8f}"
            )

    if processed_batches == 0:
        raise RuntimeError(
            "The training dataloader returned no batches. "
            "Check the train path in the dataset YAML."
        )

    print("\n[INTERPRETATION]")
    print("1. objects=0: labels are not reaching the dataloader.")
    print("2. objects>0 but positives=0: assignment geometry is failing.")
    print("3. positives>0 but target score sum=0: targets are zero-weighted.")
    print("4. positives and score sum >0 but IoU=0: bbox loss is failing.")
    print(
        "5. Many boxes with a smallest side below 8 px indicate a likely "
        "tiny-object/stride mismatch."
    )


if __name__ == "__main__":
    main()