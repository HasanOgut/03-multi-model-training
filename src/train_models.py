import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from torchvision import models

from data_pipeline import create_dataloaders

DATASET_VERSION = "v1-cifar100-600"
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    # ImageNet ağırlıklarını indirip yalnızca son sınıflandırma katmanını 3 sınıfa uyarlıyoruz.
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Desteklenmeyen model: {model_name}")
    return model


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    return {
        "loss": running_loss / total,
        "acc": correct / total,
        "precision": precision_score(all_targets, all_preds, average="macro", zero_division=0),
        "recall": recall_score(all_targets, all_preds, average="macro", zero_division=0),
        "f1": f1_score(all_targets, all_preds, average="macro", zero_division=0),
    }


def save_curves(model_name: str, history: dict[str, list[float]], out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    ax1.set_title(f"{model_name} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [v * 100 for v in history["train_acc"]], marker="o", label="Train Acc")
    ax2.plot(epochs, [v * 100 for v in history["val_acc"]], marker="o", label="Val Acc")
    ax2.set_title(f"{model_name} - Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-model image classification trainer")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["resnet18", "mobilenet_v3_small", "efficientnet_b0"],
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Model: {args.model} | Cihaz: {device} | Epoch: {args.epochs} | LR: {args.lr} | BS: {args.batch_size} ===")

    loaders, class_names = create_dataloaders(batch_size=args.batch_size)
    model = build_model(args.model, num_classes=len(class_names), pretrained=True).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Toplam parametre: {param_count:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
    }

    best_metrics: dict[str, float] = {"acc": -1.0, "loss": float("inf")}
    best_epoch = 0
    ckpt_path = MODELS_DIR / f"{args.model}_best.pth"

    t_total = time.perf_counter()
    print("\nEpoch | Tr Loss | Tr Acc | Va Loss | Va Acc | Va Prec | Va Rec | Va F1 | Süre")
    print("-" * 78)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_m = evaluate(model, loaders["val"], criterion, device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ep_sec = time.perf_counter() - t0

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_m["loss"], 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_m["acc"], 4))
        history["val_f1"].append(round(val_m["f1"], 4))

        marker = ""
        if (val_m["acc"] > best_metrics["acc"]) or (
            val_m["acc"] == best_metrics["acc"] and val_m["loss"] < best_metrics["loss"]
        ):
            best_metrics = val_m
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": args.model,
                    "dataset_version": DATASET_VERSION,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "val_metrics": val_m,
                },
                ckpt_path,
            )
            marker = "  <- en iyi"

        print(
            f"{epoch:5d} | {tr_loss:7.4f} | %{tr_acc * 100:5.1f} | "
            f"{val_m['loss']:7.4f} | %{val_m['acc'] * 100:5.1f} | "
            f"{val_m['precision']:7.3f} | {val_m['recall']:6.3f} | {val_m['f1']:5.3f} | "
            f"{ep_sec:4.2f}s{marker}"
        )

    total_sec = time.perf_counter() - t_total
    model_size_mb = ckpt_path.stat().st_size / (1024 ** 2)
    plot_path = REPORTS_DIR / f"{args.model}_curves.png"
    save_curves(args.model, history, plot_path)

    report = {
        "model_name": args.model,
        "dataset_version": DATASET_VERSION,
        "seed": args.seed,
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "param_count": param_count,
        "model_size_mb": round(model_size_mb, 2),
        "training_duration_sec": round(total_sec, 2),
        "best_val_loss": round(best_metrics["loss"], 4),
        "best_val_acc": round(best_metrics["acc"], 4),
        "best_val_precision": round(best_metrics["precision"], 4),
        "best_val_recall": round(best_metrics["recall"], 4),
        "best_val_f1": round(best_metrics["f1"], 4),
        "checkpoint_path": str(ckpt_path),
        "plot_path": str(plot_path),
        "history": history,
    }

    json_path = REPORTS_DIR / f"exp_{args.model}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nToplam süre     : {total_sec:.1f} sn")
    print(f"En iyi epoch    : {best_epoch} | Val Acc %{best_metrics['acc'] * 100:.1f} | Val F1 {best_metrics['f1']:.3f}")
    print(f"Checkpoint      : {ckpt_path} ({model_size_mb:.2f} MB)")
    print(f"Deney JSON      : {json_path}")
    print(f"Grafik          : {plot_path}")


if __name__ == "__main__":
    main()
