import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Arayüz açmadan doğrudan dosyaya grafik kaydetmek için
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from data_pipeline import create_dataloaders
from simple_cnn import SimpleCNN

SEED = 42
EPOCHS = 10
LEARNING_RATE = 1e-3

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()  # Eğitim modu (Dropout/BatchNorm gibi katmanları eğitim davranışına alır)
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
        # Son batch 4 görsel olduğu için loss'u görsel sayısıyla ağırlıklandırarak toplarız.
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
) -> tuple[float, float, float]:
    model.eval()  # Değerlendirme modu
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():  # Doğrulamada gradyan grafiği tutulmaz; daha hızlı ve az bellekli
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

    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return running_loss / total, correct / total, macro_f1


def save_curves(history: dict[str, list[float]], out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [v * 100 for v in history["train_acc"]], marker="o", label="Train Acc")
    ax2.plot(epochs, [v * 100 for v in history["val_acc"]], marker="o", label="Val Acc")
    ax2.set_title("Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Epoch: {EPOCHS} | LR: {LEARNING_RATE}")

    loaders, class_names = create_dataloaders()
    model = SimpleCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    ckpt_path = MODELS_DIR / "simple_cnn_best.pth"

    t_start = time.perf_counter()
    print("\nEpoch | Train Loss | Train Acc | Val Loss | Val Acc | Val F1 | Süre")
    print("-" * 70)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device
        )
        val_loss, val_acc, val_f1 = evaluate(model, loaders["val"], criterion, device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ep_sec = time.perf_counter() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        marker = ""
        # Önce en yüksek val accuracy, eşitlikte en düşük val loss seçilir
        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": "SimpleCNN",
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                },
                ckpt_path,
            )
            marker = "  <- en iyi"

        print(
            f"{epoch:5d} | {train_loss:10.4f} | %{train_acc * 100:8.1f} | "
            f"{val_loss:8.4f} | %{val_acc * 100:6.1f} | {val_f1:6.3f} | {ep_sec:4.2f}s{marker}"
        )

    total_sec = time.perf_counter() - t_start
    plot_path = REPORTS_DIR / "simple_cnn_curves.png"
    save_curves(history, plot_path)

    size_kb = ckpt_path.stat().st_size / 1024
    print(f"\nToplam süre       : {total_sec:.1f} sn")
    print(f"En iyi checkpoint : epoch {best_epoch} | Val Acc %{best_val_acc * 100:.1f} | Val Loss {best_val_loss:.4f}")
    print(f"Kaydedilen model  : {ckpt_path} ({size_kb:.1f} KB)")
    print(f"Kayıp/doğruluk    : {plot_path}")


if __name__ == "__main__":
    main()
