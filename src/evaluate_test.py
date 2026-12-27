import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_pipeline import create_dataloaders
from simple_cnn import SimpleCNN
from train_models import build_model

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "03-multi-model-classification"
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

MODEL_SPECS = [
    ("simple_cnn", MODELS_DIR / "simple_cnn_best.pth"),
    ("resnet18", MODELS_DIR / "resnet18_best.pth"),
    ("mobilenet_v3_small", MODELS_DIR / "mobilenet_v3_small_best.pth"),
    ("efficientnet_b0", MODELS_DIR / "efficientnet_b0_best.pth"),
]

GPU_WARMUP = 30
GPU_ITERS = 200
CPU_WARMUP = 10
CPU_ITERS = 50


def instantiate_model(model_name: str, num_classes: int) -> torch.nn.Module:
    if model_name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    return build_model(model_name, num_classes=num_classes, pretrained=False)


def benchmark_gpu_latency(model: torch.nn.Module, device: torch.device) -> dict[str, float]:
    dummy = torch.randn(1, 3, 224, 224, device=device)
    times_ms: list[float] = []

    with torch.inference_mode():
        for _ in range(GPU_WARMUP):
            _ = model(dummy)
        torch.cuda.synchronize()

        for _ in range(GPU_ITERS):
            t0 = time.perf_counter()
            _ = model(dummy)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
        "fps": round(1000.0 / mean_ms, 1),
    }


def benchmark_cpu_latency(model: torch.nn.Module) -> float:
    model_cpu = model.to("cpu")
    dummy = torch.randn(1, 3, 224, 224)
    times_ms: list[float] = []

    with torch.inference_mode():
        for _ in range(CPU_WARMUP):
            _ = model_cpu(dummy)
        for _ in range(CPU_ITERS):
            t0 = time.perf_counter()
            _ = model_cpu(dummy)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(np.mean(times_ms)), 2)


def plot_confusion_matrices(
    results: list[dict],
    class_names: list[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    axes_flat = axes.ravel()

    for ax, res in zip(axes_flat, results):
        cm = np.array(res["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        ax.set_title(
            f"{res['model_name']}\nTest Acc: {res['test_acc'] * 100:.1f}% | F1: {res['test_f1']:.3f}",
            fontsize=10,
        )
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes_flat[len(results) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Final Test Değerlendirmesi | Cihaz: {device} ===")

    loaders, class_names = create_dataloaders(batch_size=16)
    test_loader = loaders["test"]

    results: list[dict] = []

    print(
        "\nModel              | Test Acc | Macro F1 | Hata | Boyut   | GPU p50 | GPU p95 | GPU FPS | CPU ort"
    )
    print("-" * 102)

    for model_name, ckpt_path in MODEL_SPECS:
        if not ckpt_path.exists():
            print(f"[Atlandı] {ckpt_path} bulunamadı.")
            continue

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = instantiate_model(model_name, num_classes=len(class_names)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        all_preds: list[int] = []
        all_targets: list[int] = []

        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                logits = model(images)
                preds = logits.argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_targets.extend(labels.tolist())

        acc = float(accuracy_score(all_targets, all_preds))
        prec = float(precision_score(all_targets, all_preds, average="macro", zero_division=0))
        rec = float(recall_score(all_targets, all_preds, average="macro", zero_division=0))
        f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
        cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(class_names))))
        errors = int(sum(p != t for p, t in zip(all_preds, all_targets)))
        per_class_acc = {
            name: round(float(cm[i, i] / cm[i].sum()), 4) if cm[i].sum() > 0 else 0.0
            for i, name in enumerate(class_names)
        }

        param_count = sum(p.numel() for p in model.parameters())
        size_mb = ckpt_path.stat().st_size / (1024 ** 2)

        if device.type == "cuda":
            gpu_bench = benchmark_gpu_latency(model, device)
        else:
            gpu_bench = {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}

        cpu_ms = benchmark_cpu_latency(model)

        res = {
            "model_name": model_name,
            "checkpoint_path": str(ckpt_path),
            "param_count": param_count,
            "model_size_mb": round(size_mb, 2),
            "test_acc": round(acc, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            "test_f1": round(f1, 4),
            "test_errors": errors,
            "test_total": len(all_targets),
            "per_class_acc": per_class_acc,
            "confusion_matrix": cm.tolist(),
            "gpu_latency_mean_ms": gpu_bench["mean_ms"],
            "gpu_latency_p50_ms": gpu_bench["p50_ms"],
            "gpu_latency_p95_ms": gpu_bench["p95_ms"],
            "gpu_fps": gpu_bench["fps"],
            "cpu_latency_mean_ms": cpu_ms,
        }
        results.append(res)

        print(
            f"{model_name:18s} | %{acc * 100:7.1f} | {f1:8.3f} | "
            f"{errors:4d} | {size_mb:5.2f}MB | {gpu_bench['p50_ms']:5.2f}ms | "
            f"{gpu_bench['p95_ms']:5.2f}ms | {gpu_bench['fps']:7.1f} | {cpu_ms:5.2f}ms"
        )

    out_json = REPORTS_DIR / "test_comparison.json"
    out_cm = REPORTS_DIR / "test_confusion_matrices.png"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_confusion_matrices(results, class_names, out_cm)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    for res in results:
        with mlflow.start_run(run_name=f"test_{res['model_name']}"):
            mlflow.set_tags({"split": "test", "run_type": "evaluation", "architecture": res["model_name"]})
            mlflow.log_params({
                "model_name": res["model_name"],
                "split": "test",
                "test_images": res["test_total"],
                "param_count": res["param_count"],
            })
            mlflow.log_metrics({
                "test_acc": res["test_acc"],
                "test_precision": res["test_precision"],
                "test_recall": res["test_recall"],
                "test_f1": res["test_f1"],
                "test_errors": res["test_errors"],
                "model_size_mb": res["model_size_mb"],
                "gpu_latency_p50_ms": res["gpu_latency_p50_ms"],
                "gpu_latency_p95_ms": res["gpu_latency_p95_ms"],
                "gpu_fps": res["gpu_fps"],
                "cpu_latency_mean_ms": res["cpu_latency_mean_ms"],
            })
            mlflow.log_artifact(str(out_json), artifact_path="reports")
            mlflow.log_artifact(str(out_cm), artifact_path="plots")

    print(f"\nRapor JSON       : {out_json}")
    print(f"Confusion Matrix : {out_cm}")
    print("\nSınıf bazlı test doğrulukları:")
    for res in results:
        print(f"  {res['model_name']:18s} -> {res['per_class_acc']}")


if __name__ == "__main__":
    main()
