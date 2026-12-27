import argparse
import inspect
import json
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import onnx
import onnxruntime as ort
import torch
from mlflow import MlflowClient

from data_pipeline import create_dataloaders
from evaluate_test import instantiate_model

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "03-multi-model-classification"
REGISTRY_NAME = "multi-model-classifier"
MODELS_DIR = Path("models")


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def export_onnx(model: torch.nn.Module, out_path: Path, opset: int = 17) -> None:
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        "opset_version": opset,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(out_path), **kwargs)
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)


def verify_and_benchmark_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    warmup: int = 10,
    iters: int = 50,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    loaders, _ = create_dataloaders(batch_size=1, num_workers=0)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    sample_input: np.ndarray | None = None
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    agree = 0
    pt_correct = 0
    ort_correct = 0
    allclose_ok = True
    total = 0

    with torch.inference_mode():
        for img, target in loaders["test"]:
            x = img.numpy().astype(np.float32)
            if sample_input is None:
                sample_input = x

            pt_out = model(img).numpy()
            ort_out = session.run(None, {input_name: x})[0]

            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(pt_out - ort_out))))
            max_prob_diff = max(
                max_prob_diff,
                float(np.max(np.abs(softmax(pt_out) - softmax(ort_out)))),
            )
            allclose_ok = allclose_ok and bool(np.allclose(pt_out, ort_out, rtol=1e-3, atol=1e-4))

            pt_pred = int(np.argmax(pt_out, axis=1)[0])
            ort_pred = int(np.argmax(ort_out, axis=1)[0])
            y = int(target.item())

            agree += int(pt_pred == ort_pred)
            pt_correct += int(pt_pred == y)
            ort_correct += int(ort_pred == y)
            total += 1

    assert sample_input is not None, "Test veri seti boş."

    for _ in range(warmup):
        _ = session.run(None, {input_name: sample_input})

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: sample_input})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    metrics: dict[str, float | int | bool] = {
        "total": total,
        "pt_correct": pt_correct,
        "ort_correct": ort_correct,
        "top1_agree": agree,
        "max_logit_diff": max_logit_diff,
        "max_prob_diff": max_prob_diff,
        "allclose_ok": allclose_ok,
        "ort_cpu_mean_ms": round(float(np.mean(times_ms)), 2),
    }
    return sample_input, metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export PyTorch checkpoint to ONNX, verify on test set, and register in MLflow"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=["simple_cnn", "resnet18", "mobilenet_v3_small", "efficientnet_b0"],
    )
    parser.add_argument("--alias", type=str, default="champion")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ckpt_path = MODELS_DIR / f"{args.model}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} bulunamadı.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    model = instantiate_model(args.model, num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    onnx_path = MODELS_DIR / f"{args.model}.onnx"
    export_onnx(model, onnx_path, opset=args.opset)
    onnx_size_mb = round(onnx_path.stat().st_size / (1024 ** 2), 2)

    sample_input, stats = verify_and_benchmark_onnx(model, onnx_path)
    total = int(stats["total"])

    print(f"ONNX dosya         : {onnx_path} ({onnx_size_mb:.2f} MB)")
    print(f"PyTorch / ORT doğru: {stats['pt_correct']}/{total} | {stats['ort_correct']}/{total}")
    print(f"Top-1 uyumu        : {stats['top1_agree']}/{total}")
    print(f"Maks. logit farkı  : {stats['max_logit_diff']:.2e}")
    print(f"Maks. olasılık fark: {stats['max_prob_diff']:.2e}")
    print(f"allclose(1e-3,1e-4): {stats['allclose_ok']}")
    print(f"ONNX CPU ort.      : {stats['ort_cpu_mean_ms']:.2f} ms")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    with mlflow.start_run(run_name=f"registry_{args.model}_{args.alias}"):
        mlflow.set_tags({
            "model_name": args.model,
            "deployment_role": args.alias,
            "export_format": "onnx",
        })
        mlflow.log_params({
            "model_name": args.model,
            "onnx_opset": args.opset,
            "num_classes": len(class_names),
            "class_names": json.dumps(class_names),
            "input_shape": "1x3x224x224",
        })
        mlflow.log_metrics({
            "onnx_size_mb": onnx_size_mb,
            "onnx_max_logit_diff": float(stats["max_logit_diff"]),
            "onnx_max_prob_diff": float(stats["max_prob_diff"]),
            "onnx_top1_agree": int(stats["top1_agree"]),
            "ort_cpu_mean_ms": float(stats["ort_cpu_mean_ms"]),
        })
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx")

        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=sample_input,
            registered_model_name=REGISTRY_NAME,
            extra_pip_requirements=["torchvision"],
            serialization_format="pickle",
        )

    version = getattr(model_info, "registered_model_version", None)
    if version is None:
        versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
        version = max(versions, key=lambda v: int(v.version)).version

    client.set_registered_model_alias(
        name=REGISTRY_NAME,
        alias=args.alias,
        version=str(version),
    )
    print(f"Model Registry     : {REGISTRY_NAME} v{version} -> @{args.alias}")


if __name__ == "__main__":
    main()
