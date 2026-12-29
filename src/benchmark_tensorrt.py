import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

DEFAULT_MODELS = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def find_trtexec() -> str:
    found = shutil.which("trtexec")
    if found:
        return found
    fallback = Path("/usr/src/tensorrt/bin/trtexec")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("trtexec binary not found in PATH or /usr/src/tensorrt/bin/trtexec")


def get_nvpmodel_status() -> str:
    if not shutil.which("nvpmodel"):
        return "unavailable"
    try:
        proc = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and proc.stdout.strip():
            return " | ".join(line.strip() for line in proc.stdout.splitlines() if line.strip())
    except Exception:
        pass
    return "requires_sudo_or_unavailable"


def parse_trtexec_stats(output: str) -> dict[str, float | None]:
    throughput_m = re.search(r"Throughput:\s*([0-9.]+)\s*qps", output)
    median_m = re.search(r"GPU Compute Time:.*?median\s*=\s*([0-9.]+)\s*ms", output, re.DOTALL)
    p95_m = re.search(r"GPU Compute Time:.*?percentile\(95\)\s*=\s*([0-9.]+)\s*ms", output, re.DOTALL)
    return {
        "trtexec_qps": float(throughput_m.group(1)) if throughput_m else None,
        "trtexec_gpu_median_ms": float(median_m.group(1)) if median_m else None,
        "trtexec_gpu_p95_ms": float(p95_m.group(1)) if p95_m else None,
    }


def build_engine(
    trtexec: str,
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    warmup_ms: int = 500,
    iterations: int = 200,
) -> dict[str, float | None]:
    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--minShapes=input:1x3x224x224",
        "--optShapes=input:1x3x224x224",
        "--maxShapes=input:1x3x224x224",
        f"--warmUp={warmup_ms}",
        f"--iterations={iterations}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")

    print(f"\n[trtexec] Building {engine_path.name} ({precision})...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"trtexec failed for {onnx_path}:\n{combined[-2000:]}")
    return parse_trtexec_stats(combined)


class TRTExecutor:
    """TensorRT 8.5+/10.x (v3) and legacy TensorRT 8.x (v2) wrapper backed by PyTorch CUDA buffers."""

    def __init__(self, engine_path: Path) -> None:
        import tensorrt as trt

        self.trt_version = trt.__version__
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with engine_path.open("rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.use_v3 = hasattr(self.context, "execute_async_v3")
        dtype_map = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int8: torch.int8,
        }

        if self.use_v3:
            self.input_name = None
            self.output_name = None
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    self.input_name = name
                elif mode == trt.TensorIOMode.OUTPUT:
                    self.output_name = name

            if self.input_name is None or self.output_name is None:
                raise RuntimeError("Could not locate input/output tensors in engine.")

            self.context.set_input_shape(self.input_name, (1, 3, 224, 224))
            in_shape = tuple(self.context.get_tensor_shape(self.input_name))
            out_shape = tuple(self.context.get_tensor_shape(self.output_name))
            in_dtype = dtype_map[self.engine.get_tensor_dtype(self.input_name)]
            out_dtype = dtype_map[self.engine.get_tensor_dtype(self.output_name)]
        else:
            self.in_idx = None
            self.out_idx = None
            for i in range(self.engine.num_bindings):
                if self.engine.binding_is_input(i):
                    self.in_idx = i
                else:
                    self.out_idx = i

            if self.in_idx is None or self.out_idx is None:
                raise RuntimeError("Could not locate input/output bindings in engine.")

            self.context.set_binding_shape(self.in_idx, (1, 3, 224, 224))
            in_shape = tuple(self.context.get_binding_shape(self.in_idx))
            out_shape = tuple(self.context.get_binding_shape(self.out_idx))
            in_dtype = dtype_map[self.engine.get_binding_dtype(self.in_idx)]
            out_dtype = dtype_map[self.engine.get_binding_dtype(self.out_idx)]

        if any(d <= 0 for d in out_shape):
            raise RuntimeError(f"Unresolved output shape: {out_shape}")

        self.d_input = torch.empty(in_shape, dtype=in_dtype, device="cuda")
        self.d_output = torch.empty(out_shape, dtype=out_dtype, device="cuda")

        if self.use_v3:
            self.context.set_tensor_address(self.input_name, int(self.d_input.data_ptr()))
            self.context.set_tensor_address(self.output_name, int(self.d_output.data_ptr()))
        else:
            self.bindings = [0] * self.engine.num_bindings
            self.bindings[self.in_idx] = int(self.d_input.data_ptr())
            self.bindings[self.out_idx] = int(self.d_output.data_ptr())

    def infer_one(self, x_cuda: torch.Tensor) -> np.ndarray:
        self.d_input.copy_(x_cuda.to(dtype=self.d_input.dtype))
        stream = torch.cuda.current_stream()
        ok = (
            self.context.execute_async_v3(stream.cuda_stream)
            if self.use_v3
            else self.context.execute_async_v2(self.bindings, stream.cuda_stream)
        )
        if not ok:
            raise RuntimeError("TensorRT execution failed.")
        stream.synchronize()
        return self.d_output.float().cpu().numpy()

    def benchmark_latency(self, warmup: int, iters: int) -> dict[str, float]:
        self.d_input.normal_()
        stream = torch.cuda.current_stream()
        for _ in range(warmup):
            if self.use_v3:
                self.context.execute_async_v3(stream.cuda_stream)
            else:
                self.context.execute_async_v2(self.bindings, stream.cuda_stream)
        stream.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if self.use_v3:
                self.context.execute_async_v3(stream.cuda_stream)
            else:
                self.context.execute_async_v2(self.bindings, stream.cuda_stream)
            stream.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(times_ms))
        return {
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
            "fps": round(1000.0 / mean_ms, 1),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build, verify, and benchmark TensorRT engines on Jetson")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--bundle", type=Path, default=Path("data/test_bundle.npz"))
    parser.add_argument("--output", type=Path, default=Path("reports/tensorrt_benchmark.json"))
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--reuse-engine", action="store_true", help="Skip trtexec if .engine file already exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for TensorRT benchmarking.")
    if not args.bundle.exists():
        raise FileNotFoundError(f"Test bundle not found: {args.bundle}")

    bundle = np.load(args.bundle, allow_pickle=False)
    images_u8 = bundle["images_u8"]
    labels = bundle["labels"]
    mean = bundle["mean"]
    std = bundle["std"]

    norm = (images_u8.astype(np.float32) / 255.0 - mean) / std
    nchw = np.transpose(norm, (0, 3, 1, 2)).astype(np.float32)
    x_all_cuda = torch.from_numpy(nchw).contiguous().to("cuda")

    rtol, atol = (1e-2, 1e-2) if args.precision == "fp16" else (1e-3, 1e-4)
    device_name = torch.cuda.get_device_name(0)
    power_mode = get_nvpmodel_status()
    trtexec = None

    print(f"Device: {device_name} | Precision: {args.precision} | Power mode: {power_mode}")
    print(f"Test bundle: {len(labels)} images | Tolerance (allclose): rtol={rtol}, atol={atol}")

    results = []
    trt_version = "unknown"

    print(
        "\nModel              | Engine MB | PT Acc | TRT Acc | Top-1 | Max Logit | Max Prob  | p50 ms | p95 ms | FPS"
    )
    print("-" * 106)

    for name in args.models:
        onnx_path = args.models_dir / f"{name}.onnx"
        engine_path = args.models_dir / f"{name}_{args.precision}.engine"

        trtexec_stats: dict[str, float | None] = {
            "trtexec_qps": None,
            "trtexec_gpu_median_ms": None,
            "trtexec_gpu_p95_ms": None,
        }
        if not (args.reuse_engine and engine_path.exists()):
            if not onnx_path.exists():
                raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
            if trtexec is None:
                trtexec = find_trtexec()
            trtexec_stats = build_engine(trtexec, onnx_path, engine_path, args.precision)

        executor = TRTExecutor(engine_path)
        trt_version = executor.trt_version

        trt_logits = np.concatenate(
            [executor.infer_one(x_all_cuda[i : i + 1]) for i in range(len(labels))],
            axis=0,
        )
        pt_logits = bundle[f"pt_logits_{name}"]

        pt_preds = np.argmax(pt_logits, axis=1)
        trt_preds = np.argmax(trt_logits, axis=1)
        total = int(len(labels))
        pt_correct = int((pt_preds == labels).sum())
        trt_correct = int((trt_preds == labels).sum())
        agree = int((pt_preds == trt_preds).sum())
        max_logit_diff = float(np.max(np.abs(pt_logits - trt_logits)))
        max_prob_diff = float(np.max(np.abs(softmax(pt_logits) - softmax(trt_logits))))
        allclose_ok = bool(np.allclose(pt_logits, trt_logits, rtol=rtol, atol=atol))

        bench = executor.benchmark_latency(warmup=args.warmup, iters=args.iters)
        engine_mb = round(engine_path.stat().st_size / (1024 ** 2), 2)

        row = {
            "model_name": name,
            "precision": args.precision,
            "engine_size_mb": engine_mb,
            "total": total,
            "pt_correct": pt_correct,
            "trt_correct": trt_correct,
            "top1_agree": agree,
            "max_logit_diff": round(max_logit_diff, 6),
            "max_prob_diff": round(max_prob_diff, 6),
            "allclose_ok": allclose_ok,
            "trt_latency_mean_ms": bench["mean_ms"],
            "trt_latency_p50_ms": bench["p50_ms"],
            "trt_latency_p95_ms": bench["p95_ms"],
            "trt_fps": bench["fps"],
            **trtexec_stats,
        }
        results.append(row)

        print(
            f"{name:18s} | {engine_mb:7.2f}MB | {pt_correct:2d}/{total} | {trt_correct:2d}/{total} "
            f"| {agree:2d}/{total} | {max_logit_diff:9.2e} | {max_prob_diff:9.2e} "
            f"| {bench['p50_ms']:6.2f} | {bench['p95_ms']:6.2f} | {bench['fps']:6.1f}"
        )

    payload = {
        "device": device_name,
        "tensorrt_version": trt_version,
        "power_mode": power_mode,
        "precision": args.precision,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved report: {args.output}")


if __name__ == "__main__":
    main()
