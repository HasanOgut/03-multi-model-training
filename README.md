# Multi-Model Image Classification Pipeline

An end-to-end 3-class image classification, experiment tracking, benchmarking, and ONNX export pipeline built with PyTorch and MLflow (SQLite backend).

This repository compares a from-scratch baseline (`SimpleCNN`) against three pretrained transfer-learning architectures (`ResNet18`, `MobileNetV3-Small`, `EfficientNet-B0`) under controlled conditions to evaluate accuracy, model size, and latency trade-offs for desktop and edge deployment (e.g., NVIDIA Jetson).

## Key Features

* **Leak-free dataset splitting:** `SHA-256` hashing removes exact duplicates before applying a fixed-seed (`SEED=42`), class-stratified `70% / 15% / 15%` split.
* **Controlled benchmarking:** All transfer-learning runs share the same dataset version, `seed`, `batch_size`, `epochs`, optimizer settings, and `cuDNN deterministic` flags.
* **Experiment tracking & Model Registry:** Parameters, epoch-level curves, JSON reports, plots, ONNX artifacts, and versioned model records (`@champion`) are tracked in a local `sqlite:///mlflow.db` store.
* **Strict evaluation discipline:** Training and model observations rely exclusively on the validation (`val`) split; the held-out `test` split is opened once for final comparison.

## Project Structure

```text
.
├── configs/
├── data/                         # Gitignored (generated locally)
│   ├── raw/
│   └── processed/                # train / val / test
├── models/                       # Gitignored (*.pth, *.onnx)
├── reports/                      # Experiment JSON reports and figures
│   ├── exp_*.json
│   ├── test_comparison.json
│   ├── onnx_benchmark.json
│   ├── tensorrt_benchmark_fp16.json
│   ├── *_curves.png
│   ├── mlflow_comparison.png
│   └── test_confusion_matrices.png
├── src/
│   ├── prepare_sample_data.py
│   ├── split_dataset.py
│   ├── data_pipeline.py
│   ├── simple_cnn.py
│   ├── train_baseline.py
│   ├── train_models.py
│   ├── log_to_mlflow.py
│   ├── evaluate_test.py
│   ├── export_and_register.py
│   ├── export_test_bundle.py
│   └── benchmark_tensorrt.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Preprocessing

* **Dataset version:** `v1-cifar100-600` (balanced subset derived from CIFAR-100)
* **Classes (alphabetical `ImageFolder` mapping):** `animal (0)`, `person (1)`, `vehicle (2)`
* **Subclass composition (5 subclasses × 40 images = 200 per class):**
  * `person`: `baby`, `boy`, `girl`, `man`, `woman`
  * `vehicle`: `bicycle`, `bus`, `motorcycle`, `pickup_truck`, `train`
  * `animal`: `bear`, `elephant`, `fox`, `rabbit`, `wolf`
* **Splits:** `train`: 420 (140/class) · `val`: 90 (30/class) · `test`: 90 (30/class) · Exact duplicates: 0
* **Transforms:** `224×224` input with ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`). Training applies `RandomResizedCrop`, `RandomHorizontalFlip`, and `ColorJitter`; validation and test apply deterministic `Resize(256)` + `CenterCrop(224)`.

> **Note:** Source images originate from `32×32` CIFAR-100 samples. Absolute accuracy and relative architecture rankings may shift when retraining on higher-resolution real-world camera data.

## Validation Results (`val`, 90 Images)

Environment: **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**, `Python 3.14`, `PyTorch 2.16.0 (CUDA 13.2)`, `torchvision 0.29.2`, `MLflow 3.19.0`, `onnx 1.24.0`, `onnxruntime 1.32.0` (`epochs=10`, `batch_size=16`, `seed=42`, `Adam`).

| Model | Initialization | Parameters | Size | Learning Rate | Best Epoch | Val Acc | Val F1 (macro) | Val Loss | Training Time |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `SimpleCNN` (baseline) | From scratch | 23,779 | 97.1 KB | `1e-3` | 7 | 55.6% | 0.558 | 1.0079 | 10.8 s |
| `ResNet18` | ImageNet | 11,178,051 | 42.72 MB | `1e-4` | 7 | 96.7% | 0.967 | **0.0778** | 21.5 s |
| `MobileNetV3-Small` | ImageNet | 1,520,931 | **5.93 MB** | `1e-4` | 10 | 96.7% | 0.967 | 0.1603 | **11.9 s** |
| `EfficientNet-B0` | ImageNet | 4,011,391 | 15.59 MB | `1e-4` | 10 | 94.4% | 0.944 | 0.2434 | 30.3 s |

![MLflow Parallel Coordinates Comparison](reports/mlflow_comparison.png)

## Test Set & Inference Latency (`test`, 90 Images, `batch=1`)

| Model | Test Acc | Macro F1 | Errors | Size | GPU p50 | GPU p95 | GPU FPS | CPU Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SimpleCNN` | 55.6% | 0.551 | 40 | 0.09 MB | 0.34 ms | 0.34 ms | 2954.7 | 8.54 ms |
| `ResNet18` | 96.7% | 0.967 | 3 | 42.72 MB | **1.87 ms** | **1.95 ms** | **530.9** | 46.50 ms |
| `MobileNetV3-Small` | 93.3% | 0.933 | 6 | **5.93 MB** | 2.80 ms | 3.23 ms | 349.5 | **4.76 ms** |
| `EfficientNet-B0` | **97.8%** | **0.978** | **2** | 15.59 MB | 4.47 ms | 4.95 ms | 220.7 | 25.86 ms |

*(Bold values highlight the best metrics among the three transfer-learning architectures.)*

![Test Confusion Matrices](reports/test_confusion_matrices.png)

### Per-Class Test Accuracy

| Model | `animal` | `person` | `vehicle` |
| :--- | ---: | ---: | ---: |
| `SimpleCNN` | 56.7% | 66.7% | 43.3% |
| `ResNet18` | 93.3% | 96.7% | 100.0% |
| `MobileNetV3-Small` | 90.0% | 93.3% | 96.7% |
| `EfficientNet-B0` | 96.7% | 100.0% | 96.7% |

### Engineering Observations

* **Small-sample resolution:** On 90 test images, a single error changes accuracy by `1.11%`. The gap between `EfficientNet-B0` (2 errors) and `ResNet18` (3 errors) is just one image; definitive architectural ranking requires a larger, higher-resolution dataset.
* **GPU vs. CPU behavior:** For `batch=1` GPU inference, `ResNet18` (`1.87 ms`) outperforms `MobileNetV3-Small` (`2.80 ms`) because dense `3×3` convolutions saturate CUDA cores with fewer kernel launches. On CPU, raw compute (FLOPs) dominates, making `MobileNetV3-Small` (`4.76 ms`) roughly `9.8×` faster than `ResNet18` (`46.50 ms`).

## ONNX Export & MLflow Model Registry

All three transfer-learning models were exported to ONNX (`opset=17`), verified against **ONNX Runtime 1.32.0** (`CPUExecutionProvider`) on all 90 held-out test images (`reports/onnx_benchmark.json`), and benchmarked for `batch=1` CPU latency:

| Model | ONNX Size | PT / ORT Acc | Top-1 Agreement | Max Logit Diff | Max Prob Diff | `allclose` (`1e-3`, `1e-4`) | PyTorch CPU | ORT CPU | Speedup |
| :--- | ---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `ResNet18` | 42.63 MB | 87/90 / 87/90 | 90/90 (100.0%) | **1.26e-05** | **2.50e-06** | `True` | 46.50 ms | 9.59 ms | 4.85× |
| `MobileNetV3-Small` | **5.81 MB** | 84/90 / 84/90 | 90/90 (100.0%) | 2.81e-05 | 9.48e-06 | `True` | **4.76 ms** | **0.96 ms** | **4.96×** |
| `EfficientNet-B0` | 15.29 MB | **88/90 / 88/90** | 90/90 (100.0%) | 2.72e-05 | 9.95e-06 | `True` | 25.86 ms | 5.45 ms | 4.74× |

* **MLflow Model Registry:** The highest-accuracy test model (`EfficientNet-B0`, `97.8%`) is registered as **`multi-model-classifier` `v1` -> `@champion`** in `sqlite:///mlflow.db` alongside its ONNX artifact *(its initial standalone registration run logged `5.69 ms` ORT CPU latency; the unified session in `reports/onnx_benchmark.json` recorded `5.45 ms`)*.
* **CPU edge readiness:** ONNX Runtime eliminates PyTorch dispatch overhead and delivers a `4.74×–4.96×` speedup across all three architectures, bringing `MobileNetV3-Small` below **1 ms** per frame on CPU.

## Edge Deployment: Jetson Orin Nano (TensorRT FP16)

All three ONNX models (`opset=17`) were compiled into FP16 TensorRT engines on **NVIDIA Jetson Orin Nano** (CUDA reports `Orin`, `L4T R36.5.2`, **TensorRT 10.3.0**, `PyTorch 2.8.0`, power mode `MAXN_SUPER | 2`), verified on the 90-image held-out test bundle (`data/test_bundle.npz`), and benchmarked at `batch=1` (`reports/tensorrt_benchmark_fp16.json`).

| Model | Engine Size (vs. ONNX) | PT / TRT Acc | Top-1 Agreement | Max Logit Diff | Max Prob Diff | `allclose` (`1e-2`, `1e-2`) | Wrapper p50 / p95 | Wrapper FPS | `trtexec` GPU Median | `trtexec` QPS |
| :--- | ---: | :---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `ResNet18` | 21.59 MB (-49%) | 87/90 / 87/90 | 90/90 (100.0%) | **0.0441** | **0.0113** | `False` | **0.96 ms** / 3.21 ms | 858.6 | **0.75 ms** | **1156.1** |
| `MobileNetV3-Small` | **3.90 MB (-33%)** | 84/90 / 84/90 | 90/90 (100.0%) | 0.5437 | 0.0710 | `False` | 1.14 ms / **1.30 ms** | **876.0** | 0.90 ms | 1104.4 |
| `EfficientNet-B0` | 9.32 MB (-39%) | **88/90 / 88/90** | 90/90 (100.0%) | 0.0859 | 0.0179 | `False` | 2.24 ms / 2.60 ms | 437.7 | 2.13 ms | 466.0 |

### Cross-Platform Summary (`batch=1`, 90 Test Images)

| Model | Test Acc | RTX 3050 · PyTorch FP32 (p50 / FPS) | Laptop CPU · ONNX FP32 (mean) | Jetson Orin · TRT FP16 (`trtexec` med / QPS) |
| :--- | ---: | :---: | ---: | :---: |
| `ResNet18` | 96.7% | **1.87 ms** / **530.9** | 9.59 ms | **0.75 ms** / **1156.1** |
| `MobileNetV3-Small` | 93.3% | 2.80 ms / 349.5 | **0.96 ms** | 0.90 ms / 1104.4 |
| `EfficientNet-B0` | **97.8%** | 4.47 ms / 220.7 | 5.45 ms | 2.13 ms / 466.0 |

*(Comparison note: Desktop GPU numbers reflect eager **PyTorch FP32** execution, while Jetson numbers reflect fused **TensorRT 10.3 FP16** engines. Differences highlight graph fusion and FP16 Tensor Core optimization rather than raw hardware silicon alone.)*

### Edge Benchmarking Observations

* **`trtexec` vs. Python wrapper:** Under raw `trtexec`, `ResNet18` leads both median GPU compute (`0.75 ms`) and throughput (`1156.1 qps`). Inside the Python `TRTExecutor` wrapper, `MobileNetV3-Small` posted tighter tail latency (`p95: 1.30 ms` vs. `3.21 ms`) and higher mean FPS (`876.0` vs. `858.6`). The wrapper's `~0.11–0.24 ms` gap between `p50` and `trtexec` median includes default-stream (`cudaStreamSynchronize()`) warnings emitted by `enqueueV3()` on stream `0`.
* **FP16 numerical drift:** All three models preserved **100% Top-1 agreement (`270/270` predictions)**, yet failed the strict `rtol=1e-2, atol=1e-2` logit tolerance (`allclose_ok: False`). `MobileNetV3-Small` accumulated the largest drift (`0.5437` logit / `0.0710` probability), consistent with half-precision rounding in *Hardswish*, *Squeeze-and-Excite*, and depthwise blocks.
* **Parser note:** `trtexec_gpu_p95_ms` is recorded as `null` in `reports/tensorrt_benchmark_fp16.json` because the `trtexec` output parser regex did not match TensorRT 10.3's percentile formatting.

## Setup & Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt

# 1. Prepare and split the dataset
python src/prepare_sample_data.py
python src/split_dataset.py
python src/data_pipeline.py

# 2. Train baseline and transfer-learning models
python src/train_baseline.py
python src/train_models.py --model resnet18
python src/train_models.py --model mobilenet_v3_small
python src/train_models.py --model efficientnet_b0

# 3. Log runs to MLflow (SQLite backend) and launch UI
python src/log_to_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 4. Run held-out test evaluation, ONNX verification, and Registry registration
python src/evaluate_test.py
python src/export_and_register.py --model efficientnet_b0 --alias champion

# 5. Export test bundle and benchmark TensorRT FP16 engines on Jetson Orin Nano
python src/export_test_bundle.py
# (Copy models/*.onnx, data/test_bundle.npz, and src/benchmark_tensorrt.py to Jetson, then run:)
python3 benchmark_tensorrt.py --models-dir . --bundle test_bundle.npz --output tensorrt_benchmark_fp16.json --precision fp16
```

## Roadmap

* [x] Leak-free dataset split (`SHA-256` deduplication) and PyTorch `DataLoader` pipeline
* [x] `SimpleCNN` baseline and transfer-learning benchmarks (`ResNet18`, `MobileNetV3-Small`, `EfficientNet-B0`)
* [x] MLflow 3 tracking (SQLite backend) and Model Registry (`@champion` alias)
* [x] Held-out test evaluation, confusion matrices, and GPU/CPU latency benchmarks
* [x] ONNX export and PyTorch–ONNX Runtime numerical parity & CPU latency benchmarks (all 3 models)
* [x] TensorRT FP16 engine benchmarking on NVIDIA Jetson Orin Nano
* [ ] Retraining on a higher-resolution custom camera dataset
