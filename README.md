# Multi-Model Image Classification Pipeline

PyTorch ve MLflow (SQLite backend) ile geliştirilmiş uçtan uca 3 sınıflı görüntü sınıflandırma, deney takibi, kıyaslama ve ONNX dışa aktarım altyapısı.

Bu depo; tekrarlanabilir veri bölme, sıfırdan eğitilmiş referans model (`SimpleCNN`) ile transfer öğrenme mimarilerinin (`ResNet18`, `MobileNetV3-Small`, `EfficientNet-B0`) adil koşullarda karşılaştırılması ve hedef donanıma göre doğruluk–boyut–gecikme ödünleşiminin analiz edilmesi için tasarlanmıştır.

## Temel Özellikler

* **Veri sızıntısına karşı korumalı bölme:** `SHA-256` özet kontrolü ile birebir kopyalar elenir; sabit tohum (`SEED=42`) ve sınıf bazlı tabakalı (stratified) `%70 / %15 / %15` bölme uygulanır.
* **Kontrollü deney koşulları:** Tüm transfer öğrenme modelleri aynı veri sürümü, `seed`, `batch_size`, `epochs` ve optimizer ayarlarıyla (`cuDNN deterministic`) eğitilir.
* **MLflow deney takibi ve Model Registry:** Parametreler, epoch metrikleri, JSON raporları, grafikler, ONNX artefaktları ve sürümlenmiş model kayıtları (`@champion`) yerel `sqlite:///mlflow.db` veritabanında tutulur.
* **Sınav disiplini:** Hiperparametre gözlemleri yalnızca doğrulama (`val`) seti üzerinden yapılır; nihai karşılaştırma ayrılmış `test` seti üzerinde tek seferde gerçekleştirilir.

## Proje Yapısı

```text
.
├── configs/
├── data/                         # .gitignore kapsamında (yerelde üretilir)
│   ├── raw/
│   └── processed/                # train / val / test
├── models/                       # .gitignore kapsamında (*.pth, *.onnx)
├── reports/                      # Deney JSON raporları ve grafikler
│   ├── exp_*.json
│   ├── test_comparison.json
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
│   └── export_and_register.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Veri Seti ve Ön İşleme

* **Veri seti sürümü:** `v1-cifar100-600` (CIFAR-100 alt kümelerinden türetilmiş dengeli set)
* **Sınıflar (alfabetik `ImageFolder` eşleşmesi):** `animal (0)`, `person (1)`, `vehicle (2)`
* **Alt-sınıf dağılımı (her ana sınıfta 5 alt-sınıf × 40 görsel = 200):**
  * `person`: `baby`, `boy`, `girl`, `man`, `woman`
  * `vehicle`: `bicycle`, `bus`, `motorcycle`, `pickup_truck`, `train`
  * `animal`: `bear`, `elephant`, `fox`, `rabbit`, `wolf`
* **Bölüm sayıları:** `train`: 420 (140/sınıf) · `val`: 90 (30/sınıf) · `test`: 90 (30/sınıf) · Birebir kopya: 0
* **Dönüşümler:** `224×224` girdi, ImageNet normalizasyonu (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`). Eğitimde `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`; doğrulama ve testte sabit `Resize(256)` + `CenterCrop(224)`.

> **Not:** Kaynak görseller CIFAR-100 kökenli `32×32` çözünürlükte olduğundan, yüksek çözünürlüklü gerçek kamera verisiyle yapılan eğitimlerde mutlak skorlar ve mimarilerin göreli sıralaması değişebilir.

## Doğrulama Sonuçları (`val`, 90 Görsel)

Ölçüm ortamı: **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**, `Python 3.14`, `PyTorch 2.16.0 (CUDA 13.2)`, `torchvision 0.29.2`, `MLflow 3.19.0` (`epochs=10`, `batch_size=16`, `seed=42`, `Adam`).

| Model | Başlangıç | Parametre | Boyut | Learning Rate | En İyi Epoch | Val Acc | Val F1 (macro) | Val Loss | Eğitim Süresi |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `SimpleCNN` (baseline) | Sıfırdan | 23,779 | 97.1 KB | `1e-3` | 7 | %55.6 | 0.558 | 1.0079 | 10.8 sn |
| `ResNet18` | ImageNet | 11,178,051 | 42.72 MB | `1e-4` | 7 | %96.7 | 0.967 | **0.0778** | 21.5 sn |
| `MobileNetV3-Small` | ImageNet | 1,520,931 | **5.93 MB** | `1e-4` | 10 | %96.7 | 0.967 | 0.1603 | **11.9 sn** |
| `EfficientNet-B0` | ImageNet | 4,011,391 | 15.59 MB | `1e-4` | 10 | %94.4 | 0.944 | 0.2434 | 30.3 sn |

![MLflow Paralel Koordinat Karşılaştırması](reports/mlflow_comparison.png)

## Test Seti ve Çıkarım Gecikmesi (`test`, 90 Görsel, `batch=1`)

| Model | Test Acc | Macro F1 | Hata | Boyut | GPU p50 | GPU p95 | GPU FPS | CPU ort. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SimpleCNN` | %55.6 | 0.551 | 40 | 0.09 MB | 0.34 ms | 0.34 ms | 2954.7 | 8.54 ms |
| `ResNet18` | %96.7 | 0.967 | 3 | 42.72 MB | **1.87 ms** | **1.95 ms** | **530.9** | 46.50 ms |
| `MobileNetV3-Small` | %93.3 | 0.933 | 6 | **5.93 MB** | 2.80 ms | 3.23 ms | 349.5 | **4.76 ms** |
| `EfficientNet-B0` | **%97.8** | **0.978** | **2** | 15.59 MB | 4.47 ms | 4.95 ms | 220.7 | 25.86 ms |

*(Kalın değerler transfer öğrenme mimarileri arasındaki en iyi ölçümleri gösterir.)*

![Test Confusion Matrices](reports/test_confusion_matrices.png)

### Sınıf Bazlı Test Doğrulukları

| Model | `animal` | `person` | `vehicle` |
| :--- | ---: | ---: | ---: |
| `SimpleCNN` | %56.7 | %66.7 | %43.3 |
| `ResNet18` | %93.3 | %96.7 | %100.0 |
| `MobileNetV3-Small` | %90.0 | %93.3 | %96.7 |
| `EfficientNet-B0` | %96.7 | %100.0 | %96.7 |

### Mühendislik Gözlemleri

* **Doğruluk farkının ölçeği:** 90 görsellik test setinde 1 hata `%1.11` fark yaratır. `EfficientNet-B0` (2 hata) ve `ResNet18` (3 hata) arasındaki fark tek görseldir; kesin mimari üstünlük için daha büyük ve yüksek çözünürlüklü veri seti gerekir.
* **GPU vs CPU davranışı:** `batch=1` GPU çıkarımında `ResNet18` (`1.87 ms`), düzenli `3×3` evrişimlerle CUDA çekirdeklerini daha verimli kullandığından `MobileNetV3-Small`'dan (`2.80 ms`) hızlıdır. CPU'da ise düşük hesaplama yükü belirleyici olur ve `MobileNetV3-Small` (`4.76 ms`), `ResNet18`'den (`46.50 ms`) yaklaşık `9.8×` hızlı çalışır.

## ONNX Dışa Aktarım ve MLflow Model Registry

En yüksek test doğruluğuna sahip `EfficientNet-B0` (`opset=17`), **ONNX Runtime 1.32.0** (`CPUExecutionProvider`) ile gerçek 90 test görseli üzerinde doğrulanmış ve **MLflow Model Registry** altına kaydedilmiştir:

| Metrik | Değer |
| :--- | :--- |
| Kayıtlı model ve alias | `multi-model-classifier` `v1` -> `@champion` |
| ONNX dosya boyutu | `15.29 MB` |
| PyTorch / ONNX Runtime doğruluk | `88/90 (%97.8)` / `88/90 (%97.8)` |
| Top-1 tahmin uyumu | `90/90 (%100.0)` |
| Maks. mutlak logit farkı | `2.72e-05` |
| Maks. olasılık farkı | `9.95e-06` |
| `np.allclose(rtol=1e-3, atol=1e-4)` | `True` |
| CPU çıkarım gecikmesi (`batch=1`) | PyTorch `25.86 ms` -> ONNX Runtime **`5.69 ms`** (`~4.5×` hızlanma) |

## Kurulum ve Çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt

# 1. Veri seti oluşturma ve bölme
python src/prepare_sample_data.py
python src/split_dataset.py
python src/data_pipeline.py

# 2. Baseline ve transfer öğrenme eğitimleri
python src/train_baseline.py
python src/train_models.py --model resnet18
python src/train_models.py --model mobilenet_v3_small
python src/train_models.py --model efficientnet_b0

# 3. MLflow kayıt ve arayüz
python src/log_to_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 4. Ayrılmış test değerlendirmesi ve ONNX / Model Registry kaydı
python src/evaluate_test.py
python src/export_and_register.py --model efficientnet_b0 --alias champion
```
