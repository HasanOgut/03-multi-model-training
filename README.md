
## MLflow Deney Karşılaştırması (Aşama C–D · Doğrulama Seti)

Aynı deney koşulları altında (`dataset_version=v1-cifar100-600`, `epochs=10`, `batch_size=16`, `learning_rate=0.0001`, `seed=42`) üç mimarinin doğrulama (`val`, 90 görsel) sonuçları **MLflow 3.19.0** (`sqlite:///mlflow.db`) arayüzünde karşılaştırılmıştır:

![MLflow Paralel Koordinat Karşılaştırması](reports/mlflow_comparison.png)

* **ResNet18** (`11.178.051` parametre, `42.72 MB`): En düşük doğrulama kaybı (`0.0778`), en yüksek doğruluk (`%96.7`, F1 `0.9670`).
* **MobileNetV3-Small** (`1.520.931` parametre, `5.93 MB`): ResNet18 ile aynı `%96.7` doğruluk (F1 `0.9670`), `0.1603` kayıp ve **7,2× daha küçük** model boyutu.
* **EfficientNet-B0** (`4.011.391` parametre, `15.59 MB`): 10 epoch sonunda `%94.4` doğruluk (F1 `0.9442`), `0.2434` kayıp.
