import json
from pathlib import Path

import mlflow

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "03-multi-model-classification"
REPORTS_DIR = Path("reports")


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    exp_files = sorted(REPORTS_DIR.glob("exp_*.json"))
    if not exp_files:
        raise FileNotFoundError("reports/ altında exp_*.json bulunamadı.")

    for exp_path in exp_files:
        data = json.loads(exp_path.read_text(encoding="utf-8"))
        run_name = f"{data['model_name']}_ep{data['epochs']}_lr{data['learning_rate']}"

        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({
                "split": "val", "run_type": "validation",
                "dataset_version": data["dataset_version"],
                "architecture": data["model_name"],
            })

            mlflow.log_params({
                "model_name": data["model_name"],
                "dataset_version": data["dataset_version"],
                "seed": data["seed"],
                "optimizer": data["optimizer"],
                "learning_rate": data["learning_rate"],
                "batch_size": data["batch_size"],
                "epochs": data["epochs"],
                "param_count": data["param_count"],
            })

            # Epoch bazlı eğrileri MLflow UI'da grafik olarak görmek için step=epoch kullanıyoruz
            history = data["history"]
            for idx in range(len(history["train_loss"])):
                step = idx + 1
                mlflow.log_metrics(
                    {
                        "train_loss": history["train_loss"][idx],
                        "val_loss": history["val_loss"][idx],
                        "train_acc": history["train_acc"][idx],
                        "val_acc": history["val_acc"][idx],
                        "val_f1": history["val_f1"][idx],
                    },
                    step=step,
                )

            mlflow.log_metrics({
                "best_epoch": data["best_epoch"],
                "best_val_loss": data["best_val_loss"],
                "best_val_acc": data["best_val_acc"],
                "best_val_precision": data["best_val_precision"],
                "best_val_recall": data["best_val_recall"],
                "best_val_f1": data["best_val_f1"],
                "model_size_mb": data["model_size_mb"],
                "training_duration_sec": data["training_duration_sec"],
            })

            mlflow.log_artifact(str(exp_path), artifact_path="reports")
            plot_path = Path(data["plot_path"])
            if plot_path.exists():
                mlflow.log_artifact(str(plot_path), artifact_path="plots")
            ckpt_path = Path(data["checkpoint_path"])
            if ckpt_path.exists():
                mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")

            print(f"MLflow kaydı tamam: {run_name}")

    print("\nArayüzü açmak için çalıştır:")
    print("  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")


if __name__ == "__main__":
    main()
