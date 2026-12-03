import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml
import ultralytics

from ultralytics import YOLO

from src.tensorboard_logger import TensorBoardLogger


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path):
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def calculate_dataset_hash(data_path):
    """SHA256 по YAML и всем файлам изображений и разметки."""

    data_path = data_path.resolve()
    dataset = yaml.safe_load(
        data_path.read_text(encoding="utf-8")
    )

    dataset_root = Path(dataset.get("path", data_path.parent))

    if not dataset_root.is_absolute():
        dataset_root = data_path.parent / dataset_root

    hasher = hashlib.sha256()

    files = [data_path]

    for split in ("train", "val", "test"):
        split_path = dataset.get(split)

        if not split_path:
            continue

        images_dir = dataset_root / split_path

        if not images_dir.exists():
            raise FileNotFoundError(
                f"Не найдена папка датасета: {images_dir}"
            )

        labels_dir = images_dir.parent / "labels"

        files.extend(
            p for p in images_dir.rglob("*") if p.is_file()
        )

        if labels_dir.exists():
            files.extend(
                p for p in labels_dir.rglob("*") if p.is_file()
            )

    for path in sorted(set(files)):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(path.read_bytes())

    return hasher.hexdigest()


def resolve_device(device):
    if device != "auto":
        return device

    return 0 if torch.cuda.is_available() else "cpu"


def validate_inputs(config, data_path):
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Не найден dataset YAML: {data_path}"
        )

    required = ("model", "training", "validation", "prediction")

    for section in required:
        if section not in config:
            raise ValueError(
                f"В конфигурации отсутствует секция: {section}"
            )

    data = yaml.safe_load(
        data_path.read_text(encoding="utf-8")
    )

    for split in ("train", "val"):
        if split not in data:
            raise ValueError(
                f"В dataset.yaml отсутствует split: {split}"
            )


def read_training_metrics(results_csv, logger):
    """Читает метрики, которые Ultralytics записал по эпохам."""

    if not results_csv.exists():
        print("Не найден results.csv — метрики не импортированы.")
        return

    with results_csv.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            epoch = int(float(row["epoch"])) + 1

            for key, value in row.items():
                if key == "epoch" or value is None:
                    continue

                try:
                    number = float(value)
                except (ValueError, TypeError):
                    continue

                if key.startswith("train/"):
                    tag = f"loss/{key.replace('train/', '')}"
                elif key.startswith("val/"):
                    tag = f"loss/{key.replace('val/', '')}"
                elif key.startswith("metrics/"):
                    tag = key
                elif key.startswith("lr/"):
                    tag = f"learning_rate/{key.replace('lr/', '')}"
                else:
                    continue

                logger.log_metrics({tag: number}, epoch)


def main():
    parser = argparse.ArgumentParser(
        description="YOLO experiment with TensorBoard"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "yolo.yaml",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dataset.yaml",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check configuration without training",
    )

    args = parser.parse_args()

    config_path = args.config
    data_path = args.data

    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    config = load_config(config_path)
    validate_inputs(config, data_path)

    experiment = config.get("experiment", {})
    training = config["training"]

    seed = int(experiment.get("seed", 42))

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{experiment.get('name', 'yolo')}_{timestamp}"

    run_dir = PROJECT_ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    tensorboard_dir = run_dir / "tensorboard"
    train_dir = run_dir / "ultralytics" / "train"

    model_weights = config["model"]["weights"]

    device = resolve_device(training.get("device", "auto"))

    metadata = {
        "experiment": run_name,
        "timestamp": timestamp,
        "ultralytics_version": ultralytics.__version__,
        "pytorch_version": torch.__version__,
        "python_version": sys.version,
        "dataset_path": str(data_path.resolve()),
        "dataset_sha256": calculate_dataset_hash(data_path),
        "model": model_weights,
        "device": str(device),
        "seed": seed,
        "config": config,
    }

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nЭксперимент:", run_name)
    print("Модель:", model_weights)
    print("Устройство:", device)
    print("Датасет SHA256:", metadata["dataset_sha256"])

    logger = TensorBoardLogger(tensorboard_dir)

    try:
        logger.log_parameters({
            "model": model_weights,
            "epochs": training["epochs"],
            "imgsz": training["imgsz"],
            "batch": training["batch"],
            "seed": seed,
            "device": device,
            "dataset_sha256": metadata["dataset_sha256"],
            "ultralytics_version": metadata["ultralytics_version"],
        })

        if args.dry_run:
            print("\nDRY-RUN УСПЕШЕН.")
            print("Конфигурация и датасет проверены.")
            print("Обучение не запускалось.")
            print("Папка эксперимента:", run_dir)
            return

        print("\nЗагружаем YOLO...")
        model = YOLO(model_weights)

        print("\nЗапускаем обучение...")

        model.train(
            data=str(data_path),
            epochs=int(training["epochs"]),
            imgsz=int(training["imgsz"]),
            batch=int(training["batch"]),
            device=device,
            workers=int(training.get("workers", 2)),
            patience=int(training.get("patience", 10)),
            save=True,
            save_period=int(training.get("save_period", -1)),
            plots=True,
            seed=seed,
            project=str(run_dir / "ultralytics"),
            name="train",
            exist_ok=False,
        )

        actual_train_dir = Path(model.trainer.save_dir)

        # Копируем основные checkpoint в общую папку эксперимента.
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)

        for filename in ("best.pt", "last.pt"):
            checkpoint = actual_train_dir / "weights" / filename

            if checkpoint.exists():
                shutil.copy2(
                    checkpoint,
                    checkpoint_dir / filename
                )

        # Импортируем метрики по эпохам в TensorBoard.
        read_training_metrics(
            actual_train_dir / "results.csv",
            logger
        )

        # Отдельная финальная валидация.
        best_weights = checkpoint_dir / "best.pt"

        if not best_weights.exists():
            best_weights = checkpoint_dir / "last.pt"

        if not best_weights.exists():
            raise FileNotFoundError("Не найден checkpoint модели")

        best_model = YOLO(str(best_weights))

        print("\nЗапускаем финальную валидацию...")

        val_config = config["validation"]

        metrics = best_model.val(
            data=str(data_path),
            split=val_config.get("split", "val"),
            conf=float(val_config.get("conf", 0.25)),
            plots=bool(val_config.get("plots", True)),
            project=str(run_dir / "ultralytics"),
            name="validation",
            exist_ok=False,
        )

        final_metrics = {
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
            "mAP50": metrics.box.map50,
            "mAP50_95": metrics.box.map,
        }

        for name, value in final_metrics.items():
            logger.log_metrics(
                {f"final/{name}": float(value)},
                int(training["epochs"])
            )

        # Копируем confusion matrix в корень эксперимента.
        validation_dir = Path(metrics.save_dir)

        for filename in (
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
        ):
            source = validation_dir / filename

            if source.exists():
                shutil.copy2(source, run_dir / filename)

        # Предсказания на нескольких валидационных изображениях.
        dataset = yaml.safe_load(
            data_path.read_text(encoding="utf-8")
        )

        dataset_root = Path(dataset.get("path", data_path.parent))

        if not dataset_root.is_absolute():
            dataset_root = data_path.parent / dataset_root

        prediction_split = config["prediction"].get("split", "val")
        prediction_source = dataset_root / dataset[prediction_split]

        prediction_images = sorted(
            p for p in prediction_source.iterdir()
            if p.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }
        )

        sample_count = int(
            config["prediction"].get("samples", 12)
        )

        prediction_images = random.Random(seed).sample(
            prediction_images,
            min(sample_count, len(prediction_images))
        )

        print("\nСохраняем примеры предсказаний...")

        best_model.predict(
            source=str(prediction_source),
            save=True,
            conf=float(config["prediction"].get("conf", 0.25)),
            max_det=300,
            project=str(run_dir),
            name="predictions",
            exist_ok=False,
            vid_stride=1,
        )

        logger.log_text(
            "experiment/metadata",
            json.dumps(metadata, indent=2, ensure_ascii=False)
        )

        print("\nЭксперимент завершён.")
        print("Результаты:", run_dir)
        print("TensorBoard:", tensorboard_dir)

        print("\nФинальные метрики:")
        for name, value in final_metrics.items():
            print(f"{name}: {float(value):.4f}")

    finally:
        logger.close()


if __name__ == "__main__":
    main()