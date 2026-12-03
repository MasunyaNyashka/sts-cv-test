from pathlib import Path
import argparse
import shutil

from src.validate_labels import validate_dataset
from src.dataset_report import create_report
from src.dataset_samples import create_samples
from src.utils import split_dataset, save_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Validate and prepare YOLO dataset"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "test_data" / "traffic_v5_mini",
        help="Path to source dataset"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Path to processed dataset"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=12,
        help="Number of annotated sample images"
    )

    args = parser.parse_args()

    source = args.input
    output = args.output

    labels_dir = source / "labels"

    report_path = PROJECT_ROOT / "reports" / "dataset_report.md"
    samples_dir = PROJECT_ROOT / "reports" / "samples"

    # Убираем примеры предыдущего запуска
    if samples_dir.exists():
        shutil.rmtree(samples_dir)

    # Проверка датасета
    print("\nПроверка датасета...\n")

    result = validate_dataset(source)

    # Если ошибки есть, то сохраняем отчёт и останавливаемся
    if result["errors"]:
        report = create_report(result, report_path)

        print(report)
        print(f"\nОтчёт сохранён: {report_path}")

        print("\nПРОВЕРКА НЕ ПРОЙДЕНА.")
        print("Датасет не будет разделён.")

        return

    # Разделение датасета
    print("\nПроверка пройдена. Разделяем датасет...\n")

    splits = split_dataset(
        result["images"],
        seed=args.seed
    )

    # Сохранение датасета
    save_dataset(
        splits=splits,
        output=output,
        labels_dir=labels_dir,
        classes=result["classes"]
    )

    # Создание визуальных примеров
    samples_count = create_samples(
        dataset_dir=output,
        samples_dir=samples_dir,
        classes=result["classes"],
        count=args.samples,
        seed=args.seed
    )

    # Формирование отчёта
    report = create_report(
        result,
        report_path,
        splits=splits
    )

    print(report)

    print(f"\nДатасет сохранён: {output.resolve()}")
    print(f"Примеры сохранены: {samples_dir}")
    print(f"Создано примеров: {samples_count}")
    print(f"Отчёт сохранён: {report_path}")


if __name__ == "__main__":
    main()