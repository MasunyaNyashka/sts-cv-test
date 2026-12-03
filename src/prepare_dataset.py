
from pathlib import Path
from PIL import Image
import argparse
import random
import shutil
import yaml
PROJECT_ROOT = Path(__file__).resolve().parent.parent


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    parser = argparse.ArgumentParser()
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
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)

    images_dir = source / "images"
    labels_dir = source / "labels"
    classes_file = source / "classes.txt"

    errors = []
    stats = {
        "images": 0,
        "broken_images": 0,
        "labels": 0,
        "missing_labels": 0,
        "invalid_boxes": 0,
        "invalid_classes": 0,
    }

    # Проверка classes.txt
    if not classes_file.exists():
        errors.append("Отсутствует classes.txt")
        classes = []
    else:
        classes = [
            line.strip()
            for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]

        if not classes:
            errors.append("Список классов пуст")

    # Проверка папок
    if not images_dir.exists():
        errors.append("Отсутствует папка images")

    if not labels_dir.exists():
        errors.append("Отсутствует папка labels")

    if errors:
        print("\nОШИБКИ:")
        for error in errors:
            print("-", error)
        return

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    stats["images"] = len(images)

    if not images:
        errors.append("Изображения не найдены")

    image_names = {p.stem for p in images}

    # Проверка каждого изображения и его разметки
    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size

        except Exception:
            stats["broken_images"] += 1
            errors.append(f"Битое изображение: {image_path.name}")
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            stats["missing_labels"] += 1
            errors.append(f"Нет разметки: {image_path.name}")
            continue

        stats["labels"] += 1

        try:
            lines = label_path.read_text(encoding="utf-8-sig").splitlines()
        except Exception:
            errors.append(f"Не удалось прочитать разметку: {label_path.name}")
            continue

        if not any(line.strip() for line in lines):
            errors.append(f"Пустая разметка: {label_path.name}")
            continue

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                errors.append(
                    f"Некорректный формат: {label_path.name}, строка {line_number}"
                )
                continue

            try:
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(
                    f"Некорректные значения: {label_path.name}, строка {line_number}"
                )
                continue

            if class_id < 0 or class_id >= len(classes):
                stats["invalid_classes"] += 1
                errors.append(
                    f"Неизвестный класс {class_id}: {label_path.name}, строка {line_number}"
                )
                continue

            if not all(map(lambda x: x == x and abs(x) != float("inf"),
                           [cx, cy, w, h])):
                errors.append(
                    f"Некорректные координаты: {label_path.name}, строка {line_number}"
                )
                continue

            if w <= 0 or h <= 0:
                errors.append(
                    f"Нулевая или отрицательная рамка: {label_path.name}, строка {line_number}"
                )
                continue

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                stats["invalid_boxes"] += 1
                errors.append(
                    f"BBox выходит за границы: {label_path.name}, строка {line_number}"
                )

    # Проверка лишних TXT без соответствующих изображений
    for label_path in labels_dir.glob("*.txt"):
        if label_path.stem not in image_names:
            errors.append(f"Разметка без изображения: {label_path.name}")

    # Статистика
    print(f"Всего изображений:       {stats['images']}")
    print(f"Проверено разметок:       {stats['labels']}")
    print(f"Битых изображений:        {stats['broken_images']}")
    print(f"Отсутствует разметка:     {stats['missing_labels']}")
    print(f"Неизвестных классов:      {stats['invalid_classes']}")
    print(f"BBox за границами:        {stats['invalid_boxes']}")
    print(f"Всего ошибок:             {len(errors)}")

    if errors:
        print("\nПРОВЕРКА НЕ ПРОЙДЕНА. Датасет не будет разделён.")
        for error in errors:
            print("-", error)
        return

    print("\nПроверка пройдена. Разделяем датасет...")

    # Разделение 70/20/10
    random.seed(args.seed)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.7)
    val_end = train_end + int(total * 0.2)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }

    # Создание выходных папок
    if output.exists():
        shutil.rmtree(output)

    for split_name, split_images in splits.items():
        out_images = output / split_name / "images"
        out_labels = output / split_name / "labels"

        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            shutil.copy2(image_path, out_images / image_path.name)
            shutil.copy2(
                labels_dir / f"{image_path.stem}.txt",
                out_labels / f"{image_path.stem}.txt"
            )

    # Создание dataset.yaml
    data = {
        "path": str(output.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(classes)},
    }

    with (output / "dataset.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    for name, split_images in splits.items():
        print(f"{name}: {len(split_images)} изображений")

    print(f"\nДатасет сохранён: {output.resolve()}")


if __name__ == "__main__":
    main()
