from pathlib import Path
from PIL import Image
import math


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_dataset(source: Path) -> dict:
    images_dir = source / "images"
    labels_dir = source / "labels"
    classes_file = source / "classes.txt"

    errors = []

    stats = {
        "images": 0,
        "labels": 0,
        "broken_images": 0,
        "missing_labels": 0,
        "empty_labels": 0,
        "invalid_boxes": 0,
        "invalid_classes": 0,
        "invalid_format": 0,
    }

    classes = []

    if not classes_file.is_file():
        errors.append("Отсутствует classes.txt")
    else:
        classes = [
            line.strip()
            for line in classes_file.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

        if not classes:
            errors.append("Список классов пуст")

        if len(classes) != len(set(classes)):
            errors.append("В classes.txt есть повторяющиеся классы")

    if not images_dir.is_dir():
        errors.append("Отсутствует папка images")

    if not labels_dir.is_dir():
        errors.append("Отсутствует папка labels")

    if errors:
        return {
            "classes": classes,
            "images": [],
            "stats": stats,
            "errors": errors,
        }

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    stats["images"] = len(images)

    if not images:
        errors.append("Изображения не найдены")

    image_names = {p.stem for p in images}

    for image_path in images:
        try:
            with Image.open(image_path) as image:
                image.verify()

        except Exception:
            stats["broken_images"] += 1
            errors.append(f"Битое изображение: {image_path.name}")
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.is_file():
            stats["missing_labels"] += 1
            errors.append(f"Нет разметки: {image_path.name}")
            continue

        stats["labels"] += 1

        try:
            lines = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
        except OSError:
            errors.append(
                f"Не удалось прочитать разметку: {label_path.name}"
            )
            continue

        if not any(line.strip() for line in lines):
            stats["empty_labels"] += 1
            errors.append(f"Пустая разметка: {label_path.name}")
            continue

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                stats["invalid_format"] += 1
                errors.append(
                    f"Некорректный формат: {label_path.name}, "
                    f"строка {line_number}"
                )
                continue

            try:
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
            except ValueError:
                stats["invalid_format"] += 1
                errors.append(
                    f"Некорректные значения: {label_path.name}, "
                    f"строка {line_number}"
                )
                continue

            if class_id < 0 or class_id >= len(classes):
                stats["invalid_classes"] += 1
                errors.append(
                    f"Неизвестный класс {class_id}: "
                    f"{label_path.name}, строка {line_number}"
                )
                continue

            if not all(map(math.isfinite, [cx, cy, w, h])):
                stats["invalid_format"] += 1
                errors.append(
                    f"Некорректные координаты: {label_path.name}, "
                    f"строка {line_number}"
                )
                continue

            if w <= 0 or h <= 0:
                stats["invalid_boxes"] += 1
                errors.append(
                    f"Нулевая или отрицательная рамка: "
                    f"{label_path.name}, строка {line_number}"
                )
                continue

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1:
                stats["invalid_boxes"] += 1
                errors.append(
                    f"BBox выходит за границы: {label_path.name}, "
                    f"строка {line_number}"
                )

    for label_path in labels_dir.glob("*.txt"):
        if label_path.stem not in image_names:
            errors.append(
                f"Разметка без изображения: {label_path.name}"
            )

    return {
        "classes": classes,
        "images": images,
        "stats": stats,
        "errors": errors,
    }