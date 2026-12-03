from pathlib import Path
from datetime import datetime


def create_report(result: dict, output_path: Path, splits=None):
    stats = result["stats"]
    errors = result["errors"]

    lines = [
        "# Dataset preparation report",
        "",
        f"Дата проверки: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## Статистика",
        "",
        f"- Всего изображений: {stats['images']}",
        f"- Проверено разметок: {stats['labels']}",
        f"- Битых изображений: {stats['broken_images']}",
        f"- Отсутствует разметка: {stats['missing_labels']}",
        f"- Пустая разметка: {stats['empty_labels']}",
        f"- Неизвестных классов: {stats['invalid_classes']}",
        f"- Некорректный формат: {stats['invalid_format']}",
        f"- BBox за границами: {stats['invalid_boxes']}",
        f"- Всего ошибок: {len(errors)}",
        "",
    ]

    if errors:
        lines.extend([
            "## Результат",
            "",
            "**Проверка не пройдена. Датасет не был разделён.**",
            "",
            "## Список ошибок",
            "",
        ])

        lines.extend(f"- {error}" for error in errors)

    else:
        lines.extend([
            "## Результат",
            "",
            "**Проверка пройдена успешно.**",
            "",
        ])

        if splits:
            lines.extend([
                "## Разделение датасета",
                "",
            ])

            for name, images in splits.items():
                lines.append(f"- {name}: {len(images)} изображений")

    report_text = "\n".join(lines) + "\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")

    return report_text