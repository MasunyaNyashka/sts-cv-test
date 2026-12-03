from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random


def create_samples(
    dataset_dir: Path,
    samples_dir: Path,
    classes: list,
    count: int = 12,
    seed: int = 42,
):
    dataset_dir = Path(dataset_dir)
    samples_dir = Path(samples_dir)

    candidates = []

    for split in ("train", "val", "test"):
        images_dir = dataset_dir / split / "images"

        if not images_dir.exists():
            continue

        for image_path in images_dir.iterdir():
            if image_path.is_file():
                label_path = (
                    dataset_dir / split / "labels"
                    / f"{image_path.stem}.txt"
                )

                if label_path.exists():
                    candidates.append((image_path, label_path, split))

    if not candidates:
        return 0

    selected = random.Random(seed).sample(
        candidates,
        min(count, len(candidates))
    )

    samples_dir.mkdir(parents=True, exist_ok=True)

    for image_path, label_path, split in selected:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            draw = ImageDraw.Draw(image)

            width, height = image.size

            for line in label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines():
                parts = line.split()

                if len(parts) != 5:
                    continue

                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])

                x1 = int((cx - w / 2) * width)
                y1 = int((cy - h / 2) * height)
                x2 = int((cx + w / 2) * width)
                y2 = int((cy + h / 2) * height)

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline="lime",
                    width=max(2, width // 400)
                )

                class_name = (
                    classes[class_id]
                    if 0 <= class_id < len(classes)
                    else str(class_id)
                )

                draw.text(
                    (x1, max(0, y1 - 15)),
                    class_name,
                    fill="lime",
                    stroke_width=1,
                    stroke_fill="black"
                )

            output_name = f"{split}_{image_path.stem}.jpg"

            image.save(
                samples_dir / output_name,
                quality=95
            )

    return len(selected)