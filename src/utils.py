from pathlib import Path
import random
import shutil
import yaml


def split_dataset(images, seed=42):
    images = list(images)
    random.Random(seed).shuffle(images)

    total = len(images)

    train_end = int(total * 0.7)
    val_end = train_end + int(total * 0.2)

    return {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }


def save_dataset(splits, output, labels_dir, classes):
    output = Path(output)

    # Удаляем только результаты предыдущего запуска,
    # не затрагивая другие файлы в output.
    for name in ("train", "val", "test"):
        split_dir = output / name

        if split_dir.exists():
            shutil.rmtree(split_dir)

    for split_name, images in splits.items():
        out_images = output / split_name / "images"
        out_labels = output / split_name / "labels"

        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        for image_path in images:
            shutil.copy2(
                image_path,
                out_images / image_path.name
            )

            shutil.copy2(
                labels_dir / f"{image_path.stem}.txt",
                out_labels / f"{image_path.stem}.txt"
            )

    data = {
        "path": str(output.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {
            i: name for i, name in enumerate(classes)
        },
    }

    with (output / "dataset.yaml").open(
        "w", encoding="utf-8"
    ) as file:
        yaml.safe_dump(
            data,
            file,
            allow_unicode=True,
            sort_keys=False
        )