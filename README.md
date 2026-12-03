# STS CV Test

Проект для подготовки датасета, проверки разметки и обучения модели детекции объектов YOLO с логированием результатов в TensorBoard.

## Установка

Создание виртуального окружения:

```bash
python -m venv .venv
```

Активация окружения:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

Установка зависимостей:

```bash
pip install -r requirements.txt
```

## Подготовка датасета

В `test_data/traffic_v5_mini/` находится исходный неисправленный датасет с ошибками в разметке.

В `data/raw/traffic_v5_mini_edit/` находится исправленная версия датасета.

Для проверки и подготовки исправленного датасета выполните:

```bash
python -m src.prepare_dataset \
  --input data/raw/traffic_v5_mini_edit \
  --output data/processed \
  --seed 42
```

При запуске проверяется разметка, выполняется разделение данных на train/val/test. Также создаётся отчёт с обнаруженными ошибками и результатами проверки в `reports/`.

## Запуск обучения

Настройки эксперимента находятся в `configs/yolo.yaml`.

Проверочный запуск без обучения:

```bash
python -m src.run_experiment \
  --config configs/yolo.yaml \
  --data data/processed/dataset.yaml \
  --dry-run
```

## TensorBoard

Запуск TensorBoard:

```bash
tensorboard --logdir runs
```

Откройте в браузере:

```text
http://localhost:6006
```