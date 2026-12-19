# Лабораторная работа № 4

Сравнение классификации обращений по ручным расшифровкам и результатам Vosk.
Категории: оплата, доставка, возврат, вопросы о товаре.

## Файлы

- `plan.csv` — план 32 записей с путями к WAV.
- `cards.csv` — ситуации, восстановленные по `csvs/dataset.csv`, не оригинальные карточки.
- `csvs/dataset.csv` — ручные расшифровки и разбиение train/test.
- `audio/` — записи.
- `requirements.txt` — зависимости Python.
- `report.txt` — результаты и разбор трёх примеров.
- `report_numbers.txt`, `metrics.json` — численные результаты.
- `csvs/predictions.csv`, `csvs/confusion_*.csv` — предсказания и матрицы ошибок.
- `frozen_experiment.json`, `run_metadata.json` — данные и параметры запуска.
- `viz/index.html` — готовая визуализация; открывается в браузере без сервера.

## Запуск

Из папки `lab4/`, Python 3.11+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py download-model
python main.py run --dataset csvs/dataset.csv --root . --output .
```

Для загрузки модели нужен интернет. Повторный запуск перезаписывает результаты.

## Перед сдачей

- [x] План, карточки, зависимости и отчёт на месте.
- [x] В плане 32 записи; все WAV доступны.
- [x] В отчёте есть метрики, три примера и ограничение по диктору.
- [ ] Если требуются оригинальные карточки, заменить восстановленные ситуации.
