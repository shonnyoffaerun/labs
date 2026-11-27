import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

"""
Data loader - модуль чтения WAV, проверки датасета NOIZEUS и сопоставления записей.
Авторство: Кравченко Д.А, МТ-201

Аудио возвращается как одномерный массив float64 без нормализации громкости.
Для PCM используется шкала soundfile: полный диапазон примерно от -1 до 1.
Тип шума и номинальный SNR определяются по папкам и сверяются с именем файла.
Для clean поля noise_type и nominal_snr_db не заполнены.
Пути в таблице абсолютные, в парах представлены объектами pathlib.Path.
Сохранение таблицы: summary.to_csv(path, index=False, encoding="utf-8-sig").
"""

PHRASE_IDS = tuple(f"sp{i:02d}" for i in range(1, 31))
SNR_LEVELS = (0, 5, 10, 15)
NOISE_TYPES = ("train", "babble", "car", "restaurant", "street", "airport")
FILENAME_PATTERN = re.compile(
    r"(?P<phrase>sp\d{2})(?:_(?P<noise>[a-z]+)_sn(?P<snr>0|5|10|15))?",
    re.IGNORECASE,
)
BIT_DEPTHS = {
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}
SUMMARY_COLUMNS = [
    "path", "filename", "phrase_id", "kind", "noise_type", "nominal_snr_db",
    "duration_s", "sample_rate_hz", "channels", "bit_depth",
    "min_amplitude", "max_amplitude", "peak_amplitude", "rms",
]


def _read_wav(path):
    """Прочитать WAV вместе с метаданными, не исправляя неожиданный формат."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"WAV-файл не найден: {path}")
    if path.suffix.lower() != ".wav":
        raise ValueError(f"Ожидалось расширение .wav: {path}")

    # Некоторые библиотеки читают обрезанный WAV без ошибки. Проверяем RIFF.
    with path.open("rb") as handle:
        header = handle.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError(f"Файл не является RIFF/WAV: {path}")
    declared_size = struct.unpack("<I", header[4:8])[0] + 8
    if declared_size != path.stat().st_size:
        raise ValueError(f"Размер файла не соответствует заголовку WAV: {path}")

    try:
        with sf.SoundFile(path) as audio:
            info = sf.info(path)
            if info.format not in ("WAV", "WAVEX"):
                raise ValueError(f"Неожиданный формат {info.format}: {path}")
            if info.subtype not in BIT_DEPTHS:
                raise ValueError(f"Неподдерживаемая разрядность {info.subtype}: {path}")
            if info.channels != 1:
                raise ValueError(f"Ожидался один канал, найдено {info.channels}: {path}")
            if info.frames <= 0 or info.samplerate <= 0:
                raise ValueError(f"Пустая запись или неверная частота дискретизации: {path}")
            samples = audio.read(dtype="float64", always_2d=False)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"Не удалось прочитать WAV {path}: {exc}") from exc

    if len(samples) != info.frames:
        raise ValueError(f"Прочитаны не все отсчёты: {path}")
    if not np.isfinite(samples).all():
        raise ValueError(f"В записи есть NaN или бесконечные амплитуды: {path}")
    return samples, info


def read_audio(path) -> tuple[np.ndarray, int]:
    """Вернуть (samples, sample_rate); без ресемплинга, обрезки и сведения каналов."""
    samples, info = _read_wav(path)
    return samples, info.samplerate


def _parse_filename(path, kind, noise_type, nominal_snr_db):
    """Извлечь ID и проверить соответствие имени папке датасета."""
    path = Path(path)
    match = FILENAME_PATTERN.fullmatch(path.stem)
    if match is None or match["phrase"].lower() not in PHRASE_IDS:
        raise ValueError(f"Некорректное имя WAV или ID вне sp01–sp30: {path}")
    if kind == "clean":
        if match["noise"] is not None:
            raise ValueError(f"В папке clean обнаружено имя шумной записи: {path}")
    elif match["noise"] is not None:
        if (match["noise"].lower() != noise_type
                or int(match["snr"]) != nominal_snr_db):
            raise ValueError(f"Тип шума или SNR в имени не соответствует папке: {path}")
    # Допускаем и короткие имена sp01.wav в папках шумных записей.
    return match["phrase"].lower()


def scan_dataset(dataset_dir, noise_type) -> pd.DataFrame:
    """Проверить 30 clean + 120 noisy выбранного типа и вернуть характеристики.

    Другие типы шума не входят в аудит выбранного варианта. Все WAV внутри
    clean и noisy/<noise_type> проверяются, включая лишние и вложенные файлы.
    При ошибках частичная таблица не возвращается: выдаётся общий список.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Неизвестный тип шума: {noise_type}. Допустимы: {NOISE_TYPES}")
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    clean_dir = dataset_dir / "clean"
    noisy_dir = dataset_dir / "noisy" / noise_type
    groups = [(clean_dir, "clean", None)]
    groups.extend((noisy_dir / f"{snr}dB", "noisy", snr) for snr in SNR_LEVELS)
    errors = []
    rows = []
    expected_dirs = {folder for folder, _, _ in groups}

    for root in (clean_dir, noisy_dir):
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix.lower() == ".wav":
                    if path.parent not in expected_dirs:
                        errors.append(f"WAV в неожиданной папке: {path}")

    for folder, kind, snr in groups:
        if not folder.is_dir():
            errors.append(f"Папка не найдена: {folder}")
            continue
        files = sorted(path for path in folder.iterdir()
                       if path.is_file() and path.suffix.lower() == ".wav")
        if len(files) != 30:
            errors.append(f"В {folder} ожидалось 30 WAV, найдено {len(files)}")
        found_ids = set()
        for path in files:
            try:
                phrase_id = _parse_filename(path, kind, noise_type, snr)
                if phrase_id in found_ids:
                    errors.append(f"Повторная запись {phrase_id} в {folder}: {path.name}")
                found_ids.add(phrase_id)
                samples, info = _read_wav(path)
                rows.append({
                    "path": str(path),
                    "filename": path.name,
                    "phrase_id": phrase_id,
                    "kind": kind,
                    "noise_type": noise_type if kind == "noisy" else None,
                    "nominal_snr_db": snr,
                    "duration_s": len(samples) / info.samplerate,
                    "sample_rate_hz": info.samplerate,
                    "channels": info.channels,
                    "bit_depth": BIT_DEPTHS[info.subtype],
                    "min_amplitude": float(np.min(samples)),
                    "max_amplitude": float(np.max(samples)),
                    "peak_amplitude": float(np.max(np.abs(samples))),
                    "rms": float(np.sqrt(np.mean(samples ** 2))),
                })
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
        missing = sorted(set(PHRASE_IDS) - found_ids)
        if missing:
            errors.append(f"В {folder} отсутствуют ID: {', '.join(missing)}")

    if errors:
        raise ValueError("Аудит датасета не пройден:\n" + "\n".join(errors))
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    summary["nominal_snr_db"] = summary["nominal_snr_db"].astype("Int64")
    # Длины и sample rate должны совпадать с эталонами уже на этапе аудита.
    build_pairs(summary)
    return summary


def build_pairs(summary_df) -> list[dict]:
    """Построить 120 пар и проверить ID, sample rate и точное число отсчётов.

    Проверяется полный датасет одного варианта, а не выборка из трёх фраз.
    WAV перечитываются: длина не восстанавливается округлением duration_s.
    Отсчёты сопоставляются по исходным индексам корпуса NOIZEUS; наличие
    одинаковых длин само по себе не доказывает временную синхронизацию.
    Оценка задержки и анализ остатка выполняются в signal_analysis/evaluator.
    """
    missing_columns = set(SUMMARY_COLUMNS) - set(summary_df.columns)
    if missing_columns:
        raise ValueError(f"В таблице нет колонок: {', '.join(sorted(missing_columns))}")
    if len(summary_df) != 150:
        raise ValueError(f"Ожидалось 150 строк, получено {len(summary_df)}")
    if not summary_df["kind"].isin(["clean", "noisy"]).all():
        raise ValueError("В таблице неизвестный тип записи (kind)")
    if summary_df["path"].isna().any():
        raise ValueError("В таблице отсутствует путь к WAV")
    paths = [Path(path).expanduser().resolve() for path in summary_df["path"]]
    if len(set(paths)) != 150:
        raise ValueError("В таблице повторяются пути к WAV")
    clean = summary_df[summary_df["kind"] == "clean"]
    noisy = summary_df[summary_df["kind"] == "noisy"]
    if len(clean) != 30 or set(clean["phrase_id"]) != set(PHRASE_IDS):
        raise ValueError("Нужны ровно 30 разных чистых записей sp01–sp30")
    if clean[["noise_type", "nominal_snr_db"]].notna().any().any():
        raise ValueError("У чистых записей noise_type и nominal_snr_db должны быть пустыми")
    noises = noisy["noise_type"].drop_duplicates().tolist()
    if len(noises) != 1 or noises[0] not in NOISE_TYPES:
        raise ValueError("Шумные записи должны относиться к одному допустимому типу шума")
    if not noisy["nominal_snr_db"].isin(SNR_LEVELS).all():
        raise ValueError("Номинальные SNR должны быть 0, 5, 10 или 15 дБ")
    for snr in SNR_LEVELS:
        group = noisy[noisy["nominal_snr_db"] == snr]
        if len(group) != 30 or set(group["phrase_id"]) != set(PHRASE_IDS):
            raise ValueError(f"Для {snr} дБ нужны 30 разных записей sp01–sp30")

    clean_audio = {}
    clean_paths = {}
    for row in clean.itertuples(index=False):
        path = Path(row.path).expanduser().resolve()
        if _parse_filename(path, "clean", None, None) != row.phrase_id:
            raise ValueError(f"ID в таблице не соответствует имени: {path}")
        clean_audio[row.phrase_id] = read_audio(path)
        clean_paths[row.phrase_id] = path

    pairs = []
    for row in noisy.sort_values(["phrase_id", "nominal_snr_db"]).itertuples(index=False):
        path = Path(row.path).expanduser().resolve()
        snr = int(row.nominal_snr_db)
        if _parse_filename(path, "noisy", row.noise_type, snr) != row.phrase_id:
            raise ValueError(f"ID в таблице не соответствует имени: {path}")
        samples, sample_rate = read_audio(path)
        reference, reference_rate = clean_audio[row.phrase_id]
        if sample_rate != reference_rate:
            raise ValueError(f"Sample rate не совпадает с эталоном: {path}")
        if len(samples) != len(reference):
            raise ValueError(f"Число отсчётов не совпадает с эталоном: {path}")
        pairs.append({
            "phrase_id": row.phrase_id,
            "nominal_snr_db": snr,
            "clean_path": clean_paths[row.phrase_id],
            "noisy_path": path,
        })
    return pairs
