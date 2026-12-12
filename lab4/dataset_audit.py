"""Лабораторная работа № 4. Автор: Шагиев Даниил, МТ-201.

Контракт: card_id,wav_path,label (или category),split,speaker_id,transcript_manual.
План может не содержать последние два поля; аудит не исправляет WAV.
"""
import hashlib
import re
import wave
from pathlib import Path

import pandas as pd

LABELS = ("payment", "delivery", "return", "product")
CARD_PATTERN = re.compile(r"V01-(payment|delivery|return|product)-([AB])([1-4])")


def read_manifest(path):
    path = Path(path).resolve()
    table = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    # В командном dataset.csv целевой класс называется category.
    # Сохраняем исходную колонку для viz, добавляя внутренний псевдоним label.
    if "category" in table:
        if "label" in table and not table["label"].equals(table["category"]):
            raise ValueError("Колонки label и category содержат разные значения")
        if "label" not in table:
            table["label"] = table["category"]
    required = {"card_id", "wav_path", "label", "split"}
    if not required.issubset(table.columns):
        raise ValueError(f"В CSV необходимы колонки: {sorted(required)}")
    if "speaker_id" not in table:
        table["speaker_id"] = "S01"
    if "transcript_manual" not in table:
        table["transcript_manual"] = ""
    return table


def resolve_wav(root, value):
    root = Path(root).resolve()
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"wav_path должен быть относительным: {value}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".wav":
        raise ValueError(f"Недопустимый wav_path: {value}")
    return path


def audit_dataset(table, root, *, require_manual=True):
    """Проверить баланс, карточки A/B, уникальность и PCM; вернуть аудит WAV.

    Проверка качества речи и дословности расшифровки остаётся за человеком.
    Совпадающие байты или PCM у разных карточек считаются ошибкой.
    """
    errors, rows, seen_paths, seen_audio = [], [], set(), set()
    if len(table) != 32:
        errors.append(f"Ожидалось 32 строки, получено {len(table)}")
    if table.card_id.duplicated().any():
        errors.append("Повторные card_id")
    for split in ("train", "test"):
        for label in LABELS:
            count = len(table[(table.split == split) & (table.label == label)])
            if count != 4:
                errors.append(f"{split}/{label}: нужно 4 строки, найдено {count}")
    for row in table.itertuples(index=False):
        try:
            match = CARD_PATTERN.fullmatch(row.card_id)
            if not match or match[1] != row.label or row.split != ("train" if match[2] == "A" else "test"):
                raise ValueError("card_id, label и split не соответствуют варианту 01 / A=train / B=test")
            if row.speaker_id != "S01":
                raise ValueError("В этом эксперименте speaker_id должен быть S01")
            if require_manual and not row.transcript_manual.strip():
                raise ValueError("Не заполнен transcript_manual")
            path = resolve_wav(root, row.wav_path)
            if path in seen_paths:
                raise ValueError("Повторный путь WAV")
            seen_paths.add(path)
            with wave.open(str(path), "rb") as audio:
                rate, channels = audio.getframerate(), audio.getnchannels()
                width, frames = audio.getsampwidth(), audio.getnframes()
                if (rate, channels, width, audio.getcomptype()) != (16000, 1, 2, "NONE") or frames <= 0:
                    raise ValueError("Нужен непустой WAV: 16000 Гц, mono, PCM 16 бит")
                pcm = audio.readframes(frames)
                if len(pcm) != frames * 2:
                    raise ValueError("Обрезанный PCM")
            digest = hashlib.sha256(pcm).hexdigest()
            if digest in seen_audio:
                raise ValueError("Одинаковое PCM-аудио у разных карточек")
            seen_audio.add(digest)
            rows.append({"card_id": row.card_id, "wav_path": row.wav_path,
                         "sample_rate_hz": rate, "channels": channels, "bit_depth": width * 8,
                         "frames": frames, "duration_s": frames / rate,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        except (ValueError, OSError, wave.Error, EOFError) as exc:
            errors.append(f"{row.card_id}: {exc}")
    if errors:
        raise ValueError("Аудит не пройден:\n" + "\n".join(errors))
    return pd.DataFrame(rows)


def write_csv(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")
