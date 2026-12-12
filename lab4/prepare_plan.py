"""ЛР № 4. Шагиев Даниил, МТ-201. План из имён реальных WAV.

Не создаёт содержание карточек и не подменяет ручные расшифровки.
Повторный запуск не перезаписывает существующие CSV.
"""
import argparse
from pathlib import Path

import pandas as pd

from dataset_audit import CARD_PATTERN, audit_dataset, write_csv


def prepare(audio_dir, output_dir):
    audio_dir, output_dir = Path(audio_dir).resolve(), Path(output_dir).resolve()
    paths = sorted(audio_dir.glob("*.wav"))
    rows = []
    for path in paths:
        match = CARD_PATTERN.fullmatch(path.stem)
        if not match:
            raise ValueError(f"Неизвестная карточка: {path.name}")
        if not path.is_relative_to(output_dir):
            raise ValueError("Аудио должны находиться внутри папки проекта --output")
        rows.append({"card_id": path.stem, "wav_path": path.relative_to(output_dir).as_posix(),
                     "label": match[1], "split": "train" if match[2] == "A" else "test",
                     "speaker_id": "S01", "transcript_manual": ""})
    table = pd.DataFrame(rows, columns=["card_id", "wav_path", "label", "split", "speaker_id", "transcript_manual"])
    audit = audit_dataset(table, output_dir, require_manual=False)
    targets = [output_dir / "plan.csv", output_dir / "dataset_template.csv"]
    if any(path.exists() for path in targets):
        raise ValueError("plan.csv или dataset_template.csv уже существует; перезапись запрещена")
    for target in targets:
        write_csv(table, target)
    write_csv(audit, output_dir / "dataset_audit.csv")
    print(f"Подготовлены plan.csv и dataset_template.csv: {len(table)} строк")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=Path(__file__).resolve().parent / "tests/audio")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        prepare(args.audio, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
