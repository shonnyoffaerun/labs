"""Лабораторная работа № 4, вариант 01. Автор: Шагиев Даниил, МТ-201.

Команды: audit, draft, freeze, run, download-model. Справка: --help.
"""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from asr import MODEL_NAME, MODEL_URL, transcribe_table
from dataset_audit import audit_dataset, read_manifest, write_csv
from experiment import CONFIG, run_experiment


BASE = Path(__file__).resolve().parent


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def snapshot(table, audit):
    payload = {"dataset": table.to_dict(orient="records"),
               "audio": audit[["card_id", "sha256"]].to_dict(orient="records"), "config": CONFIG}
    payload["fingerprint"] = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return payload


def download_model(destination):
    """Загрузка с официального сайта; распаковка без выхода за целевой каталог."""
    destination = Path(destination).resolve()
    if destination.name != MODEL_NAME:
        raise ValueError(f"Имя папки модели должно быть {MODEL_NAME}")
    if destination.exists():
        raise ValueError(f"Каталог уже существует, перезапись запрещена: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        temporary = Path(temporary)
        archive = temporary / "model.zip"
        print(f"Скачивание {MODEL_URL}", flush=True)
        with urllib.request.urlopen(MODEL_URL, timeout=120) as source, archive.open("wb") as target:
            shutil.copyfileobj(source, target)
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                target = (temporary / info.filename).resolve()
                if not target.is_relative_to(temporary / MODEL_NAME):
                    raise ValueError("Недопустимый путь в архиве модели")
                if info.external_attr >> 16 & 0o170000 == 0o120000:
                    raise ValueError("Символические ссылки в архиве запрещены")
            zipped.extractall(temporary)
        source = temporary / MODEL_NAME
        if not (source / "am" / "final.mdl").is_file():
            raise ValueError("В архиве не найдена акустическая модель")
        source.rename(destination)
    print(f"Модель сохранена: {destination}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "draft", "freeze", "run", "download-model"))
    parser.add_argument("--dataset", type=Path, default=BASE / "dataset.csv",
                        help="dataset.csv; для draft/audit можно передать plan.csv")
    parser.add_argument("--root", type=Path, default=None, help="База wav_path (по умолчанию папка CSV)")
    parser.add_argument("--output", type=Path, default=BASE, help="Папка результатов")
    parser.add_argument("--model", type=Path, default=BASE / "models" / MODEL_NAME)
    parser.add_argument("--allow-missing-manual", action="store_true", help="Только audit до ручной разметки")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "download-model":
        download_model(args.model)
        return
    if args.allow_missing_manual and args.command != "audit":
        raise ValueError("--allow-missing-manual разрешён только для audit")
    table = read_manifest(args.dataset)
    root = args.root or args.dataset.resolve().parent
    audit = audit_dataset(table, root, require_manual=(args.command != "draft" and not args.allow_missing_manual))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(audit, args.output / "dataset_audit.csv")
    balance = table.groupby(["label", "split"]).size().unstack(fill_value=0).reset_index()
    write_csv(balance, args.output / "split_balance.csv")
    print("Аудит пройден: 32 WAV, по 4 train и 4 test на класс.")
    if args.command == "audit":
        return
    if args.command == "draft":
        result = table.copy()
        result["transcript_asr_draft"] = transcribe_table(table, root, args.model)
        # transcript_manual остаётся без изменений: ASR — не эталон.
        write_csv(result, args.output / "transcription_drafts.csv")
        print("Черновики сохранены; нужна проверка человеком по аудио.")
        return
    frozen = snapshot(table, audit)
    lock_path = args.output / "frozen_experiment.json"
    if args.command == "freeze":
        if lock_path.exists():
            raise ValueError("Эксперимент уже зафиксирован. Не удаляйте фиксацию ради подбора по test.")
        save_json(frozen, lock_path)
        print("Зафиксированы данные, SHA256 аудио и настройки. Следующий шаг: run.")
        return
    if not lock_path.is_file():
        raise ValueError("Сначала заморозьте размеченный датасет командой freeze")
    saved = json.loads(lock_path.read_text(encoding="utf-8"))
    if saved != frozen:
        raise ValueError("Данные, WAV или настройки изменились после freeze; запуск остановлен")
    test = table[table.split == "test"]
    texts = transcribe_table(test, root, args.model)
    predictions, matrices, metrics, cases, _ = run_experiment(table, texts)
    write_csv(predictions, args.output / "predictions.csv")
    for stage, matrix in matrices.items():
        write_csv(matrix, args.output / f"confusion_{stage}.csv")
    write_csv(cases, args.output / "case_studies.csv")
    save_json(metrics, args.output / "metrics.json")
    metadata = {"dataset_fingerprint": frozen["fingerprint"], "config": CONFIG,
                "python": sys.version, "vosk_model": MODEL_NAME,
                "versions": {name: importlib.metadata.version(name)
                             for name in ("numpy", "pandas", "scikit-learn", "vosk")}}
    save_json(metadata, args.output / "run_metadata.json")
    lines = [f"{key}: {value}" for key, value in metrics.items()]
    (args.output / "report_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)
