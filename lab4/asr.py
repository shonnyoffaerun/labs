"""Лабораторная работа № 4. Автор: Шагиев Даниил, МТ-201.

Vosk без подсказок категорий. Каждый WAV получает новый recognizer.
Черновик ASR никогда автоматически не становится transcript_manual.
"""
import json
import wave
from pathlib import Path

from dataset_audit import resolve_wav

MODEL_NAME = "vosk-model-small-ru-0.22"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"


def load_model(path):
    from vosk import Model, SetLogLevel

    path = Path(path).resolve()
    if path.name != MODEL_NAME or not (path / "am" / "final.mdl").is_file():
        raise ValueError(f"Ожидается каталог распакованной модели {MODEL_NAME}: {path}")
    SetLogLevel(-1)
    return Model(str(path))


def transcribe_wav(path, model):
    from vosk import KaldiRecognizer

    parts = []
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError(f"Некорректный формат WAV: {path}")
        recognizer = KaldiRecognizer(model, 16000)
        while data := audio.readframes(4000):
            if recognizer.AcceptWaveform(data):
                parts.append(json.loads(recognizer.Result()).get("text", ""))
        parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
    return " ".join(part.strip() for part in parts if part.strip())


def transcribe_table(table, root, model_path):
    model = load_model(model_path)
    return [transcribe_wav(resolve_wav(root, row.wav_path), model)
            for row in table.itertuples(index=False)]
