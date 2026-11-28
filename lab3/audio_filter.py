"""
Модуль: audio_filter.py
Автор: Тюлин Константин, МТ-201
Назначение: Частотная фильтрация речевых записей с шумом:
    1. Создание фильтра Баттерворта и проверка частот среза
    2. Фильтрация без изменения длины и фазовой задержки
    3. Расчёт амплитудно-частотной характеристики
    4. Сохранение обработанных WAV и параметров фильтра
"""

import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

FILTER_TYPE = "bandstop"
CUTOFF_HZ = (750, 850)
FILTER_ORDER = 2

def design_filter(sample_rate, filter_type, cutoff_hz, order):
    """Проверяет частоты и создаёт фильтр Баттерворта в формате SOS
    Для ФНЧ и ФВЧ нужна одна частота в Гц, для полосового и режекторного — две
    """
    if sample_rate <= 0:
        raise ValueError("Частота дискретизации должна быть положительной")

    if filter_type not in ("lowpass", "highpass", "bandpass", "bandstop"):
        raise ValueError("Тип фильтра: lowpass, highpass, bandpass или bandstop")

    cutoff = np.atleast_1d(np.asarray(cutoff_hz, dtype=np.float64))
    if filter_type in ("bandpass", "bandstop"):
        count = 2
    else:
        count = 1
    if cutoff.shape != (count,):
        raise ValueError(f"Для {filter_type} требуется частот среза: {count}")
    if not np.all((cutoff > 0) & (cutoff < sample_rate / 2)):
        raise ValueError("Частоты среза должны быть между 0 и sample_rate / 2")
    if count == 2 and cutoff[0] >= cutoff[1]:
        raise ValueError("Нижняя частота должна быть меньше верхней")

    cutoff = float(cutoff[0]) if count == 1 else cutoff
    return signal.butter(
        order, cutoff, btype=filter_type, fs=sample_rate, output="sos"
    )

def apply_filter(samples, sos):
    """Фильтрует запись в обе стороны, сохраняя длину и убирая фазовую задержку"""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError("Ожидается одномерный моносигнал")
    return signal.sosfiltfilt(sos, samples)

def get_frequency_response(sos, sample_rate):
    """Возвращает частоты в Гц и АЧХ с учётом двух проходов фильтра"""
    frequencies, response = signal.sosfreqz(sos, worN=2048, fs=sample_rate)
    return frequencies, np.abs(response) ** 2

def save_filtered(path, samples, sample_rate):
    """Сохраняет запись в WAV float64 без нормировки и обрезки амплитуд
    Путь должен отличаться от исходного, иначе будет перезаписан оригинал
    """
    path = Path(path)
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError("Ожидается одномерный моносигнал")
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, samples)

def save_filter_config(path, sample_rate, filter_type, cutoff_hz, order):
    sos = design_filter(sample_rate, filter_type, cutoff_hz, order)
    cutoff = np.asarray(cutoff_hz, dtype=np.float64)
    config = {
        "filter_family": "butterworth",
        "filter_type": filter_type,
        "sample_rate_hz": sample_rate,
        "cutoff_hz": cutoff.tolist(),
        "order": order,
        "method": "sosfiltfilt",
        "wav_subtype": "DOUBLE",
        "sos": sos.tolist(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
