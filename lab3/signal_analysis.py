"""ЛР №3. Временной и частотный анализ — Примакова Анна.

Модуль не изменяет WAV, не нормализует записи и не выбирает фильтр.
Остаток noisy - clean — ошибка относительно исходного эталона,
а не обязательно физический шум: корпус может менять усиление речи.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray
from scipy import signal

SNR_LEVELS = (0, 5, 10, 15)
FloatArray = NDArray[np.float64]
AudioReader = Callable[[Path], tuple[ArrayLike, int]]


def _samples(values: ArrayLike, name: str = "samples") -> FloatArray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name}: ожидается одномерная моно-запись; получено {raw.shape}.")
    if raw.size < 2:
        raise ValueError(f"{name}: нужно не менее двух отсчётов.")
    if raw.dtype.kind != "f":
        raise ValueError(f"{name}: нужны вещественные отсчёты в общей шкале WAV, не целые PCM.")
    samples = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{name}: обнаружены NaN или бесконечные значения.")
    return samples


def _sample_rate(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("Частота дискретизации должна быть положительным целым числом.")
    if value <= 0:
        raise ValueError("Частота дискретизации должна быть положительной.")
    return int(value)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name}: ожидается положительное целое число.")
    return int(value)


def compute_fft(
    samples: ArrayLike, sample_rate: int, *, n_fft: int | None = None
) -> tuple[FloatArray, FloatArray]:
    """Частоты (Гц) и односторонний амплитудный FFT-спектр.

    Используется периодическое окно Hann с поправкой на coherent gain.
    DC и частота Найквиста не удваиваются. Дополнение нулями допустимо,
    но не улучшает физическое частотное разрешение. Среднее не вычитается.
    """
    samples = _samples(samples)
    sample_rate = _sample_rate(sample_rate)
    size = samples.size if n_fft is None else _positive_integer(n_fft, "n_fft")
    if size < samples.size:
        raise ValueError("n_fft не может обрезать исходную запись.")
    window = signal.windows.hann(samples.size, sym=False)
    amplitude = np.abs(np.fft.rfft(samples * window, n=size)) / window.sum()
    amplitude[1:] *= 2.0
    if size % 2 == 0:
        amplitude[-1] /= 2.0
    frequencies = np.fft.rfftfreq(size, d=1.0 / sample_rate)
    return frequencies, amplitude


def compute_spectrogram(
    samples: ArrayLike,
    sample_rate: int,
    *,
    window_size: int = 256,
    overlap: float = 0.75,
    n_fft: int = 512,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Вернуть частоты, центры окон и PSD в дБ относительно 1 FS²/Гц.

    Окно Hann, без вычитания среднего; PSD вычисляется в общей абсолютной
    шкале. Значения ниже -160 дБ ограничиваются только для отображения,
    исходные отсчёты при этом не меняются.
    """
    samples = _samples(samples)
    sample_rate = _sample_rate(sample_rate)
    window_size = _positive_integer(window_size, "window_size")
    n_fft = _positive_integer(n_fft, "n_fft")
    if not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("overlap должен принадлежать интервалу [0, 1).")
    segment_size = min(window_size, samples.size)
    if n_fft < segment_size:
        raise ValueError("n_fft должен быть не меньше фактической длины окна.")
    frequencies, times, density = signal.spectrogram(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=segment_size,
        noverlap=int(segment_size * overlap),
        nfft=n_fft,
        detrend=False,
        scaling="density",
        mode="psd",
    )
    density_db = 10.0 * np.log10(np.maximum(density, 1e-16))
    return frequencies, times, density_db


def _power_spectrum(samples: FloatArray, sample_rate: int) -> tuple[FloatArray, FloatArray]:
    segment_size = min(256, samples.size)
    return signal.welch(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=segment_size,
        noverlap=segment_size // 2,
        nfft=512,
        detrend=False,
        scaling="density",
    )


def _snr(clean: FloatArray, residual: FloatArray) -> float:
    clean_energy = float(np.dot(clean, clean))
    error_energy = float(np.dot(residual, residual))
    if clean_energy == 0.0:
        return float("nan") if error_energy == 0.0 else float("-inf")
    if error_energy == 0.0:
        return float("inf")
    return float(10.0 * (np.log10(clean_energy) - np.log10(error_energy)))


def analyze_noise(
    clean: ArrayLike,
    noisy: ArrayLike,
    sample_rate: int,
    *,
    alignment_verified: bool = False,
    band_edges_hz: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Измерить остаток для уже сопоставленной и выровненной пары.

    Вызывающий код проверяет ID и частоты обоих WAV и явно подтверждает
    временную привязку. Равная длина сама по себе не доказывает выравнивание.
    Кросс-корреляция даёт диагностический лаг, но при сильном шуме не может
    надёжно подтвердить или опровергнуть соответствие отсчётов.
    """
    clean = _samples(clean, "clean")
    noisy = _samples(noisy, "noisy")
    sample_rate = _sample_rate(sample_rate)
    if clean.shape != noisy.shape:
        raise ValueError("clean и noisy имеют разную длину; молчаливое обрезание запрещено.")
    if alignment_verified is not True:
        raise ValueError("Подтвердите временное соответствие пары: alignment_verified=True.")
    residual = noisy - clean
    if not np.all(np.isfinite(residual)):
        raise ValueError("Переполнение при вычислении остатка noisy - clean.")

    nyquist = sample_rate / 2.0
    if band_edges_hz is None:
        edges = np.array([0.0, *[edge for edge in (300.0, 1000.0, 2000.0) if edge < nyquist], nyquist])
    else:
        edges = np.asarray(band_edges_hz, dtype=np.float64)
    if (
        edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges))
        or edges[0] != 0.0 or edges[-1] != nyquist or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Границы полос должны строго возрастать от 0 до sample_rate / 2.")

    frequencies, clean_psd = _power_spectrum(clean, sample_rate)
    _, residual_psd = _power_spectrum(residual, sample_rate)
    clean_power = float(clean_psd.sum())
    residual_power = float(residual_psd.sum())
    clean_rms = float(np.sqrt(np.mean(clean * clean)))
    residual_rms = float(np.sqrt(np.mean(residual * residual)))
    clean_norm = clean_psd / clean_power if clean_power else np.zeros_like(clean_psd)
    residual_norm = residual_psd / residual_power if residual_power else np.zeros_like(residual_psd)

    # Убираем DC только в диагностике лага, не в спектрах и не в SNR.
    clean_centered = clean - clean.mean()
    noisy_centered = noisy - noisy.mean()
    max_lag = min(round(0.05 * sample_rate), clean.size - 1)
    diagnostic_lag: int | None = None
    if np.any(clean_centered) and np.any(noisy_centered):
        correlation = signal.correlate(noisy_centered, clean_centered, mode="full", method="fft")
        center = clean.size - 1
        local = correlation[center - max_lag:center + max_lag + 1]
        diagnostic_lag = int(np.argmax(local) - max_lag)

    result: dict[str, Any] = {
        "duration_s": clean.size / sample_rate,
        "sample_rate_hz": sample_rate,
        "clean_rms": clean_rms,
        "noisy_rms": float(np.sqrt(np.mean(noisy * noisy))),
        "residual_rms": residual_rms,
        "residual_peak_amplitude": float(np.max(np.abs(residual))),
        "measured_snr_db": _snr(clean, residual),
        "residual_peak_frequency_hz": float(frequencies[np.argmax(residual_psd)]) if residual_power else np.nan,
        "residual_centroid_hz": float(np.dot(frequencies, residual_norm)) if residual_power else np.nan,
        "spectral_overlap": float(np.minimum(clean_norm, residual_norm).sum()) if clean_power and residual_power else np.nan,
        "diagnostic_lag_samples": diagnostic_lag,
        "alignment_verified": True,
        "residual_definition": "noisy - clean; error relative to unchanged reference",
    }
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (frequencies >= low) & (frequencies < high)
        if index == edges.size - 2:
            mask = (frequencies >= low) & (frequencies <= high)
        label = f"{low:g}_{high:g}hz"
        result[f"clean_fraction_{label}"] = float(clean_norm[mask].sum()) if clean_power else np.nan
        result[f"residual_fraction_{label}"] = float(residual_norm[mask].sum()) if residual_power else np.nan
    return result


def _comparison(
    clean: ArrayLike, noisy_by_snr: Mapping[int, ArrayLike], sample_rate: int
) -> tuple[int, list[tuple[str, FloatArray]]]:
    sample_rate = _sample_rate(sample_rate)
    clean = _samples(clean, "clean")
    if set(noisy_by_snr) != set(SNR_LEVELS):
        raise ValueError("Нужны ровно четыре версии: 0, 5, 10 и 15 дБ.")
    recordings = [("Clean — исходный эталон", clean)]
    for level in SNR_LEVELS:
        noisy = _samples(noisy_by_snr[level], f"noisy {level} dB")
        if noisy.size != clean.size:
            raise ValueError(f"Версия {level} дБ отличается по длине от clean.")
        recordings.append((f"Noisy — номинальный SNR {level} дБ", noisy))
    return sample_rate, recordings


def _figure(title: str, *, sharey: bool = True) -> tuple[Figure, Any]:
    figure = Figure(figsize=(12, 13), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(5, 1, sharex=True, sharey=sharey)
    figure.suptitle(title, fontsize=14)
    return figure, axes


def _save_figure(figure: Figure, output_path: Path | str) -> Path:
    path = Path(output_path)
    if path.suffix.lower() != ".png":
        raise ValueError("Обзорные рисунки сохраняются в PNG; укажите расширение .png.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            figure.savefig(handle, format="png", dpi=150)
    finally:
        figure.clear()
    return path


def plot_waveforms(
    clean: ArrayLike,
    noisy_by_snr: Mapping[int, ArrayLike],
    sample_rate: int,
    output_path: Path | str,
    *,
    phrase_id: str = "",
) -> Path:
    """Сохранить пять waveform с общей шкалой амплитуды без нормировки."""
    sample_rate, recordings = _comparison(clean, noisy_by_snr, sample_rate)
    figure, axes = _figure(f"{phrase_id}: амплитуда во времени")
    peak = max(float(np.max(np.abs(samples))) for _, samples in recordings)
    limit = 1.05 * peak if peak else 1.0
    for axis, (label, samples) in zip(axes, recordings):
        axis.plot(np.arange(samples.size) / sample_rate, samples, linewidth=0.5)
        axis.set(title=label, ylabel="Амплитуда, FS", ylim=(-limit, limit))
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Время, с")
    axes[-1].set_xlim(0, recordings[0][1].size / sample_rate)
    return _save_figure(figure, output_path)


def plot_fft_comparison(
    clean: ArrayLike,
    noisy_by_snr: Mapping[int, ArrayLike],
    sample_rate: int,
    output_path: Path | str,
    *,
    phrase_id: str = "",
) -> Path:
    """Сохранить амплитудные FFT-спектры с одинаковым окном и шкалой."""
    sample_rate, recordings = _comparison(clean, noisy_by_snr, sample_rate)
    spectra = [compute_fft(samples, sample_rate) for _, samples in recordings]
    figure, axes = _figure(f"{phrase_id}: FFT, окно Hann")
    maximum = max(float(amplitude.max()) for _, amplitude in spectra)
    for axis, (label, _), (frequencies, amplitude) in zip(axes, recordings, spectra):
        axis.plot(frequencies, amplitude, linewidth=0.7)
        axis.set(title=label, ylabel="Амплитуда, FS", ylim=(0, maximum * 1.05 if maximum else 1))
        axis.grid(alpha=0.25)
    axes[-1].set(xlabel="Частота, Гц", xlim=(0, sample_rate / 2))
    return _save_figure(figure, output_path)


def plot_spectrograms(
    clean: ArrayLike,
    noisy_by_snr: Mapping[int, ArrayLike],
    sample_rate: int,
    output_path: Path | str,
    *,
    phrase_id: str = "",
    window_size: int = 256,
    overlap: float = 0.75,
    n_fft: int = 512,
) -> Path:
    """Сохранить пять спектрограмм с единой абсолютной цветовой шкалой."""
    sample_rate, recordings = _comparison(clean, noisy_by_snr, sample_rate)
    spectra = [
        compute_spectrogram(samples, sample_rate, window_size=window_size, overlap=overlap, n_fft=n_fft)
        for _, samples in recordings
    ]
    lower = min(float(density.min()) for _, _, density in spectra)
    upper = max(float(density.max()) for _, _, density in spectra)
    if lower == upper:
        upper = lower + 1.0
    figure, axes = _figure(f"{phrase_id}: спектрограммы, окно Hann")
    for axis, (label, _), (frequencies, times, density) in zip(axes, recordings, spectra):
        image = axis.pcolormesh(times, frequencies, density, shading="auto", cmap="magma", vmin=lower, vmax=upper)
        axis.set(title=label, ylabel="Частота, Гц", ylim=(0, sample_rate / 2))
    axes[-1].set(xlabel="Время, с", xlim=(0, recordings[0][1].size / sample_rate))
    figure.colorbar(image, ax=list(axes), label="PSD, дБ относительно 1 FS²/Гц")
    return _save_figure(figure, output_path)


def _check_path_id(path: Path, phrase_id: str) -> None:
    identifiers = re.findall(r"(?<![a-z0-9])sp(?:0[1-9]|[12][0-9]|30)(?![0-9])", path.stem.lower())
    if identifiers != [phrase_id]:
        raise ValueError(f"Имя {path.name} не подтверждает единственный ID {phrase_id}.")


def run_analysis(
    pairs: Sequence[Mapping[str, Any]],
    phrase_ids: Sequence[str],
    output_dir: Path | str,
    *,
    alignment_verified: bool = False,
    read_audio: AudioReader | None = None,
    dataset_root: Path | str | None = None,
) -> pd.DataFrame:
    """Подготовить 12 строк noise_analysis.csv и девять обзорных рисунков.

    pairs — результат data_loader.build_pairs: phrase_id, nominal_snr_db,
    clean_path, noisy_path. Если reader не передан, используется только
    общая функция data_loader.read_audio. Остальные 108 пар здесь не читаются:
    аудит всех 150 WAV — ответственность data_loader.py.
    """
    phrase_ids = tuple(phrase_ids)
    if len(phrase_ids) != 3 or len(set(phrase_ids)) != 3:
        raise ValueError("Выберите ровно три разных ID фраз.")
    if any(not isinstance(value, str) or not re.fullmatch(r"sp(?:0[1-9]|[12][0-9]|30)", value) for value in phrase_ids):
        raise ValueError("ID фразы должен иметь вид sp01–sp30.")
    if alignment_verified is not True:
        raise ValueError("До анализа необходимо проверить временную привязку пар.")
    if read_audio is None:
        from data_loader import read_audio

    selected: dict[tuple[str, int], Mapping[str, Any]] = {}
    for pair in pairs:
        phrase_id = pair["phrase_id"]
        if phrase_id not in phrase_ids:
            continue
        level = pair["nominal_snr_db"]
        if isinstance(level, (bool, np.bool_)) or level not in SNR_LEVELS:
            raise ValueError(f"{phrase_id}: неверный номинальный SNR {level}.")
        key = (phrase_id, int(level))
        if key in selected:
            raise ValueError(f"Повторная пара: {phrase_id}, {level} дБ.")
        selected[key] = pair
    expected = {(phrase_id, level) for phrase_id in phrase_ids for level in SNR_LEVELS}
    missing = expected - selected.keys()
    if missing:
        raise ValueError(f"Не найдены пары: {sorted(missing)}.")

    root = Path(dataset_root).resolve() if dataset_root is not None else None

    def portable_path(path: Path) -> str:
        # Относительные пути делают CSV переносимым и не публикуют путь профиля.
        return path.relative_to(root).as_posix() if root is not None else str(path)

    output_dir = Path(output_dir)
    figure_paths = [output_dir / "figures" / f"{phrase_id}_{kind}.png" for phrase_id in phrase_ids for kind in ("waveforms", "fft", "spectrograms")]
    table_path = output_dir / "noise_analysis.csv"
    occupied = [path for path in [table_path, *figure_paths] if path.exists()]
    if occupied:
        raise FileExistsError(f"Результаты уже существуют; выберите новую папку: {occupied[0]}")

    rows: list[dict[str, Any]] = []
    recordings_by_phrase: dict[str, tuple[FloatArray, dict[int, FloatArray], int]] = {}
    for phrase_id in phrase_ids:
        clean_paths = {Path(selected[(phrase_id, level)]["clean_path"]).resolve() for level in SNR_LEVELS}
        if len(clean_paths) != 1:
            raise ValueError(f"{phrase_id}: четыре уровня ссылаются на разные clean.")
        clean_path = clean_paths.pop()
        _check_path_id(clean_path, phrase_id)
        clean_values, clean_rate = read_audio(clean_path)
        clean = _samples(clean_values, str(clean_path))
        clean_rate = _sample_rate(clean_rate)
        noisy_by_snr: dict[int, FloatArray] = {}
        for level in SNR_LEVELS:
            noisy_path = Path(selected[(phrase_id, level)]["noisy_path"]).resolve()
            _check_path_id(noisy_path, phrase_id)
            if noisy_path == clean_path:
                raise ValueError(f"{phrase_id}: noisy_path совпадает с clean_path.")
            noisy_values, noisy_rate = read_audio(noisy_path)
            noisy_rate = _sample_rate(noisy_rate)
            if clean_rate != noisy_rate:
                raise ValueError(f"{phrase_id}, {level} дБ: частоты clean/noisy различаются.")
            noisy = _samples(noisy_values, str(noisy_path))
            measurements = analyze_noise(clean, noisy, clean_rate, alignment_verified=True)
            rows.append({
                "phrase_id": phrase_id,
                "nominal_snr_db": level,
                "clean_path": portable_path(clean_path),
                "noisy_path": portable_path(noisy_path),
                **measurements,
            })
            noisy_by_snr[level] = noisy
        recordings_by_phrase[phrase_id] = (clean, noisy_by_snr, clean_rate)

    # Все входные данные проверены до создания результатов.
    for phrase_id, (clean, noisy_by_snr, sample_rate) in recordings_by_phrase.items():
        for kind, plotter in (("waveforms", plot_waveforms), ("fft", plot_fft_comparison), ("spectrograms", plot_spectrograms)):
            plotter(clean, noisy_by_snr, sample_rate, output_dir / "figures" / f"{phrase_id}_{kind}.png", phrase_id=phrase_id)
    table = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    with table_path.open("x", encoding="utf-8-sig", newline="") as handle:
        table.to_csv(handle, index=False, na_rep="NaN")
    return table


def main(argv: Sequence[str] | None = None) -> int:
    """Самостоятельный запуск этапа анализа через командный data_loader."""
    parser = argparse.ArgumentParser(description="ЛР №3 — анализ сигналов, Примакова Анна")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--noise", default="car",
                        choices=("train", "babble", "car", "restaurant", "street", "airport"))
    parser.add_argument("--phrases", nargs=3, default=("sp01", "sp10", "sp20"))
    parser.add_argument("--output", type=Path, default=Path("results/signal_analysis"))
    parser.add_argument(
        "--confirm-alignment", action="store_true",
        help="Подтвердить исходную временную привязку сопоставленных WAV NOIZEUS.",
    )
    args = parser.parse_args(argv)
    if not args.confirm_alignment:
        parser.error("Нужен --confirm-alignment: равная длина не доказывает выравнивание.")

    from data_loader import build_pairs, read_audio, scan_dataset

    summary = scan_dataset(args.dataset, args.noise)
    pairs = build_pairs(summary)
    table = run_analysis(
        pairs, args.phrases, args.output,
        alignment_verified=True, read_audio=read_audio, dataset_root=args.dataset,
    )
    print(f"Проверено {len(summary)} WAV; построено {len(pairs)} пар.")
    print(f"Сохранено {len(table)} строк анализа и 9 рисунков: {args.output.resolve()}")
    print("Диагностический лаг (не автоматическая проверка синхронизации):")
    print(table[["phrase_id", "nominal_snr_db", "diagnostic_lag_samples"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
