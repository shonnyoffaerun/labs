"""
Evaluator — модуль метрик и оценки результатов фильтрации NOIZEUS.
Авторство: Шагиев Даниил, МТ-201

Лабораторная работа № 3. Для подробного эксперимента используются
sp01, sp10 и sp20, каждая на уровнях 0, 5, 10 и 15 дБ.

Интерфейс для будущего main.py:
- calculate_snr(clean, test) рассчитывает SNR относительно исходного clean;
- evaluate_pair(clean, noisy, filtered, sample_rate) оценивает массивы;
- build_experiment_table(pairs, filtered_paths, filter_config) читает WAV
  через data_loader.read_audio и возвращает 24 строки для выбранных фраз;
- summarize_results(table) возвращает сводку по номинальным уровням;
- evaluate_original_pairs(pairs) считает исходный SNR, в том числе 120 пар;
- save_evaluation_results(table, output_dir) сохраняет метрики и сводку CSV.

pairs — результат data_loader.build_pairs. filtered_paths — словарь
{(phrase_id, nominal_snr_db): Path}. filter_config содержит filter_type,
order (либо filter_order), cutoff_hz. Конфигурацию выбирает audio_filter,
а не evaluator. cutoff_hz — число либо последовательность частот.

Правила для README: у before параметры фильтра и delta_snr_db пустые;
у after delta_snr_db = SNR_after - SNR_before. Эталон не фильтруется.
SNR при точном совпадении равен +inf; нулевой эталон недопустим.
Разность двух +inf не определена и записывается как NaN с комментарием.
CSV: table.to_csv(path, index=False, encoding="utf-8-sig").

Оценка задержки — диагностическая эвристика взаимной корреляции, а не
доказательство синхронизации или совпадения текста. При подозрении на сдвиг
выдаётся ошибка: сигналы не сдвигаются, не обрезаются и не нормализуются.
Признаки клиппинга также не доказывают физическое насыщение: одиночный
отсчёт на границе диапазона может быть допустимым пиком. Переполнение
массива до записи следует дополнительно проверять в audio_filter.py:
по уже насыщенному WAV невозможно восстановить исходный размер пика.
"""

import json
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import correlate, correlation_lags

from data_loader import BIT_DEPTHS, FILENAME_PATTERN, PHRASE_IDS, SNR_LEVELS, read_audio

# Лабораторная работа № 3: согласованные фразы sp01, sp10 и sp20.
SELECTED_PHRASES = ("sp01", "sp10", "sp20")
EXPERIMENT_COLUMNS = [
    "phrase_id", "nominal_snr_db", "stage", "filter_type", "filter_order",
    "cutoff_hz", "snr_db", "delta_snr_db", "peak_amplitude",
    "clipping_detected", "comment",
]


def _as_audio(samples, name):
    """Проверить моноаудио и привести к float64 без изменения масштаба."""
    raw = np.asarray(samples)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name}: ожидался вещественный числовой массив")
    if raw.dtype.kind in "iu":
        raise ValueError(f"{name}: используйте float64 из data_loader.read_audio, не PCM int")
    audio = np.asarray(raw, dtype=np.float64)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError(f"{name}: ожидался непустой одномерный сигнал")
    if not np.isfinite(audio).all():
        raise ValueError(f"{name}: обнаружены NaN или бесконечные амплитуды")
    return audio


def _same_length(reference, test):
    if reference.shape != test.shape:
        raise ValueError(
            f"Число отсчётов не совпадает: {reference.size} и {test.size}; "
            "автоматическая обрезка запрещена"
        )


def _validate_sample_rate(sample_rate):
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("sample_rate должен быть положительным целым числом")


def calculate_snr(clean, test) -> float:
    """10*log10(sum(clean²)/sum((clean-test)²)), без подгонки усиления.

    Для массивов ID, sample rate и синхронизацию проверяет вызывающий код.
    Общий масштаб ниже применяется только для численной устойчивости
    формулы и одинаков для обоих сигналов; это не нормализация громкости.
    """
    clean = _as_audio(clean, "clean")
    test = _as_audio(test, "test")
    _same_length(clean, test)
    scale = max(float(np.max(np.abs(clean))), float(np.max(np.abs(test))))
    if not np.any(clean):
        raise ValueError("SNR не определён для нулевого чистого эталона")
    reference = clean / scale
    error = reference - test / scale
    signal_energy = float(np.dot(reference, reference))
    error_energy = float(np.dot(error, error))
    if signal_energy == 0:
        raise ValueError("Энергия эталона слишком мала для устойчивого расчёта SNR")
    if error_energy == 0:
        return float("inf")
    return float(10.0 * (np.log10(signal_energy) - np.log10(error_energy)))


def check_alignment(clean, test, sample_rate, *, max_lag_ms=50.0,
                    tolerance_samples=1) -> dict:
    """Оценить сдвиг test относительно clean; положительный lag = test запаздывает.

    Проверяется окно +/- max_lag_ms. Большие задержки и ненадёжная
    корреляция требуют отдельного исследования в signal_analysis.py.
    Сдвиг > tolerance_samples или максимум на границе окна вызывает ошибку.
    Центрирование/масштабирование используется только в диагностике,
    не изменяя массивов, по которым затем считается SNR.
    """
    _validate_sample_rate(sample_rate)
    clean = _as_audio(clean, "alignment reference")
    test = _as_audio(test, "alignment test")
    _same_length(clean, test)
    if not np.isfinite(max_lag_ms) or max_lag_ms <= 0:
        raise ValueError("max_lag_ms должен быть положительным конечным числом")
    if (isinstance(tolerance_samples, bool)
            or not isinstance(tolerance_samples, Integral) or tolerance_samples < 0):
        raise ValueError("tolerance_samples должен быть неотрицательным целым числом")
    reference = clean / max(float(np.max(np.abs(clean))), np.finfo(float).tiny)
    candidate = test / max(float(np.max(np.abs(test))), np.finfo(float).tiny)
    reference = reference - reference.mean()
    candidate = candidate - candidate.mean()
    denominator = float(np.linalg.norm(reference) * np.linalg.norm(candidate))
    if denominator == 0:
        raise ValueError("Нельзя проверить синхронизацию постоянного или нулевого сигнала")
    limit = min(int(round(sample_rate * max_lag_ms / 1000)), clean.size - 1)
    if limit <= tolerance_samples:
        raise ValueError("Запись или окно слишком коротки для проверки задержки")
    correlations = correlate(candidate, reference, mode="full", method="fft")
    lags = correlation_lags(candidate.size, reference.size, mode="full")
    mask = np.abs(lags) <= limit
    values = correlations[mask]
    local_lags = lags[mask]
    index = int(np.argmax(values))
    lag = int(local_lags[index])
    coefficient = float(values[index] / denominator)
    if abs(lag) == limit or abs(lag) > tolerance_samples:
        raise ValueError(
            f"Подозрение на временной сдвиг: {lag} отсчётов "
            f"({1000 * lag / sample_rate:.3f} мс), корреляция {coefficient:.3f}. "
            "Проверьте соответствие записей; автоматическое выравнивание запрещено"
        )
    if coefficient <= 0:
        raise ValueError("Положительная корреляция не обнаружена: проверьте записи")
    return {"lag_samples": lag, "correlation": coefficient}


def check_clipping(samples, *, subtype=None) -> dict:
    """Пик и признаки насыщения в шкале soundfile, без np.clip.

    Для PCM учитываются обе границы формата, включая положительную
    границу 1 - шаг квантования. Для float/массивов граница — +/-1.
    """
    samples = _as_audio(samples, "clipping samples")
    if subtype is not None and subtype not in BIT_DEPTHS:
        raise ValueError(f"Неподдерживаемый WAV subtype для проверки клиппинга: {subtype}")
    # Форматы и разрядность согласованы с data_loader.py.
    is_pcm = subtype is not None and subtype.startswith("PCM_")
    upper = 1.0 - 2.0 ** (1 - BIT_DEPTHS[subtype]) if is_pcm else 1.0
    count = int(np.count_nonzero((samples <= -1.0) | (samples >= upper)))
    return {
        "peak_amplitude": float(np.max(np.abs(samples))),
        "clipping_detected": count > 0,
        "clipping_samples": count,
    }


def evaluate_pair(clean, noisy, filtered, sample_rate, *, noisy_subtype=None,
                  filtered_subtype=None, max_lag_ms=50.0, tolerance_samples=1) -> dict:
    """Оценить три массива с общей частотой; ID и происхождение проверяет main.

    Возвращает snr_before_db, snr_after_db, delta_snr_db и словари before,
    after (пики/клиппинг), alignment_before, alignment_after. Для filtered
    проверяется отсутствие задержки относительно noisy: спектр может
    измениться, но sosfiltfilt не должен сдвигать временную сетку.
    """
    _validate_sample_rate(sample_rate)
    clean = _as_audio(clean, "clean")
    noisy = _as_audio(noisy, "noisy")
    filtered = _as_audio(filtered, "filtered")
    _same_length(clean, noisy)
    _same_length(clean, filtered)
    options = {"max_lag_ms": max_lag_ms, "tolerance_samples": tolerance_samples}
    alignment_before = check_alignment(clean, noisy, sample_rate, **options)
    alignment_after = check_alignment(noisy, filtered, sample_rate, **options)
    before = calculate_snr(clean, noisy)
    after = calculate_snr(clean, filtered)
    delta = float("nan") if np.isposinf(before) and np.isposinf(after) else after - before
    return {
        "snr_before_db": before, "snr_after_db": after, "delta_snr_db": delta,
        "before": check_clipping(noisy, subtype=noisy_subtype),
        "after": check_clipping(filtered, subtype=filtered_subtype),
        "alignment_before": alignment_before, "alignment_after": alignment_after,
    }


def _read_pair(pair):
    """Прочитать пару формата data_loader и проверить доступные метаданные."""
    required = {"phrase_id", "nominal_snr_db", "clean_path", "noisy_path"}
    if not isinstance(pair, Mapping) or not required.issubset(pair):
        raise ValueError(f"Пара должна содержать поля: {sorted(required)}")
    phrase = pair["phrase_id"]
    snr = pair["nominal_snr_db"]
    if (phrase not in PHRASE_IDS or isinstance(snr, bool)
            or not isinstance(snr, Integral) or snr not in SNR_LEVELS):
        raise ValueError("Недопустимый ID фразы или номинальный SNR в паре")
    paths = [Path(pair[key]).expanduser().resolve() for key in ("clean_path", "noisy_path")]
    if paths[0] == paths[1]:
        raise ValueError("Clean и noisy не должны ссылаться на один WAV")
    for path, kind in zip(paths, ("clean", "noisy")):
        match = FILENAME_PATTERN.fullmatch(path.stem)
        if match is None or match["phrase"].lower() != phrase:
            raise ValueError(f"ID фразы не соответствует имени WAV: {path}")
        if kind == "clean" and match["noise"] is not None:
            raise ValueError(f"В качестве эталона передан шумный WAV: {path}")
        if kind == "noisy" and match["snr"] is not None and int(match["snr"]) != snr:
            raise ValueError(f"Номинальный SNR не соответствует имени WAV: {path}")
    clean, clean_rate = read_audio(paths[0])
    noisy, noisy_rate = read_audio(paths[1])
    if clean_rate != noisy_rate:
        raise ValueError(f"Частоты дискретизации clean/noisy не совпадают: {paths[1]}")
    _same_length(clean, noisy)
    return clean, noisy, clean_rate, paths


def _filter_metadata(config):
    if not isinstance(config, Mapping):
        raise ValueError("filter_config должен быть словарём параметров")
    filter_type = config.get("filter_type")
    order = config.get("order", config.get("filter_order"))
    if not isinstance(filter_type, str) or not filter_type.strip():
        raise ValueError("В filter_config требуется непустой filter_type")
    if isinstance(order, bool) or not isinstance(order, Integral) or order <= 0:
        raise ValueError("В filter_config требуется положительный целый order/filter_order")
    if "order" in config and "filter_order" in config and config["order"] != config["filter_order"]:
        raise ValueError("order и filter_order противоречат друг другу")
    try:
        cutoff = np.asarray(config.get("cutoff_hz"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("cutoff_hz должен быть числом или последовательностью частот") from exc
    if cutoff.ndim > 1 or cutoff.size not in (1, 2) or not np.isfinite(cutoff).all():
        raise ValueError("cutoff_hz должен содержать одну или две конечные частоты")
    frequencies = cutoff.reshape(-1)
    if np.any(frequencies <= 0) or (frequencies.size == 2 and frequencies[0] >= frequencies[1]):
        raise ValueError("Частоты среза должны быть положительными и возрастающими")
    serialized = float(frequencies[0]) if frequencies.size == 1 else json.dumps(frequencies.tolist())
    return filter_type, int(order), serialized, frequencies


def build_experiment_table(pairs, filtered_paths, filter_config, *,
                           phrases=SELECTED_PHRASES, max_lag_ms=50.0,
                           tolerance_samples=1) -> pd.DataFrame:
    """Оценить сохранённые WAV: две строки на каждую выбранную пару.

    По умолчанию обязательны все 12 пар sp01/sp10/sp20 x 4 уровня.
    filtered_paths задаёт соответствие явно, поэтому имена выходных WAV
    свободные; main/audio_filter обязаны правильно заполнить этот словарь.
    Не допускаются повторные выходные пути и ссылки на исходные WAV.
    """
    pairs = list(pairs)
    phrases = tuple(phrases)
    if len(phrases) != 3 or len(set(phrases)) != 3 or not set(phrases).issubset(PHRASE_IDS):
        raise ValueError("Нужны три разных ID из sp01–sp30")
    if not isinstance(filtered_paths, Mapping):
        raise ValueError("filtered_paths должен быть словарём {(phrase_id, SNR): Path}")
    filter_type, order, cutoff, frequencies = _filter_metadata(filter_config)
    selected = {}
    source_paths = set()
    for pair in pairs:
        if not isinstance(pair, Mapping) or not {"phrase_id", "nominal_snr_db", "clean_path", "noisy_path"}.issubset(pair):
            raise ValueError("Некорректная пара: ожидается формат data_loader.build_pairs")
        source_paths.update(Path(pair[key]).expanduser().resolve() for key in ("clean_path", "noisy_path"))
        if pair["phrase_id"] in phrases:
            key = (pair["phrase_id"], pair["nominal_snr_db"])
            if key in selected:
                raise ValueError(f"Повторная пара: {key}")
            selected[key] = pair
    expected = {(phrase, snr) for phrase in phrases for snr in SNR_LEVELS}
    if set(selected) != expected:
        raise ValueError("Для выбранных фраз нужны ровно 12 пар на уровнях 0, 5, 10, 15 дБ")
    if not expected.issubset(filtered_paths):
        raise ValueError("В filtered_paths отсутствуют обработанные WAV выбранных пар")
    output_paths = {key: Path(filtered_paths[key]).expanduser().resolve() for key in expected}
    if len(set(output_paths.values())) != 12 or set(output_paths.values()) & source_paths:
        raise ValueError("Обработанные WAV должны быть отдельными файлами, не исходными")

    rows = []
    for key in sorted(expected):
        clean, noisy, rate, paths = _read_pair(selected[key])
        filtered_path = output_paths[key]
        filtered, filtered_rate = read_audio(filtered_path)
        if filtered_rate != rate:
            raise ValueError(f"Sample rate обработанного WAV не совпадает: {filtered_path}")
        if np.any(frequencies >= rate / 2):
            raise ValueError(f"Частоты среза должны быть ниже Найквиста ({rate / 2} Гц)")
        metrics = evaluate_pair(
            clean, noisy, filtered, rate,
            noisy_subtype=sf.info(paths[1]).subtype,
            filtered_subtype=sf.info(filtered_path).subtype,
            max_lag_ms=max_lag_ms, tolerance_samples=tolerance_samples,
        )
        for stage in ("before", "after"):
            after = stage == "after"
            clipping = metrics[stage]
            alignment = metrics["alignment_after" if after else "alignment_before"]
            comments = [
                f"Проверка задержки: {alignment['lag_samples']} отсч.; "
                f"корреляция {alignment['correlation']:.3f}",
            ]
            if clipping["clipping_detected"]:
                comments.append(f"Признаки клиппинга: {clipping['clipping_samples']} отсч.")
            if after:
                delta = metrics["delta_snr_db"]
                comments.append("Метрики по сохранённому WAV")
                if np.isnan(delta):
                    comments.append("ΔSNR не определена: оба SNR равны +inf")
                else:
                    comments.append("SNR вырос" if delta > 0 else "SNR снизился" if delta < 0 else "SNR не изменился")
            rows.append({
                "phrase_id": key[0], "nominal_snr_db": key[1], "stage": stage,
                "filter_type": filter_type if after else None,
                "filter_order": order if after else None,
                "cutoff_hz": cutoff if after else None,
                "snr_db": metrics["snr_after_db" if after else "snr_before_db"],
                "delta_snr_db": metrics["delta_snr_db"] if after else np.nan,
                "peak_amplitude": clipping["peak_amplitude"],
                "clipping_detected": clipping["clipping_detected"],
                "comment": "; ".join(comments),
            })
    table = pd.DataFrame(rows, columns=EXPERIMENT_COLUMNS)
    table["filter_order"] = table["filter_order"].astype("Int64")
    return table


def summarize_results(table) -> pd.DataFrame:
    """Сводка по уровням, без заранее заданного вывода об эффективности.

    Средние считаются только по конечным значениям. Числа исключённых
    inf/NaN показаны отдельно; это важно при точном совпадении с эталоном.
    """
    required = set(EXPERIMENT_COLUMNS)
    if not required.issubset(table.columns) or table.empty:
        raise ValueError("Ожидалась непустая таблица experiment_metrics")
    if not table["stage"].isin(["before", "after"]).all():
        raise ValueError("Неизвестная стадия эксперимента")
    if table.duplicated(["phrase_id", "nominal_snr_db", "stage"]).any():
        raise ValueError("Повторные строки эксперимента")
    before = table[table["stage"] == "before"].set_index(["phrase_id", "nominal_snr_db"])
    after = table[table["stage"] == "after"].set_index(["phrase_id", "nominal_snr_db"])
    if set(before.index) != set(after.index):
        raise ValueError("Для каждой записи нужны before и after")
    rows = []
    for snr, group in after.groupby(level="nominal_snr_db", sort=True):
        original = before.loc[group.index]
        row = {"nominal_snr_db": snr, "records": len(group)}
        for name, values in (
            ("snr_before", original["snr_db"]),
            ("snr_after", group["snr_db"]),
            ("delta_snr", group["delta_snr_db"]),
        ):
            array = values.to_numpy(dtype=np.float64)
            finite = array[np.isfinite(array)]
            row[f"mean_{name}_db"] = float(finite.mean()) if finite.size else np.nan
            row[f"nonfinite_{name}_count"] = int(array.size - finite.size)
        delta = group["delta_snr_db"].to_numpy(dtype=np.float64)
        row.update({
            "improved_count": int(np.count_nonzero(delta > 0)),
            "worsened_count": int(np.count_nonzero(delta < 0)),
            "unchanged_count": int(np.count_nonzero(delta == 0)),
            "undefined_delta_count": int(np.count_nonzero(np.isnan(delta))),
            "clipping_before_count": int(original["clipping_detected"].sum()),
            "clipping_after_count": int(group["clipping_detected"].sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def save_evaluation_results(table, output_dir) -> dict[str, Path]:
    """Сохранить таблицу экспериментов и сводку для будущего main.py.

    Принимает результат build_experiment_table. Проверка таблицы выполняется
    до записи файлов. Исходные WAV не затрагиваются. Повторный запуск
    обновляет только CSV с фиксированными именами в папке результатов.
    Возвращает словарь путей к сохранённым таблицам.
    """
    summary = summarize_results(table)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "experiment_metrics": output_dir / "experiment_metrics.csv",
        "evaluation_summary": output_dir / "evaluation_summary.csv",
    }
    table.to_csv(paths["experiment_metrics"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["evaluation_summary"], index=False, encoding="utf-8-sig")
    return paths


def evaluate_original_pairs(pairs, *, max_lag_ms=50.0,
                            tolerance_samples=1) -> pd.DataFrame:
    """Исходный SNR для всех переданных пар (обычно всех 120 из data_loader)."""
    rows = []
    seen = set()
    for pair in pairs:
        clean, noisy, rate, paths = _read_pair(pair)
        key = (pair["phrase_id"], pair["nominal_snr_db"])
        if key in seen:
            raise ValueError(f"Повторная пара: {key}")
        seen.add(key)
        alignment = check_alignment(clean, noisy, rate, max_lag_ms=max_lag_ms,
                                    tolerance_samples=tolerance_samples)
        clipping = check_clipping(noisy, subtype=sf.info(paths[1]).subtype)
        rows.append({
            "phrase_id": key[0], "nominal_snr_db": key[1],
            "snr_db": calculate_snr(clean, noisy),
            "peak_amplitude": clipping["peak_amplitude"],
            "clipping_detected": clipping["clipping_detected"],
            "lag_samples": alignment["lag_samples"],
            "correlation": alignment["correlation"],
        })
    if not rows:
        raise ValueError("Список пар пуст")
    return pd.DataFrame(rows).sort_values(["phrase_id", "nominal_snr_db"]).reset_index(drop=True)
