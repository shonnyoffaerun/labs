from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audio_filter import (
    CUTOFF_HZ,
    FILTER_ORDER,
    FILTER_TYPE,
    apply_filter,
    design_filter,
    get_frequency_response,
    save_filter_config,
    save_filtered,
)
from data_loader import NOISE_TYPES, SNR_LEVELS, build_pairs, read_audio, scan_dataset
from evaluator import (
    SELECTED_PHRASES,
    build_experiment_table,
    evaluate_original_pairs,
    save_evaluation_results,
    summarize_results,
)


def compute_magnitude_db(amplitude: np.ndarray) -> np.ndarray:
    """Переводит линейную АЧХ (уже двух проходов sosfiltfilt) в дБ без повторного возведения в квадрат."""
    eps = np.finfo(np.float64).tiny
    safe_amplitude = np.maximum(np.asarray(amplitude, dtype=np.float64), eps)
    return 20.0 * np.log10(safe_amplitude)


def plot_frequency_response_db(
    sos: np.ndarray,
    sample_rate: int,
    output_path: Path,
) -> bool:
    """Строит график АЧХ в дБ, если установлен matplotlib (его нет в requirements.txt)."""
    freqs_hz, amplitude = get_frequency_response(sos, sample_rate)
    magnitude_db = compute_magnitude_db(amplitude)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(freqs_hz, magnitude_db, linewidth=1.8, label="sosfiltfilt (2 прохода)")
    if isinstance(CUTOFF_HZ, (tuple, list)) and len(CUTOFF_HZ) == 2:
        ax.axvspan(
            CUTOFF_HZ[0],
            CUTOFF_HZ[1],
            color="tab:red",
            alpha=0.15,
            label=f"Полоса подавления {CUTOFF_HZ[0]}–{CUTOFF_HZ[1]} Гц",
        )
    ax.set_title(
        f"АЧХ фильтра: {FILTER_TYPE}, order={FILTER_ORDER}, "
        f"cutoff={CUTOFF_HZ} Гц (fs={sample_rate} Гц)"
    )
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплитуда, дБ")
    ax.set_xlim(0, sample_rate / 2)
    ax.set_ylim(max(float(np.min(magnitude_db)) - 3.0, -80.0), 3.0)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def resolve_noise_type(dataset_dir: Path, noise_type: str | None) -> str:
    """Определяет тип шума из аргумента или единственной папки в dataset_dir/noisy."""
    if noise_type is not None:
        return noise_type
    noisy_root = dataset_dir / "noisy"
    if not noisy_root.is_dir():
        raise FileNotFoundError(f"Папка с шумными записями не найдена: {noisy_root}")
    found = sorted(
        p.name for p in noisy_root.iterdir()
        if p.is_dir() and p.name in NOISE_TYPES
    )
    if len(found) == 1:
        return found[0]
    raise ValueError(
        "Укажите --noise-type явно. "
        f"Найдены папки шума: {found if found else 'нет'}; допустимые: {NOISE_TYPES}"
    )


def run_experiment(
    dataset_dir: Path,
    noise_type: str | None,
    output_dir: Path,
) -> None:
    dataset_dir = dataset_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    filtered_dir = output_dir / "filtered"
    output_dir.mkdir(parents=True, exist_ok=True)
    filtered_dir.mkdir(parents=True, exist_ok=True)

    resolved_noise = resolve_noise_type(dataset_dir, noise_type)

    # 1. Аудит датасета (30 clean + 120 noisy) и построение всех 120 пар
    dataset_summary = scan_dataset(dataset_dir, resolved_noise)
    dataset_summary.to_csv(
        output_dir / "dataset_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pairs = build_pairs(dataset_summary)

    # Базовый SNR по всем 120 исходным парам (опционально для отчёта)
    original_metrics = evaluate_original_pairs(pairs)
    original_metrics.to_csv(
        output_dir / "original_snr_120.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 2. Отбираем 12 записей: sp01, sp10, sp20 × 0/5/10/15 дБ
    selected_pairs = [
        pair
        for pair in pairs
        if pair["phrase_id"] in SELECTED_PHRASES
        and pair["nominal_snr_db"] in SNR_LEVELS
    ]

    # 3. Фильтруем только исходные шумные WAV в results/filtered/
    #    (чистые эталоны не фильтруются, громкость не нормализуется)
    filtered_paths: dict[tuple[str, int], Path] = {}
    config_sample_rate: int | None = None
    last_sos: np.ndarray | None = None

    for pair in selected_pairs:
        samples, sample_rate = read_audio(pair["noisy_path"])
        sos = design_filter(
            sample_rate, FILTER_TYPE, CUTOFF_HZ, FILTER_ORDER
        )
        filtered = apply_filter(samples, sos)

        output_path = (
            filtered_dir
            / f"{pair['phrase_id']}_{resolved_noise}_sn{pair['nominal_snr_db']}.wav"
        )
        if output_path.resolve() == Path(pair["noisy_path"]).resolve():
            raise RuntimeError(f"Выходной путь совпадает с исходным: {output_path}")

        save_filtered(output_path, filtered, sample_rate)
        filtered_paths[(pair["phrase_id"], pair["nominal_snr_db"])] = output_path

        if config_sample_rate is None:
            config_sample_rate = sample_rate
        elif config_sample_rate != sample_rate:
            raise ValueError(
                f"Неожиданно разные sample_rate: {config_sample_rate} и {sample_rate}"
            )
        last_sos = sos

    if config_sample_rate is None or last_sos is None:
        raise RuntimeError("Не выбрано ни одной записи для фильтрации")

    # 4. Один раз сохраняем конфигурацию фильтра и читаем JSON для evaluator
    config_path = output_dir / "filter_config.json"
    save_filter_config(
        config_path,
        config_sample_rate,
        FILTER_TYPE,
        CUTOFF_HZ,
        FILTER_ORDER,
    )
    with config_path.open("r", encoding="utf-8") as handle:
        filter_config = json.load(handle)

    # 5. Считаем АЧХ в дБ (20 * log10(amplitude) с защитой от log10(0)) и сохраняем график
    plot_saved = plot_frequency_response_db(
        last_sos,
        config_sample_rate,
        output_dir / "filter_frequency_response.png",
    )

    # 6. Оценка через evaluator и сохранение experiment_metrics.csv + evaluation_summary.csv
    experiment_table = build_experiment_table(
        pairs,
        filtered_paths,
        filter_config,
    )
    saved_csvs = save_evaluation_results(experiment_table, output_dir)
    summary_table = summarize_results(experiment_table)

    print(f"Тип шума: {resolved_noise}")
    print(f"Отфильтровано файлов: {len(filtered_paths)} -> {filtered_dir}")
    print(f"Конфигурация фильтра: {config_path}")
    if plot_saved:
        print(f"График АЧХ: {output_dir / 'filter_frequency_response.png'}")
    else:
        print("График АЧХ пропущен: matplotlib не установлен (его нет в requirements.txt)")
    print(f"Метрики эксперимента: {saved_csvs['experiment_metrics']}")
    print(f"Сводка по уровням SNR: {saved_csvs['evaluation_summary']}")
    print("\nСводная таблица:")
    print(summary_table.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Лабораторная №3: фильтрация NOIZEUS и оценка метрик SNR."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Путь к корню датасета NOIZEUS (где лежат clean/ и noisy/). По умолчанию: dataset",
    )
    parser.add_argument(
        "--noise-type",
        choices=NOISE_TYPES,
        default=None,
        help="Тип шума (если не указан, выбирается автоматически, если папка одна).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Папка для результатов. По умолчанию: results",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args.dataset_dir, args.noise_type, args.output_dir)
