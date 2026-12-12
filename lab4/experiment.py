"""Лабораторная работа № 4. Автор: Шагиев Даниил, МТ-201.

Одна фиксированная модель; fit выполняется только на ручных train-текстах.
Текстовый классификатор не обучается на голосе, дикторах или аудиопризнаках.
"""
import difflib
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from dataset_audit import LABELS

CONFIG = {"normalization": "NFKC, lowercase, ё->е, punctuation->space, collapse spaces",
          "ngram_range": [1, 2], "min_df": 1, "sublinear_tf": True,
          "C": 1.0, "max_iter": 2000, "random_state": 42}


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return " ".join(re.sub(r"[^\w\s]|_", " ", text, flags=re.UNICODE).split())


def word_distance(reference, hypothesis):
    """Расстояние Левенштейна по словам (для WER, без внешних библиотек)."""
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


def run_experiment(table, asr_texts):
    train = table[table.split == "train"]
    test = table[table.split == "test"].copy().reset_index(drop=True)
    if len(asr_texts) != len(test):
        raise ValueError("Число ASR-текстов не совпадает с test")
    train_texts = train.transcript_manual.map(normalize_text)
    if not train_texts.str.len().all():
        raise ValueError("После нормализации получен пустой train-текст")
    classifier = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2),
                                  min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
    ])
    classifier.fit(train_texts, train.label)
    test["transcript_asr"] = list(asr_texts)
    test["normalized_manual"] = test.transcript_manual.map(normalize_text)
    test["normalized_asr"] = test.transcript_asr.map(normalize_text)
    if not test.normalized_manual.str.len().all():
        raise ValueError("После нормализации получен пустой ручной test-текст")
    # Пустой ASR остаётся в test: TF-IDF выдаёт нулевой вектор.
    for stage in ("manual", "asr"):
        test[f"prediction_{stage}"] = classifier.predict(test[f"normalized_{stage}"])
        test[f"correct_{stage}"] = test[f"prediction_{stage}"] == test.label
    test["category_changed"] = test.prediction_manual != test.prediction_asr
    edits, reference_lengths, differences = [], [], []
    for row in test.itertuples(index=False):
        reference, hypothesis = row.normalized_manual.split(), row.normalized_asr.split()
        edits.append(word_distance(reference, hypothesis))
        reference_lengths.append(len(reference))
        differences.append(" ".join(difflib.ndiff(reference, hypothesis)))
    test["word_errors"] = edits
    test["reference_words"] = reference_lengths
    test["wer"] = np.array(edits) / np.array(reference_lengths)
    test["word_diff"] = differences
    matrices, scores = {}, {}
    for stage in ("manual", "asr"):
        predictions = test[f"prediction_{stage}"]
        scores[stage] = float(f1_score(test.label, predictions, labels=LABELS,
                                      average="macro", zero_division=0))
        matrix = confusion_matrix(test.label, predictions, labels=LABELS)
        matrices[stage] = pd.DataFrame(matrix, columns=LABELS).rename_axis("true_label").reset_index()
    metrics = {
        "train_count": len(train), "test_count": len(test),
        "macro_f1_manual": scores["manual"], "macro_f1_asr": scores["asr"],
        "delta_macro_f1_asr_minus_manual": scores["asr"] - scores["manual"],
        "drop_macro_f1_manual_minus_asr": scores["manual"] - scores["asr"],
        "category_changes": int(test.category_changed.sum()),
        "correct_to_wrong": int((test.correct_manual & ~test.correct_asr).sum()),
        "wrong_to_correct": int((~test.correct_manual & test.correct_asr).sum()),
        "empty_asr_count": int((test.normalized_asr == "").sum()),
        "corpus_wer": float(sum(edits) / sum(reference_lengths)),
        "train_speakers": sorted(train.speaker_id.unique().tolist()),
        "test_speakers": sorted(test.speaker_id.unique().tolist()),
        "all_test_speakers_seen_in_train": bool(set(test.speaker_id) <= set(train.speaker_id)),
        "speaker_limitation": "Все голоса из test встречались в train, поэтому по данному эксперименту нельзя судить о качестве на новых голосах.",
        "classifier_limitation": "TF-IDF и логистическая регрессия обучаются только на тексте, не на голосе. Голос влияет на вход через Vosk; Vosk на наших WAV не дообучается.",
    }
    # Правило отбора заранее задано, не используется для настройки модели.
    cases = test.assign(_damaged=test.correct_manual & ~test.correct_asr).sort_values(
        ["_damaged", "category_changed", "wer", "card_id"], ascending=[False, False, False, True]
    ).head(3).drop(columns="_damaged")
    return test, matrices, metrics, cases, classifier
