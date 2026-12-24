"""Дополнительная проверка аналитической части по сериям валидации.

Выполняет:
1. Проверку отсутствия дубликатов (id, frame) и кластерный бутстрэп-ДИ (95%)
   по 18 независимым сериям (функция by_record).
2. Контроль нижнего хвоста распределения (min, P05, P10, std) по сериям и по
   всем 540 кадрам для выявления возможной потери тусклых объектов.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def by_record(path):
    a = pd.read_csv(path)
    if a.duplicated(["id", "frame"]).any():
        raise ValueError("Duplicate frame")
    x = a.groupby("id").dice.mean().to_numpy()
    b = np.random.default_rng(23).choice(x, (20000, len(x))).mean(axis=1)
    print(len(x), x.mean(), np.quantile(b, [0.025, 0.975]))


def tail_diagnostics(path):
    df = pd.read_csv(path)
    by_rec = df.groupby("id").agg(
        dice=("dice", "mean"),
        recall=("recall", "mean"),
        precision=("precision", "mean"),
    )
    print("\n--- Распределение по сериям (n=%d) ---" % len(by_rec))
    for col in ["dice", "recall", "precision"]:
        s = by_rec[col]
        print(
            f"{col:9s}: mean={s.mean():.4f}, std={s.std(ddof=1):.4f}, "
            f"min={s.min():.4f}, P05={s.quantile(0.05):.4f}, "
            f"P10={s.quantile(0.10):.4f}, max={s.max():.4f}"
        )

    print("\n--- Распределение по кадрам (n=%d) ---" % len(df))
    for col in ["dice", "recall", "precision"]:
        s = df[col]
        print(
            f"{col:9s}: mean={s.mean():.4f}, std={s.std(ddof=1):.4f}, "
            f"min={s.min():.4f}, P05={s.quantile(0.05):.4f}, "
            f"P10={s.quantile(0.10):.4f}, max={s.max():.4f}"
        )

    zero_tp = int((df["tp"] == 0).sum())
    zero_fg = int(((df["tp"] + df["fp"]) == 0).sum())
    worst_rec = by_rec["dice"].idxmin()
    print(
        f"\nКадров с tp==0: {zero_tp}; пустых масок (tp+fp==0): {zero_fg}; "
        f"худшая серия по Dice: {worst_rec} ({by_rec.loc[worst_rec, 'dice']:.4f})."
    )


if __name__ == "__main__":
    default_csv = Path(__file__).resolve().parent / "tbl_final_val.csv"
    by_record(default_csv)
    tail_diagnostics(default_csv)
