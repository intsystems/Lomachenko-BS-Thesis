"""Два протокола измерений. Файлы reference при решении не читаются."""

from random import Random
from time import perf_counter
import pandas as pd
from data import family
from models import solve_path


def curves(names):
    rows = []
    for name in names:
        for k, steps, base, g in solve_path(name):
            rows.append((name, k, 2.0 ** (-k), steps, base, g))
    return pd.DataFrame(rows, columns="name k mu steps dual adaptive".split())


def timing(names, repeats=3, seed=44):
    rng = Random(seed)
    list(solve_path(names[0], "adaptive"))
    rows = []
    for name in names:
        for rep in range(repeats):
            for mode in rng.sample(["baseline", "adaptive"], 2):
                start = perf_counter()
                k, steps, base, g = list(solve_path(name, mode))[-1]
                seconds = perf_counter() - start
                if not 0 <= g <= 1e-6:
                    raise ArithmeticError(name)
                rows.append((family(name), name, rep, mode, seconds, steps, k, g))
    return pd.DataFrame(
        rows, columns="family name repeat mode seconds steps k gap".split()
    )


def summary(raw):
    pairs = (
        raw.groupby(["family", "name", "mode"])[["seconds", "steps"]].median().unstack()
    )
    pairs.columns = [m + "_" + col for col, m in pairs.columns]
    pairs["faster"] = pairs.adaptive_seconds < pairs.baseline_seconds
    totals = pairs.groupby(level=0, sort=False).sum()
    totals.loc["Итого"] = totals.sum()
    totals["saved_pct"] = 100 * (1 - totals.adaptive_seconds / totals.baseline_seconds)
    return totals
