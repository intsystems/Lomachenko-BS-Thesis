"""Чтение выбранных 28 задач SDPLIB в разреженном формате SDPA."""

from pathlib import Path
import hashlib
import re
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FAMILIES = {"mcp": "Max-Cut", "gpp": "GPP", "qpG": "BoxQP"}


def family(name):
    return next(label for prefix, label in FAMILIES.items() if name.startswith(prefix))


def instances():
    """Проверка состава и контрольных сумм до измерения времени."""
    names = []
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        path = DATA / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Изменён файл {filename}")
        names.append(path.stem)
    if len(set(names)) != 28 or len(names) != 28:
        raise ValueError("Ожидалось 28 разных задач")
    return sorted(names, key=lambda s: (list(FAMILIES.values()).index(family(s)), s))


def read(name):
    """Только одноблочные задачи mcp, gpp и qpG с известной структурой."""
    with (DATA / (name + ".dat-s")).open() as f:
        lines = (x for x in f if x.strip() and x.strip()[0] not in '"*')
        m = int(next(lines))
        if int(next(lines)) != 1:
            raise ValueError(name)
        number = lambda s: np.fromstring(re.sub("[{},()]", " ", s), sep=" ")
        size = int(number(next(lines))[0])
        b = number(next(lines))
        if len(b) != m:
            raise ValueError(name)
        entries = np.loadtxt(lines)
    a, block, i, j = entries[:, :4].astype(int).T
    i, j = i - 1, j - 1
    assert (block == 1).all() and (a >= 0).all() and (a <= m).all()
    return b, [(size, a, np.maximum(i, j), np.minimum(i, j), entries[:, 4])]
