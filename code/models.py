"""Двойственный барьерный метод для трёх семейств SDPLIB."""

import numpy as np
import scipy.linalg as la
from data import read


def ch(A):
    return la.cho_factor(A, lower=True, check_finite=False)


def solve(L, b):
    return la.cho_solve(L, b, check_finite=False)


class Graph:
    """GPP решаем на грани X1=0, в BoxQP учитываем диагональный блок."""

    def __init__(self, name, b, B):
        n, a, i, j, v = B[0]
        self.group = name.startswith("gpp")
        self.qp = name.startswith("qpG")
        self.n = len(b) - int(self.group)
        N = self.n
        self.nu = n - int(self.group)
        self.b = np.ones(N)
        assert np.all(b[int(self.group) :] == 1)
        p = a == 0
        self.C = np.zeros((N, N))
        self.C[i[p], j[p]] = self.C[j[p], i[p]] = v[p]
        assert (
            np.all(i[a > 1] == j[a > 1])
            and np.all(v[a > 1] == 1)
            and np.all(i[a > 1] % N == a[a > 1] - 1 - int(self.group))
        )
        if self.group:
            assert (
                b[0] == 0 and sum(a == 1) == N * (N + 1) // 2 and np.all(v[a == 1] == 1)
            )
        self.y = abs(self.C).sum(1) + 1
        assert np.all(i[p] < N) and np.all(j[p] < N)
        if self.qp:
            assert n == 2 * N and len(np.unique(i[a > 0])) == 2 * N

    def calc(self, y, mu):
        """Вычисляет X, левые части ограничений и масштабированный гессиан."""
        # Отражение Хаусхолдера исключает фиксированное ядро матрицы GPP.
        S = -self.C.copy()
        S.flat[:: self.n + 1] += y
        if self.group:
            u = np.ones(self.n)
            u[-1] += np.sqrt(self.n)
            u /= np.linalg.norm(u)

            def reflect(T):
                z = T @ u
                z -= u * (z @ u)
                return T - 2 * (np.outer(z, u) + np.outer(u, z))

            S = reflect(S)[:-1, :-1]
        L = ch(S)
        X = solve(L, np.eye(len(S)))
        X *= mu
        if self.group:
            X = reflect(np.pad(X, ((0, 1), (0, 1))))
        if self.qp and y.min() <= 0:
            raise ValueError("qp")
        d = mu / y if self.qp else 0.0
        self.X = X
        self.d = d
        H = X * X
        if self.qp:
            H.flat[:: self.n + 1] += d * d
        return X.diagonal() + d, H


def solve_path(name, mode="curve"):
    """curve: обе оценки на k=0,...,18. baseline и adaptive: до первого достижения допуска."""
    if mode not in ("curve", "baseline", "adaptive"):
        raise ValueError(mode)
    P = Graph(name, *read(name))
    n = P.n
    nu = P.nu
    y = P.y
    steps = 0

    def verify(X, d, y):
        """Проверка допустимости на исходной задаче с учётом машинной точности."""
        if P.group:
            # Нормируем диагональ и возвращаемся на грань X1=0.
            X = X.copy()
            for _ in range(35):
                a = 1 / np.sqrt(X.diagonal())
                X *= a[:, None]
                X *= a[None, :]
                u = X.mean(0)
                X += u.mean() - u[:, None] - u[None, :]
                if abs(X.diagonal() - 1).max() < 1.0e-10:
                    break
            assert abs(X.sum(1)).max() < 1.0e-8 and abs(X.diagonal() - 1).max() < 1.0e-8
            ch(X[:-1, :-1])
            S = np.diag(y) - P.C
            ch(S[:-1, :-1] - S[:-1, -1, None] - S[-1, None, :-1] + S[-1, -1])
        elif not P.qp:
            a = 1 / np.sqrt(X.diagonal())
            X = X * a[:, None] * a[None, :]
            assert abs(X.diagonal() - 1).max() < 1.0e-8
            ch(X)
            ch(np.diag(y) - P.C)
        else:
            assert d.min() > 0 and y.min() > 0
            a = 1 / np.sqrt(X.diagonal() + d)
            X = X * a[:, None] * a[None, :]
            d = d * a * a
            assert abs(X.diagonal() + d - 1).max() < 1.0e-8
            ch(X)
            ch(np.diag(y) - P.C)
        val = (P.C * X).sum()
        gap = y.sum() - val
        assert gap >= 0 and np.isfinite(gap)
        return gap / abs(val), val, y.sum()

    for k in range(19 if mode == "curve" else 36):
        mu = 2.0 ** (-k)
        for it in range(120):
            r, H = P.calc(y, mu)
            L = ch(H)
            h = solve(L, r - 1)
            dec = np.sqrt(max(0, (r - 1) @ h))
            if dec < 2e-6 and abs(r - 1).max() < 2e-7:
                break
            y = y + mu * h / (1 + dec) if dec > 0.24 else y + mu * h
        else:
            raise ValueError(("Newton", k, dec, abs(r - 1).max()))
        steps += it
        X = (P.X + P.X.T) * 0.5
        g, v, u = verify(X, P.d, y)

        base = g
        if mode != "curve":
            if base <= 1e-6:
                yield k, steps, base, base
                return
            if mode == "baseline" or base > 1e-5:
                continue
        # Используем уже построенную факторизацию Ньютона.
        h = solve(L, r)
        M = nu - h @ r
        N = nu - M

        def step(a):
            return nu / (M + np.sqrt(a * M * N / (nu - a)))

        # Внешний конус при alpha=1 задаёт двойственную границу.
        t1 = step(1)
        Y = y + mu * ((M * t1 - M) / N - 1) * h
        G = X - (X * h) @ X
        G = (G + G.T) * 0.5
        j = n - int(P.group)
        beta = la.eigvalsh(
            G[:j, :j], X[:j, :j], subset_by_index=[j - 1] * 2, check_finite=False
        )[0]
        D = P.d - P.d**2 * h
        if P.qp:
            beta = max(beta, (D / P.d).max())
        # Расширяем внутренний конус до границы допустимости, с запасом.
        t = max(step(nu - 1), min(t1, (1 - 1.0e-7) / beta))
        g, v, u = verify(X - t * G, P.d - t * D, Y)

        yield k, steps, base, g
        if mode == "adaptive" and g <= 1e-6:
            return
    if mode != "curve":
        raise RuntimeError(f"{name}: точность не достигнута")
