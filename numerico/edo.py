"""Equações diferenciais ordinárias: y' = f(t, y), com y(t0) = y0.

Funciona com y escalar ou com listas de números (sistemas de EDOs).
"""

from collections.abc import Callable

Estado = float | list[float]
FuncaoEdo = Callable[[float, Estado], Estado]


def _soma(y: Estado, k: Estado, c: float) -> Estado:
    """Calcula y + c * k para escalares ou listas."""
    if isinstance(y, (int, float)):
        return y + c * k  # type: ignore[operator]
    return [yi + c * ki for yi, ki in zip(y, k, strict=True)]  # type: ignore[arg-type]


def euler(f: FuncaoEdo, t0: float, y0: Estado, t_final: float, n: int) -> tuple[list[float], list[Estado]]:
    """Método de Euler explícito (ordem 1)."""
    h = (t_final - t0) / n
    ts, ys = [t0], [y0]
    t, y = t0, y0
    for _ in range(n):
        y = _soma(y, f(t, y), h)
        t += h
        ts.append(t)
        ys.append(y)
    return ts, ys


def rk4(f: FuncaoEdo, t0: float, y0: Estado, t_final: float, n: int) -> tuple[list[float], list[Estado]]:
    """Runge-Kutta clássico de 4ª ordem."""
    h = (t_final - t0) / n
    ts, ys = [t0], [y0]
    t, y = t0, y0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + h / 2, _soma(y, k1, h / 2))
        k3 = f(t + h / 2, _soma(y, k2, h / 2))
        k4 = f(t + h, _soma(y, k3, h))
        if isinstance(y, (int, float)):
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)  # type: ignore[operator]
        else:
            y = [
                yi + h / 6 * (a + 2 * b + 2 * c + d)
                for yi, a, b, c, d in zip(y, k1, k2, k3, k4, strict=True)  # type: ignore[arg-type]
            ]
        t += h
        ts.append(t)
        ys.append(y)
    return ts, ys
