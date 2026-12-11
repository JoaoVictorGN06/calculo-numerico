"""Integração numérica: regras do trapézio e de Simpson (compostas)."""

from collections.abc import Callable

Funcao = Callable[[float], float]


def trapezio(f: Funcao, a: float, b: float, n: int = 100) -> float:
    """Regra do trapézio composta com n subintervalos. Erro de ordem h²."""
    if n < 1:
        raise ValueError("n precisa ser >= 1.")
    h = (b - a) / n
    soma = (f(a) + f(b)) / 2
    for i in range(1, n):
        soma += f(a + i * h)
    return h * soma


def simpson(f: Funcao, a: float, b: float, n: int = 100) -> float:
    """Regra 1/3 de Simpson composta (n par). Erro de ordem h⁴."""
    if n < 2 or n % 2:
        raise ValueError("n precisa ser par e >= 2.")
    h = (b - a) / n
    soma = f(a) + f(b)
    for i in range(1, n):
        soma += (4 if i % 2 else 2) * f(a + i * h)
    return h * soma / 3
