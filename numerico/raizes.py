"""Métodos para encontrar raízes de f(x) = 0."""

from collections.abc import Callable

Funcao = Callable[[float], float]


def bissecao(f: Funcao, a: float, b: float, tol: float = 1e-10, max_iter: int = 200) -> tuple[float, int]:
    """Método da bisseção. Precisa de f(a) e f(b) com sinais opostos.

    Retorna (raiz, número de iterações).
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) e f(b) precisam ter sinais opostos.")
    for i in range(1, max_iter + 1):
        m = (a + b) / 2
        fm = f(m)
        if fm == 0 or (b - a) / 2 < tol:
            return m, i
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    raise RuntimeError("A bisseção não convergiu.")


def newton(f: Funcao, df: Funcao, x0: float, tol: float = 1e-12, max_iter: int = 50) -> tuple[float, int]:
    """Método de Newton-Raphson: x_{k+1} = x_k - f(x_k) / f'(x_k)."""
    x = x0
    for i in range(1, max_iter + 1):
        d = df(x)
        if d == 0:
            raise ZeroDivisionError("Derivada nula: escolha outro chute inicial.")
        passo = f(x) / d
        x -= passo
        if abs(passo) < tol:
            return x, i
    raise RuntimeError("Newton não convergiu.")


def secante(f: Funcao, x0: float, x1: float, tol: float = 1e-12, max_iter: int = 100) -> tuple[float, int]:
    """Método da secante: Newton com a derivada aproximada pelos dois últimos pontos."""
    f0, f1 = f(x0), f(x1)
    for i in range(1, max_iter + 1):
        if f1 == f0:
            raise ZeroDivisionError("f(x0) = f(x1): a secante fica horizontal.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x2 - x1) < tol:
            return x2, i
        x0, f0, x1, f1 = x1, f1, x2, f(x2)
    raise RuntimeError("A secante não convergiu.")
