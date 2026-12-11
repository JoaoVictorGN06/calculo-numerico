"""Sistemas lineares Ax = b: eliminação de Gauss e método de Jacobi."""


def gauss(a: list[list[float]], b: list[float]) -> list[float]:
    """Eliminação de Gauss com pivoteamento parcial, seguida de substituição regressiva."""
    n = len(a)
    # cópias para não alterar as listas recebidas
    m = [linha[:] + [bi] for linha, bi in zip(a, b, strict=True)]

    for k in range(n):
        # pivoteamento parcial: traz para cima a linha com o maior |pivô|
        p = max(range(k, n), key=lambda i: abs(m[i][k]))
        if abs(m[p][k]) < 1e-14:
            raise ValueError("Matriz singular (ou quase).")
        m[k], m[p] = m[p], m[k]
        for i in range(k + 1, n):
            fator = m[i][k] / m[k][k]
            for j in range(k, n + 1):
                m[i][j] -= fator * m[k][j]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        soma = sum(m[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (m[i][n] - soma) / m[i][i]
    return x


def jacobi(
    a: list[list[float]], b: list[float], tol: float = 1e-10, max_iter: int = 500
) -> tuple[list[float], int]:
    """Método iterativo de Jacobi. Converge se A for diagonal dominante."""
    n = len(a)
    x = [0.0] * n
    for it in range(1, max_iter + 1):
        novo = [(b[i] - sum(a[i][j] * x[j] for j in range(n) if j != i)) / a[i][i] for i in range(n)]
        if max(abs(novo[i] - x[i]) for i in range(n)) < tol:
            return novo, it
        x = novo
    raise RuntimeError("Jacobi não convergiu (a matriz é diagonal dominante?).")
