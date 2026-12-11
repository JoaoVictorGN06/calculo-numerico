import math

import pytest

from numerico import bissecao, euler, gauss, jacobi, newton, rk4, secante, simpson, trapezio


# ------------------------------------------------------------------ raízes
def f(x):
    return x**3 - 2 * x - 5  # raiz clássica: 2.0945514815...


RAIZ = 2.0945514815423265


def test_bissecao():
    x, _ = bissecao(f, 2, 3)
    assert x == pytest.approx(RAIZ, abs=1e-9)


def test_bissecao_exige_troca_de_sinal():
    with pytest.raises(ValueError):
        bissecao(f, 3, 4)


def test_newton_converge_mais_rapido_que_bissecao():
    x_n, it_n = newton(f, lambda x: 3 * x**2 - 2, 2.0)
    _, it_b = bissecao(f, 2, 3)
    assert x_n == pytest.approx(RAIZ, abs=1e-12)
    assert it_n < it_b


def test_secante():
    x, _ = secante(f, 2, 3)
    assert x == pytest.approx(RAIZ, abs=1e-12)


# -------------------------------------------------------------- integração
def test_integrais_de_seno():
    assert trapezio(math.sin, 0, math.pi, 200) == pytest.approx(2, abs=1e-4)
    assert simpson(math.sin, 0, math.pi, 200) == pytest.approx(2, abs=1e-8)


def test_simpson_e_exato_para_cubicas():
    assert simpson(lambda x: x**3 - x, 0, 2, 2) == pytest.approx(2.0, abs=1e-12)


def test_ordem_de_convergencia():
    """Dobrar n divide o erro por ~4 no trapézio (h²) e por ~16 no Simpson (h⁴)."""
    def erro(regra, n):
        return abs(regra(math.exp, 0, 1, n) - (math.e - 1))

    assert erro(trapezio, 20) / erro(trapezio, 40) == pytest.approx(4, rel=0.01)
    assert erro(simpson, 20) / erro(simpson, 40) == pytest.approx(16, rel=0.01)


def test_simpson_exige_n_par():
    with pytest.raises(ValueError):
        simpson(math.sin, 0, 1, 3)


# --------------------------------------------------------------------- EDOs
def test_decaimento_exponencial():
    """y' = -y, y(0) = 1  ->  y(1) = e^-1."""
    _, ys_e = euler(lambda t, y: -y, 0, 1.0, 1, 100)
    _, ys_r = rk4(lambda t, y: -y, 0, 1.0, 1, 100)
    assert ys_e[-1] == pytest.approx(math.exp(-1), abs=2e-3)
    assert ys_r[-1] == pytest.approx(math.exp(-1), abs=1e-10)


def test_oscilador_harmonico_sistema():
    """x'' = -x como sistema [x, v]; em t = 2π volta ao estado inicial."""
    _, ys = rk4(lambda t, y: [y[1], -y[0]], 0, [1.0, 0.0], 2 * math.pi, 400)
    assert ys[-1][0] == pytest.approx(1.0, abs=1e-8)
    assert ys[-1][1] == pytest.approx(0.0, abs=1e-8)


def test_ordens_euler_e_rk4():
    exato = math.exp(-1)

    def erro(metodo, n):
        return abs(metodo(lambda t, y: -y, 0, 1.0, 1, n)[1][-1] - exato)

    assert erro(euler, 100) / erro(euler, 200) == pytest.approx(2, rel=0.05)
    assert erro(rk4, 10) / erro(rk4, 20) == pytest.approx(16, rel=0.1)


# --------------------------------------------------------- sistemas lineares
A = [[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]]
B = [2.0, 4.0, 10.0]
SOLUCAO = [1.0, 2.0, 3.0]


def test_gauss():
    assert gauss(A, B) == pytest.approx(SOLUCAO)


def test_gauss_precisa_de_pivoteamento():
    # sem trocar linhas, o primeiro pivô seria zero
    assert gauss([[0.0, 1.0], [1.0, 1.0]], [1.0, 3.0]) == pytest.approx([2.0, 1.0])


def test_gauss_matriz_singular():
    with pytest.raises(ValueError):
        gauss([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_jacobi():
    x, iteracoes = jacobi(A, B)
    assert x == pytest.approx(SOLUCAO, abs=1e-8)
    assert iteracoes < 50
