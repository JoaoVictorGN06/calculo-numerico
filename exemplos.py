"""Exemplos de uso e gráfico de convergência (salvo em docs/convergencia.png).

Rode com:  python exemplos.py
"""

import math

import matplotlib.pyplot as plt

from numerico import bissecao, euler, newton, rk4, secante, simpson, trapezio


def f(x):
    return x**3 - 2 * x - 5


def df(x):
    return 3 * x**2 - 2


print("Raiz de x³ - 2x - 5 = 0")
for nome, (raiz, it) in {
    "Bisseção [2, 3]": bissecao(f, 2, 3),
    "Newton (x0 = 2)": newton(f, df, 2.0),
    "Secante (2, 3)": secante(f, 2, 3),
}.items():
    print(f"  {nome:<16} x = {raiz:.12f}   ({it} iterações)")

# ---------------------------------------------------------------- gráficos
ns = [2**k for k in range(1, 11)]
erro_trap = [abs(trapezio(math.sin, 0, math.pi, n) - 2) for n in ns]
erro_simp = [abs(simpson(math.sin, 0, math.pi, n) - 2) for n in ns]

passos = [2**k for k in range(2, 12)]
exato = math.exp(-1)
erro_euler = [abs(euler(lambda t, y: -y, 0, 1.0, 1, n)[1][-1] - exato) for n in passos]
erro_rk4 = [abs(rk4(lambda t, y: -y, 0, 1.0, 1, n)[1][-1] - exato) for n in passos]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.loglog(ns, erro_trap, "o-", label="Trapézio (ordem 2)")
ax1.loglog(ns, erro_simp, "s-", label="Simpson (ordem 4)")
ax1.set_title(r"Erro em $\int_0^\pi \sin x \, dx = 2$")
ax1.set_xlabel("número de subintervalos n")
ax1.set_ylabel("erro absoluto")
ax1.grid(True, which="both", alpha=0.3)
ax1.legend()

ax2.loglog(passos, erro_euler, "o-", label="Euler (ordem 1)")
ax2.loglog(passos, erro_rk4, "s-", label="RK4 (ordem 4)")
ax2.set_title(r"Erro em $y(1)$ para $y' = -y$, $y(0) = 1$")
ax2.set_xlabel("número de passos")
ax2.grid(True, which="both", alpha=0.3)
ax2.legend()

fig.tight_layout()
fig.savefig("docs/convergencia.png", dpi=120)
print("\nGráfico salvo em docs/convergencia.png")
