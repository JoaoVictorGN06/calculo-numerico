# Cálculo Numérico em Python

Implementações dos métodos clássicos da disciplina de Cálculo Numérico, escritas do zero em Python puro (sem NumPy nos métodos), com testes que conferem os resultados e a ordem de convergência de cada um.

| Tema | Métodos | Arquivo |
|---|---|---|
| Raízes de equações | Bisseção, Newton-Raphson, Secante | `numerico/raizes.py` |
| Integração | Trapézio e Simpson 1/3 (compostas) | `numerico/integracao.py` |
| EDOs | Euler e Runge-Kutta de 4ª ordem (também para sistemas) | `numerico/edo.py` |
| Sistemas lineares | Eliminação de Gauss com pivoteamento parcial, Jacobi | `numerico/sistemas.py` |

## Convergência

O erro cai mais rápido nos métodos de ordem maior. Nos gráficos em escala log-log, a inclinação da reta é a ordem do método:

![Erro em função do número de subintervalos e de passos](docs/convergencia.png)

Para encontrar a raiz de x³ − 2x − 5 = 0 (x ≈ 2,0945514815), com tolerância de 10⁻¹⁰ na bisseção e de 10⁻¹² nos outros dois:

| Método | Iterações |
|---|---|
| Bisseção em [2, 3] | 34 |
| Secante (2, 3) | 7 |
| Newton (x₀ = 2) | 5 |

## Como usar

```bash
pip install -r requirements.txt
python exemplos.py      # imprime as raízes e gera o gráfico
pytest                  # roda os testes
```

```python
import math
from numerico import newton, simpson, rk4

raiz, iteracoes = newton(lambda x: x**2 - 2, lambda x: 2 * x, x0=1.0)  # √2
area = simpson(math.sin, 0, math.pi, n=100)                             # ≈ 2
ts, ys = rk4(lambda t, y: [y[1], -y[0]], 0, [1.0, 0.0], 2 * math.pi, 400)  # oscilador harmônico
```

## O que os testes verificam

- Cada método encontra o valor certo em problemas com solução conhecida.
- Dobrar o número de subintervalos divide o erro por 4 no trapézio e por 16 no Simpson.
- Dobrar o número de passos divide o erro por 2 no Euler e por 16 no RK4.
- A eliminação de Gauss troca linhas quando o pivô é zero e detecta matrizes singulares.

## Licença

MIT
