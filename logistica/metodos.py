"""Métodos de Euler explícito e implícito para o modelo logístico.

Nenhuma rotina pronta de integração de EDOs é usada aqui. O enunciado só permite
rotinas prontas para a solução de referência, que neste trabalho é analítica.
"""

from dataclasses import dataclass, field

import numpy as np

from .modelo import ParametrosLogistico, df_dP, f

TOL_PADRAO = 1e-10  # tolerância do Newton [indivíduos]
MAX_ITER_PADRAO = 50  # limite de iterações do Newton por passo


@dataclass
class Resultado:
    """Solução numérica numa malha uniforme."""

    metodo: str
    dt: float
    t: np.ndarray
    P: np.ndarray
    # Número de iterações do solver não linear em cada passo (só no implícito).
    iteracoes: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def malha(p: ParametrosLogistico, dt: float) -> np.ndarray:
    """Malha uniforme t0, t0+dt, ..., tf. Exige que (tf − t0)/dt seja inteiro.

    Isso garante que todas as malhas (Δt, Δt/2, Δt/4) terminem exatamente em tf,
    então o erro no instante final é comparável entre elas.
    """
    if dt <= 0:
        raise ValueError(f"dt deve ser positivo, recebido {dt}")
    n_real = (p.tf - p.t0) / dt
    n = int(round(n_real))
    if n < 1 or abs(n - n_real) > 1e-9 * max(1.0, n_real):
        raise ValueError(f"(tf − t0)/dt = {n_real} não é inteiro; escolha dt que divida o intervalo")
    return np.linspace(p.t0, p.tf, n + 1)


def euler_explicito(p: ParametrosLogistico, dt: float) -> Resultado:
    """P_{n+1} = P_n + Δt·f(t_n, P_n)."""
    t = malha(p, dt)
    P = np.empty_like(t)
    P[0] = p.P0
    for n in range(len(t) - 1):
        P[n + 1] = P[n] + dt * f(t[n], P[n], p)
    return Resultado("Euler explícito", dt, t, P)


def passo_implicito_fechado(P_n: float, dt: float, p: ParametrosLogistico) -> float:
    """Raiz positiva da quadrática (Δt·r/K)·x² + (1 − Δt·r)·x − P_n = 0, em forma fechada.

    Usa x = 2·P_n / (b + √(b² + 4·a·P_n)), algebricamente igual a (−b + √Δ)/(2a),
    mas sem o cancelamento catastrófico que a forma de Bhaskara sofre quando b > 0
    e a é pequeno. Serve para validar o Newton e como referência de custo.
    """
    a = dt * p.r / p.K
    b = 1.0 - dt * p.r
    return 2.0 * P_n / (b + np.sqrt(b * b + 4.0 * a * P_n))


def passo_implicito_newton(
    P_n: float,
    dt: float,
    p: ParametrosLogistico,
    tol: float = TOL_PADRAO,
    max_iter: int = MAX_ITER_PADRAO,
) -> tuple[float, int]:
    """Um passo de Euler implícito resolvido pelo método de Newton.

    Encontra x = P_{n+1} tal que
        g(x)  = x − P_n − Δt·f(t_{n+1}, x) = (Δt·r/K)·x² + (1 − Δt·r)·x − P_n = 0
        g'(x) = 1 − Δt·∂f/∂P(x)
    pela iteração x_{k+1} = x_k − g(x_k)/g'(x_k). Retorna (P_{n+1}, iterações usadas).

    Estimativa inicial x_0 = K. Como g é uma parábola convexa (g'' = 2·Δt·r/K > 0) e
    g(K) = K − P_n > 0, vale a condição de Fourier g(x_0)·g''(x_0) > 0: a sequência
    desce monotonicamente de K até a raiz positiva, sem ultrapassá-la, para qualquer Δt.
    O chute x_0 = P_n falha quando r·Δt > 1 e P_n fica à esquerda do vértice
    (r·Δt − 1)·K/(2·r·Δt): aí g'(x_0) < 0 e o Newton converge para a raiz negativa.

    Parada: |Δx| ≤ tol·(1 + |x|), que é relativa para populações grandes e absoluta
    perto de zero. Se não convergir em max_iter iterações, levanta RuntimeError em
    vez de seguir com um valor não confiável.
    """
    x = p.K

    for k in range(1, max_iter + 1):
        g = x - P_n - dt * f(0.0, x, p)
        dg = 1.0 - dt * df_dP(x, p)
        dx = -g / dg
        x += dx

        if abs(dx) <= tol * (1.0 + abs(x)):
            return x, k

    raise RuntimeError(f"Newton não convergiu após {max_iter} iterações (P_n={P_n}, dt={dt}).")


def euler_implicito(
    p: ParametrosLogistico,
    dt: float,
    solver: str = "newton",
    tol: float = TOL_PADRAO,
    max_iter: int = MAX_ITER_PADRAO,
) -> Resultado:
    """P_{n+1} = P_n + Δt·f(t_{n+1}, P_{n+1}).

    solver="newton" usa passo_implicito_newton (método exigido no relatório);
    solver="fechado" usa a fórmula da quadrática (validação).
    """
    t = malha(p, dt)
    P = np.empty_like(t)
    iteracoes = np.zeros(len(t) - 1, dtype=int)
    P[0] = p.P0
    for n in range(len(t) - 1):
        if solver == "newton":
            P[n + 1], iteracoes[n] = passo_implicito_newton(P[n], dt, p, tol, max_iter)
        elif solver == "fechado":
            P[n + 1] = passo_implicito_fechado(P[n], dt, p)
        else:
            raise ValueError(f"solver desconhecido: {solver!r}")
    return Resultado("Euler implícito", dt, t, P, iteracoes)
