"""Erros em relação à solução analítica e diagnósticos de significado físico."""

import numpy as np

from .metodos import Resultado
from .modelo import ParametrosLogistico, solucao_analitica


def erros(res: Resultado, p: ParametrosLogistico) -> dict:
    """Erros exigidos pelo enunciado, medidos contra a solução analítica nos nós da malha."""
    erro_abs = np.abs(res.P - solucao_analitica(res.t, p))
    return {
        "erro_final": float(erro_abs[-1]),  # |P_N − P(tf)|
        "erro_max": float(erro_abs.max()),  # max_n |P_n − P(t_n)|
        "t_erro_max": float(res.t[erro_abs.argmax()]),
    }


def ordem_observada(erro_grosso: float, erro_fino: float, razao_passo: float = 2.0) -> float:
    """Ordem de convergência estimada: log(e_Δt / e_{Δt/2}) / log(2). Esperado ≈ 1 para Euler."""
    if erro_grosso <= 0 or erro_fino <= 0:
        return float("nan")
    return float(np.log(erro_grosso / erro_fino) / np.log(razao_passo))


def diagnostico_fisico(res: Resultado, p: ParametrosLogistico) -> dict:
    """Indica se a solução perdeu significado físico: P > K, P < 0 ou oscilação.

    A solução exata com 0 < P0 < K é estritamente crescente e fica em (0, K), então
    qualquer decréscimo entre passos já é uma oscilação espúria.
    """
    dP = np.diff(res.P)
    return {
        "P_min": float(res.P.min()),
        "P_max": float(res.P.max()),
        "P_final": float(res.P[-1]),
        "ultrapassa_K": bool((res.P > p.K).any()),
        "negativo": bool((res.P < 0).any()),
        "oscila": bool((dP < 0).any()),
        "finito": bool(np.isfinite(res.P).all()),
    }
