"""Modelo logístico de crescimento populacional: PVI, derivadas e solução analítica.

    dP/dt = r·P·(1 − P/K),   P(t0) = P0

P em indivíduos, t em meses, r em mês⁻¹, K em indivíduos.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParametrosLogistico:
    """Parâmetros do PVI. Os valores padrão são os dados sugeridos no enunciado (Tema 2)."""

    P0: float = 100.0  # população inicial [indivíduos]
    K: float = 1000.0  # capacidade de suporte [indivíduos]
    r: float = 0.3  # taxa de crescimento intrínseca [mês⁻¹]
    t0: float = 0.0  # instante inicial [meses]
    tf: float = 30.0  # instante final [meses]


def f(t, P, p: ParametrosLogistico):
    """Lado direito da EDO, f(t, P) = r·P·(1 − P/K). Não depende de t (EDO autônoma)."""
    return p.r * P * (1.0 - P / p.K)


def df_dP(P, p: ParametrosLogistico):
    """Derivada parcial ∂f/∂P = r·(1 − 2P/K), usada pelo método de Newton."""
    return p.r * (1.0 - 2.0 * P / p.K)


def solucao_analitica(t, p: ParametrosLogistico):
    """Solução exata P(t) = K / (1 + ((K − P0)/P0)·e^(−r·(t − t0)))."""
    t = np.asarray(t, dtype=float)
    A = (p.K - p.P0) / p.P0
    return p.K / (1.0 + A * np.exp(-p.r * (t - p.t0)))
