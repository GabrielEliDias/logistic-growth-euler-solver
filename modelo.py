"""Parte 1 - Modelo logístico, parâmetros e solução analítica.

(Tema 2 - Crescimento de uma população):
    dP/dt = r * P * (1 - P/K),   P(0) = P0,   t em [0, T]
"""
import numpy as np

# ----------------------------------------------------------------------
# Parâmetros e condição inicial
# ----------------------------------------------------------------------
P0 = 100.0    # população inicial 
K = 1000.0    # capacidade de suporte 
R = 0.3       # taxa de crescimento intrínseca [1/mês]
T0 = 0.0      # instante inicial [meses]
TF = 30.0     # instante final [meses]


def f(t, P, r=R, K=K):
    """Lado direito da EDO: f(t, P) = r * P * (1 - P/K)."""
    return r * P * (1.0 - P / K)


def df_dP(t, P, r=R, K=K):
    """Derivada parcial de f em relação a P (usada no Newton do Euler implícito)."""
    return r * (1.0 - 2.0 * P / K)


def solucao_analitica(t, P0=P0, r=R, K=K):
    """Solução exata do PVI logístico (separação de variáveis):

        P(t) = K / (1 + ((K - P0)/P0) * exp(-r t))
    """
    t = np.asarray(t, dtype=float)
    return K / (1.0 + ((K - P0) / P0) * np.exp(-r * t))


def tempo_inflexao(P0=P0, r=R, K=K):
    """Instante em que P = K/2 (ponto de inflexão): t* = ln((K - P0)/P0) / r."""
    return np.log((K - P0) / P0) / r


if __name__ == "__main__":
    t_inf = tempo_inflexao()
    print(f"Ponto de inflexão: t* = {t_inf:.4f} meses (P = K/2 = {K/2:.0f})")
    for t in (0, 5, 10, 15, 20, 25, 30):
        print(f"P({t:>2}) = {solucao_analitica(t):9.4f}")
    # Verificação: a solução satisfaz a EDO (diferença central) e a condição inicial
    t = np.linspace(0.5, 29.5, 200)
    h = 1e-5
    num = (solucao_analitica(t + h) - solucao_analitica(t - h)) / (2 * h)
    print("max |P' - f(t,P)| =", np.max(np.abs(num - f(t, solucao_analitica(t)))))
    print("P(0) =", solucao_analitica(0.0))
