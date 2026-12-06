"""Gera o gráfico da solução analítica (Figura 1)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from modelo import solucao_analitica, tempo_inflexao, K, TF, T0

os.makedirs("figuras", exist_ok=True)
t = np.linspace(T0, TF, 500)
P = solucao_analitica(t)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t, P, color="tab:blue", lw=2, label="Solução analítica P(t)")
ax.axhline(K, color="gray", ls="--", label=f"Capacidade de suporte K = {K:.0f}")
ti = tempo_inflexao()
ax.axvline(ti, color="tab:red", ls=":", label=f"Inflexão t = {ti:.2f} meses")
ax.set_xlabel("Tempo t (meses)")
ax.set_ylabel("População P (indivíduos)")
ax.set_title("Modelo logístico - solução analítica (dados simulados)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("figuras/fig01_solucao_analitica.png", dpi=200)
print("Figura salva em figuras/fig01_solucao_analitica.png")
