"""Experimentos do trabalho: gera todas as tabelas e figuras usadas no relatório.

1. Convergência: Δt, Δt/2, Δt/4 no mesmo intervalo, para os dois métodos.
2. Passo grande: estabilidade, oscilações, valores negativos e P > K.
"""

import csv
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera arquivos sem abrir janela
import matplotlib.pyplot as plt
import numpy as np

from .analise import diagnostico_fisico, erros, ordem_observada
from .metodos import Resultado, euler_explicito, euler_implicito
from .modelo import ParametrosLogistico, solucao_analitica

CORES = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def _cronometrar(func, *args, repeticoes: int = 20) -> tuple[Resultado, float]:
    """Executa func várias vezes e devolve o resultado e o menor tempo em milissegundos."""
    melhor = float("inf")
    res = None
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        res = func(*args)
        melhor = min(melhor, time.perf_counter() - inicio)
    return res, melhor * 1e3


def _salvar_tabela(linhas: list[dict], destino: Path) -> None:
    """Salva a mesma tabela em CSV (dados) e Markdown (leitura rápida / relatório)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    colunas = list(linhas[0].keys())
    with open(destino.with_suffix(".csv"), "w", newline="", encoding="utf-8") as arq:
        escritor = csv.DictWriter(arq, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.6g}"
        if isinstance(v, bool):
            return "sim" if v else "não"
        return str(v)

    with open(destino.with_suffix(".md"), "w", encoding="utf-8") as arq:
        arq.write("| " + " | ".join(colunas) + " |\n")
        arq.write("|" + "---|" * len(colunas) + "\n")
        for linha in linhas:
            arq.write("| " + " | ".join(fmt(linha[c]) for c in colunas) + " |\n")


def experimento_convergencia(p: ParametrosLogistico, dt_base: float, pasta: Path) -> list[dict]:
    passos = [dt_base, dt_base / 2, dt_base / 4]
    resultados = {"explicito": [], "implicito": []}
    linhas = []

    for chave, func in [("explicito", euler_explicito), ("implicito", euler_implicito)]:
        erro_final_anterior = None
        for dt in passos:
            res, ms = _cronometrar(func, p, dt)
            resultados[chave].append(res)
            e = erros(res, p)
            linhas.append(
                {
                    "metodo": res.metodo,
                    "dt": dt,
                    "n_passos": len(res.t) - 1,
                    "erro_final": e["erro_final"],
                    "erro_max": e["erro_max"],
                    "t_erro_max": e["t_erro_max"],
                    "ordem_erro_final": (
                        ordem_observada(erro_final_anterior, e["erro_final"])
                        if erro_final_anterior is not None
                        else float("nan")
                    ),
                    "iter_newton_total": int(res.iteracoes.sum()),
                    "iter_newton_media": float(res.iteracoes.mean()) if res.iteracoes.size else 0.0,
                    "tempo_ms": ms,
                }
            )
            erro_final_anterior = e["erro_final"]

    _salvar_tabela(linhas, pasta / "tabelas" / "convergencia")
    _tabela_solucoes(p, resultados, pasta)
    _figuras_convergencia(p, resultados, pasta / "figuras")
    return linhas


def _tabela_solucoes(p: ParametrosLogistico, resultados: dict, pasta: Path) -> None:
    """Valores de P nos nós da malha mais grossa, para todos os passos e métodos."""
    t_grosso = resultados["explicito"][0].t
    linhas = []
    for i, t in enumerate(t_grosso):
        linha = {"t": float(t), "analitica": float(solucao_analitica(t, p))}
        for chave, rotulo in [("explicito", "exp"), ("implicito", "imp")]:
            for res in resultados[chave]:
                fator = int(round(resultados[chave][0].dt / res.dt))  # 1, 2 ou 4
                linha[f"{rotulo}_dt={res.dt:g}"] = float(res.P[i * fator])
        linhas.append(linha)
    _salvar_tabela(linhas, pasta / "tabelas" / "solucoes")


def _figuras_convergencia(p: ParametrosLogistico, resultados: dict, pasta: Path) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    t_fino = np.linspace(p.t0, p.tf, 600)
    P_exato = solucao_analitica(t_fino, p)

    # Soluções: um painel por método.
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, chave in zip(eixos, ["explicito", "implicito"]):
        ax.plot(t_fino, P_exato, "k-", lw=1.5, label="Analítica")
        for cor, res in zip(CORES, resultados[chave]):
            ax.plot(res.t, res.P, "o--", color=cor, ms=3, lw=1, label=f"Δt = {res.dt:g}")
        ax.axhline(p.K, color="gray", ls=":", lw=1)
        ax.set_title(resultados[chave][0].metodo)
        ax.set_xlabel("t [meses]")
        ax.grid(alpha=0.3)
        ax.legend()
    eixos[0].set_ylabel("P [indivíduos]")
    fig.tight_layout()
    fig.savefig(pasta / "solucoes.png", dpi=200)
    plt.close(fig)

    # Erro absoluto ao longo da malha.
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, chave in zip(eixos, ["explicito", "implicito"]):
        for cor, res in zip(CORES, resultados[chave]):
            erro = np.abs(res.P - solucao_analitica(res.t, p))
            ax.plot(res.t, erro, "o-", color=cor, ms=3, lw=1, label=f"Δt = {res.dt:g}")
        ax.set_title(resultados[chave][0].metodo)
        ax.set_xlabel("t [meses]")
        ax.grid(alpha=0.3)
        ax.legend()
    eixos[0].set_ylabel("|P_n − P(t_n)| [indivíduos]")
    fig.tight_layout()
    fig.savefig(pasta / "erros.png", dpi=200)
    plt.close(fig)

    # Influência do passo: erro em escala log-log, com reta de referência de ordem 1.
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for cor, chave in zip(CORES, ["explicito", "implicito"]):
        dts = np.array([r.dt for r in resultados[chave]])
        e_final = [erros(r, p)["erro_final"] for r in resultados[chave]]
        e_max = [erros(r, p)["erro_max"] for r in resultados[chave]]
        nome = resultados[chave][0].metodo
        ax.loglog(dts, e_max, "o-", color=cor, label=f"{nome}: erro máximo")
        ax.loglog(dts, e_final, "s--", color=cor, label=f"{nome}: erro em t = {p.tf:g}")
    e_ref = erros(resultados["explicito"][0], p)["erro_max"]
    ax.loglog(dts, e_ref * dts / dts[0], "k:", label="Referência O(Δt)")
    ax.set_xlabel("Δt [meses]")
    ax.set_ylabel("Erro absoluto [indivíduos]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pasta / "convergencia.png", dpi=200)
    plt.close(fig)


def experimento_passo_grande(
    p: ParametrosLogistico, passos: list[float], pasta: Path
) -> list[dict]:
    """Roda os dois métodos com passos grandes.

    O horizonte p.tf pode ser maior que o da convergência: em [0, 30] o Euler explícito
    ultrapassa K e oscila, mas o intervalo termina antes de P ficar negativo com Δt = 15.
    """
    linhas = []
    resultados = {"explicito": [], "implicito": []}
    for chave, func in [("explicito", euler_explicito), ("implicito", euler_implicito)]:
        for dt in passos:
            res = func(p, dt)
            resultados[chave].append(res)
            linhas.append(
                {
                    "metodo": res.metodo,
                    "dt": dt,
                    "r_dt": p.r * dt,
                    **diagnostico_fisico(res, p),
                    "erro_final": erros(res, p)["erro_final"],
                }
            )
    _salvar_tabela(linhas, pasta / "tabelas" / "passo_grande")

    figuras = pasta / "figuras"
    figuras.mkdir(parents=True, exist_ok=True)
    t_fino = np.linspace(p.t0, p.tf, 600)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, chave in zip(eixos, ["explicito", "implicito"]):
        ax.plot(t_fino, solucao_analitica(t_fino, p), "k-", lw=1.5, label="Analítica")
        for cor, res in zip(CORES, resultados[chave]):
            ax.plot(res.t, res.P, "o-", color=cor, ms=3, lw=1,
                    label=f"Δt = {res.dt:g} (r·Δt = {p.r * res.dt:g})")
        ax.axhline(p.K, color="gray", ls=":", lw=1)
        ax.axhline(0, color="gray", ls="-", lw=0.8)
        # Trajetórias divergentes saem do gráfico; os valores completos estão na tabela.
        ax.set_ylim(-0.5 * p.K, 2.0 * p.K)
        ax.set_title(f"{resultados[chave][0].metodo}: passos grandes")
        ax.set_xlabel("t [meses]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    eixos[0].set_ylabel("P [indivíduos]")
    fig.tight_layout()
    fig.savefig(figuras / "passo_grande.png", dpi=200)
    plt.close(fig)
    return linhas


def executar(
    p: ParametrosLogistico,
    dt_base: float,
    passos_grandes: list[float],
    tf_passo_grande: float,
    pasta: Path,
) -> None:
    pasta = Path(pasta)
    print(f"Parâmetros: {p}")
    conv = experimento_convergencia(p, dt_base, pasta)
    p_grande = replace(p, tf=tf_passo_grande)
    grande = experimento_passo_grande(p_grande, passos_grandes, pasta)

    print("\nConvergência (erros contra a solução analítica):")
    for l in conv:
        print(f"  {l['metodo']:16s} dt={l['dt']:<6g} erro_final={l['erro_final']:.4e} "
              f"erro_max={l['erro_max']:.4e} ordem={l['ordem_erro_final']:.3f}")
    print(f"\nPasso grande (intervalo [0, {tf_passo_grande:g}] meses):")
    for l in grande:
        print(f"  {l['metodo']:16s} dt={l['dt']:<5g} P_min={l['P_min']:10.2f} "
              f"P_max={l['P_max']:10.2f} >K={l['ultrapassa_K']!s:5} <0={l['negativo']!s:5} "
              f"oscila={l['oscila']}")
    print(f"\nTabelas e figuras salvas em: {pasta.resolve()}")
