"""Ponto de entrada: python -m logistica [opções]. Gera todas as tabelas e figuras."""

import argparse
import sys
from pathlib import Path

from .experimentos import executar
from .modelo import ParametrosLogistico


def main() -> None:
    # Consoles do Windows (cp1252) não têm todos os símbolos; evita UnicodeEncodeError.
    sys.stdout.reconfigure(errors="replace")
    padrao = ParametrosLogistico()
    ap = argparse.ArgumentParser(
        prog="python -m logistica",
        description="Modelo logístico resolvido por Euler explícito e implícito.",
    )
    ap.add_argument("--P0", type=float, default=padrao.P0, help="população inicial [indivíduos]")
    ap.add_argument("--K", type=float, default=padrao.K, help="capacidade de suporte [indivíduos]")
    ap.add_argument("--r", type=float, default=padrao.r, help="taxa de crescimento [mês⁻¹]")
    ap.add_argument("--tf", type=float, default=padrao.tf, help="instante final [meses]")
    ap.add_argument("--dt", type=float, default=1.0,
                    help="passo base Δt; também roda Δt/2 e Δt/4 (padrão: 1)")
    ap.add_argument("--passos-grandes", type=float, nargs="+", default=[3.0, 5.0, 7.5, 10.0, 15.0],
                    help="passos do experimento de estabilidade (padrão: 3 5 7.5 10 15)")
    ap.add_argument("--tf-passo-grande", type=float, default=60.0,
                    help="instante final do experimento de passo grande [meses] (padrão: 60)")
    ap.add_argument("--saida", type=Path, default=Path("resultados"),
                    help="pasta de saída (padrão: resultados)")
    args = ap.parse_args()

    p = ParametrosLogistico(P0=args.P0, K=args.K, r=args.r, t0=0.0, tf=args.tf)
    executar(p, args.dt, args.passos_grandes, args.tf_passo_grande, args.saida)


if __name__ == "__main__":
    main()
