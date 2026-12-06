# logistic-growth-euler-solver

Resolução numérica do modelo logístico de crescimento populacional pelos métodos de **Euler explícito** e **Euler implícito**, com comparação contra a solução analítica.

Trabalho de Cálculo Numérico (Engenharia da Computação, CESUPA, turma EC6MA), Tema 2: crescimento de uma população. O enunciado está em [docs/Trabalho_Calculo_Numerico_EDOs.pdf](docs/Trabalho_Calculo_Numerico_EDOs.pdf).

## Modelo

Problema de valor inicial:

```
dP/dt = r·P·(1 − P/K),   P(0) = P0,   t ∈ [0, 30] meses
```

| Símbolo | Significado | Valor padrão | Unidade |
|---|---|---|---|
| `P0` | população inicial | 100 | indivíduos |
| `K` | capacidade de suporte | 1000 | indivíduos |
| `r` | taxa de crescimento intrínseca | 0,3 | mês⁻¹ |
| `tf` | instante final | 30 | meses |

Solução de referência (analítica): `P(t) = K / (1 + ((K − P0)/P0)·e^(−r·t))`.

## Linguagem e dependências

- Python 3.10 ou mais recente (testado com 3.13)
- numpy, matplotlib (gráficos) e pytest (testes), com versões em [requirements.txt](requirements.txt)

Nenhuma rotina pronta de integração de EDOs é usada. Os dois métodos de Euler e o método de Newton da etapa implícita foram implementados à mão.

## Instalação

No PowerShell (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

No Linux ou macOS, troque a ativação por `source .venv/bin/activate`.

## Como reproduzir os gráficos e as tabelas

Com o ambiente ativado, na raiz do repositório:

```powershell
python -m logistica
```

Esse único comando roda todos os experimentos e grava em `resultados/`:

| Arquivo | Conteúdo |
|---|---|
| `tabelas/convergencia.csv` / `.md` | erro absoluto em t = 30 e maior erro na malha, ordem observada, iterações de Newton e tempo, para Δt, Δt/2 e Δt/4 |
| `tabelas/solucoes.csv` / `.md` | valores de P nos nós da malha mais grossa: analítica e os dois métodos em todos os passos |
| `tabelas/passo_grande.csv` / `.md` | experimento com passos grandes: P mínimo e máximo, se ultrapassa K, se fica negativo, se oscila |
| `figuras/solucoes.png` | soluções numéricas e analítica |
| `figuras/erros.png` | erro absoluto ao longo do tempo |
| `figuras/convergencia.png` | erro × Δt em escala log-log, com reta de referência O(Δt) |
| `figuras/passo_grande.png` | comportamento dos métodos com passos grandes |

### Parâmetros

Todos os parâmetros podem ser alterados pela linha de comando. Por exemplo:

```powershell
python -m logistica --dt 0.5 --r 0.5 --passos-grandes 5 10 15 --saida resultados_r05
```

| Opção | Padrão | Descrição |
|---|---|---|
| `--P0`, `--K`, `--r`, `--tf` | 100, 1000, 0.3, 30 | parâmetros do modelo |
| `--dt` | 1 | passo base. Também roda Δt/2 e Δt/4, e `tf/dt` precisa ser inteiro |
| `--passos-grandes` | 3 5 7.5 10 15 | passos do experimento de estabilidade |
| `--tf-passo-grande` | 60 | instante final do experimento de passo grande |
| `--saida` | `resultados` | pasta de saída |

O experimento de passo grande usa 60 meses, e não 30, porque em [0, 30] o Euler explícito com Δt = 15 tem só dois passos (100 → 505 → 1630). O intervalo termina antes do passo em que P ficaria negativo. A comparação Δt, Δt/2 e Δt/4 continua no intervalo [0, 30], como pede o enunciado.

Use `python -m logistica --help` para ver todas as opções.

## Testes

```powershell
python -m pytest
```

Para rodar um único teste:

```powershell
python -m pytest tests/test_metodos.py::test_explicito_ordem_um
```

## Estrutura do código

| Arquivo | Responsabilidade |
|---|---|
| `logistica/modelo.py` | parâmetros, `f(t, P)`, `∂f/∂P` e solução analítica |
| `logistica/metodos.py` | malha, Euler explícito, Euler implícito (Newton e fórmula fechada para validação) |
| `logistica/analise.py` | erros contra a analítica, ordem observada e diagnóstico físico (P > K, P < 0, oscilação) |
| `logistica/experimentos.py` | experimentos, tabelas e figuras |
| `logistica/__main__.py` | linha de comando |
| `tests/` | testes automatizados |
