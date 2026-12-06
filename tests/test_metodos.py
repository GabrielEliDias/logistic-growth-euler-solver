import numpy as np
import pytest

from logistica.analise import erros, ordem_observada
from logistica.metodos import (
    euler_explicito,
    euler_implicito,
    malha,
    passo_implicito_fechado,
    passo_implicito_newton,
)
from logistica.modelo import ParametrosLogistico, f, solucao_analitica

P = ParametrosLogistico()


def _newton_implementado() -> bool:
    try:
        passo_implicito_newton(100.0, 1.0, P)
        return True
    except NotImplementedError:
        return False


requer_newton = pytest.mark.skipif(
    not _newton_implementado(), reason="passo_implicito_newton ainda não implementado"
)


# --- Modelo e solução analítica --------------------------------------------

def test_analitica_condicao_inicial():
    assert solucao_analitica(0.0, P) == pytest.approx(P.P0)


def test_analitica_satisfaz_edo():
    t = np.linspace(0, 30, 301)
    h = 1e-6
    derivada = (solucao_analitica(t + h, P) - solucao_analitica(t - h, P)) / (2 * h)
    np.testing.assert_allclose(derivada, f(t, solucao_analitica(t, P), P), rtol=1e-6)


def test_analitica_tende_a_K_e_fica_abaixo():
    # Até t = 100: depois disso e^(−r·t) some no arredondamento e P vira exatamente K.
    Pt = solucao_analitica(np.linspace(0, 100, 50), P)
    assert (Pt < P.K).all() and Pt[-1] == pytest.approx(P.K, rel=1e-9)


# --- Malha ------------------------------------------------------------------

def test_malha_termina_em_tf():
    t = malha(P, 0.25)
    assert len(t) == 121 and t[-1] == pytest.approx(30.0)


def test_malha_rejeita_passo_que_nao_divide():
    with pytest.raises(ValueError):
        malha(P, 0.7)


# --- Euler explícito ----------------------------------------------------------

def test_explicito_primeiro_passo():
    res = euler_explicito(P, 1.0)
    assert res.P[1] == pytest.approx(100 + 1.0 * 0.3 * 100 * 0.9)


def test_explicito_ordem_um():
    e = [erros(euler_explicito(P, dt), P)["erro_max"] for dt in (0.1, 0.05, 0.025)]
    assert ordem_observada(e[0], e[1]) == pytest.approx(1.0, abs=0.1)
    assert ordem_observada(e[1], e[2]) == pytest.approx(1.0, abs=0.1)


def test_explicito_oscila_entre_1_sobre_r_e_2_sobre_r():
    res = euler_explicito(P, 5.0)  # r·Δt = 1,5
    assert (res.P > P.K).any()


def test_explicito_ciclo_periodo_dois_acima_de_2_sobre_r():
    res = euler_explicito(ParametrosLogistico(tf=60.0), 7.5)  # r·Δt = 2,25
    assert res.P[-1] == pytest.approx(res.P[-3], rel=1e-3)
    assert abs(res.P[-1] - res.P[-2]) > 100


def test_explicito_nao_fica_negativo_em_0_30_mesmo_com_passo_grande():
    for dt in (3.0, 5.0, 7.5, 10.0, 15.0):
        assert (euler_explicito(P, dt).P >= 0).all()


def test_explicito_fica_negativo_e_diverge_em_horizonte_maior():
    res = euler_explicito(ParametrosLogistico(tf=60.0), 15.0)  # r·Δt = 4,5
    assert (res.P < 0).any() and res.P[-1] < -10 * P.K


# --- Euler implícito ----------------------------------------------------------

def test_fechado_satisfaz_equacao_implicita():
    for dt in (0.25, 1.0, 5.0, 15.0):
        for Pn in (1.0, 100.0, 500.0, 999.0):
            x = passo_implicito_fechado(Pn, dt, P)
            assert x == pytest.approx(Pn + dt * f(0, x, P), rel=1e-12)
            assert 0 < x < P.K


def test_implicito_fechado_ordem_um():
    e = [erros(euler_implicito(P, dt, solver="fechado"), P)["erro_max"] for dt in (0.1, 0.05)]
    assert ordem_observada(e[0], e[1]) == pytest.approx(1.0, abs=0.1)


@requer_newton
@pytest.mark.parametrize("dt", [0.25, 1.0, 5.0, 15.0, 100.0])
@pytest.mark.parametrize("Pn", [1.0, 100.0, 500.0, 999.0])
def test_newton_concorda_com_formula_fechada(Pn, dt):
    x, it = passo_implicito_newton(Pn, dt, P)
    assert x == pytest.approx(passo_implicito_fechado(Pn, dt, P), abs=1e-8)
    assert 1 <= it <= 50


@requer_newton
def test_implicito_newton_igual_ao_fechado():
    a = euler_implicito(P, 1.0, solver="newton")
    b = euler_implicito(P, 1.0, solver="fechado")
    np.testing.assert_allclose(a.P, b.P, atol=1e-8)


@requer_newton
@pytest.mark.parametrize("dt", [3.0, 5.0, 7.5, 10.0, 15.0, 30.0])
def test_implicito_respeita_K_e_positividade_com_passo_grande(dt):
    res = euler_implicito(P, dt)
    assert (res.P > 0).all() and (res.P < P.K).all()
    assert (np.diff(res.P) > 0).all()  # monotônico, sem oscilação
