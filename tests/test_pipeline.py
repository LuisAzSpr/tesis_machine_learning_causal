"""Pruebas de no fuga y de reproducibilidad del estimador.

Correr desde la raíz:  .venv/Scripts/python.exe -m pytest tests -q
Las pruebas con datos reales se omiten si csv/ no está (los datos no se versionan).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "notebooks"))
import causal_utils as cu  # noqa: E402

BASE = RAIZ / "csv" / "data_causal_base.csv"
COCHERA = RAIZ / "csv" / "cochera_extraccion.csv"
datos = pytest.mark.skipif(not (BASE.exists() and COCHERA.exists()), reason="sin datos locales")


def test_controles_no_contienen_el_resultado():
    prohibidas = {"precio", "Y", "precioxm2", "T", "banos_dorm"}
    assert not prohibidas & set(cu.NUM + cu.CAT)
    assert not prohibidas & set(cu.NUM_C + cu.CAT)


def test_folds_no_reparten_un_edificio():
    grupos = np.repeat(np.arange(300), 3)
    folds = cu.folds_agrupados(grupos, k=5)
    vistos = np.zeros(len(grupos), int)
    for tr, te in folds:
        assert not set(grupos[tr]) & set(grupos[te])
        vistos[te] += 1
    assert np.all(vistos == 1)


def test_prediccion_fuera_de_fold():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    v = X[:, 0] + rng.normal(size=400)
    grupos = np.arange(400) // 2
    folds = cu.folds_agrupados(grupos, k=5)
    pred = cu.predecir_cf("HGB", X, v, folds, cu.SEED)
    for tr, te in folds:
        m = cu.LEARNERS["HGB"](cu.SEED).fit(X[tr], v[tr])
        assert np.allclose(pred[te], m.predict(X[te]))


def _simular(n=1500, efecto=0.10, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    m = 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.5 * X[:, 1])))
    D = rng.binomial(1, m)
    Y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.3 * X[:, 2] + efecto * D + rng.normal(scale=0.3, size=n)
    return Y, D, X, np.arange(n) // 2


def test_irm_recupera_un_efecto_conocido():
    Y, D, X, G = _simular()
    r = cu.dml_irm(Y, D, X, G, {"g": G}, n_rep=1)["recortada"]
    assert abs(r["theta"] - 0.10) < 3 * r["se"]["g"]


def test_irm_es_reproducible_con_la_semilla():
    Y, D, X, G = _simular(n=600)
    a = cu.dml_irm(Y, D, X, G, n_rep=1)["recortada"]["theta"]
    b = cu.dml_irm(Y, D, X, G, n_rep=1)["recortada"]["theta"]
    assert a == b


@datos
def test_muestra_sin_duplicados_y_solo_rooftop():
    base = pd.read_csv(BASE)
    d = cu.muestra(base)
    ids = base.set_index("id_aviso").loc[d["id_aviso"]]
    assert (ids["es_duplicado"] == 0).all()
    assert (ids["precision"] == "ROOFTOP").all()
    assert d["id_aviso"].is_unique


@datos
def test_tratamiento_excluye_costo_extra_y_ambiguas():
    d = cu.agregar_cochera(cu.muestra(pd.read_csv(BASE)), ruta=COCHERA)
    tratados = d.dropna(subset=["T_cochera"])
    assert not tratados["tipo_cochera"].isin(["costo_extra", "ambigua"]).any()
    assert set(tratados.loc[tratados["T_cochera"] == 1, "tipo_cochera"]) == {"incluida"}


@datos
def test_base_analitica_sin_datos_personales():
    columnas = set(pd.read_csv(BASE, nrows=5).columns)
    assert not {"descripcion", "direccion", "telefono", "email"} & columnas
