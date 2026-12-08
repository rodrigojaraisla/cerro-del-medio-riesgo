"""Pruebas de clima.py que NO necesitan internet (los datos de Open-Meteo se simulan).
Ejecutar:  python test_clima.py
"""
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import clima


def horario_falso(inicio, fin, seco=True, semilla=0):
    """Serie horaria sintetica: dias calidos y secos, con una lluvia de 20 mm si seco=False en dic."""
    rng = np.random.default_rng(semilla)
    idx = pd.date_range(pd.Timestamp(inicio), pd.Timestamp(fin) + pd.Timedelta(hours=23), freq="h")
    hora = idx.hour.values
    t = 18 + 10 * np.sin((hora - 8) / 24 * 2 * np.pi) + rng.normal(0, 1, len(idx))
    rh = np.clip(55 - 25 * np.sin((hora - 8) / 24 * 2 * np.pi) + rng.normal(0, 3, len(idx)), 10, 100)
    w = np.clip(12 + 8 * np.sin((hora - 11) / 24 * 2 * np.pi) + rng.normal(0, 2, len(idx)), 0, None)
    p = np.zeros(len(idx))
    if not seco:
        p[(idx.month == 12) & (idx.day == 10) & (hora >= 3) & (hora < 7)] = 5.0   # 20 mm en 4 h
    return pd.DataFrame({"t": t, "rh": rh, "w": w, "p": p}, index=idx)


def test_coordenadas():
    assert -33.4 < clima.LAT < -33.3 and -70.6 < clima.LON < -70.5


def test_lluvia_reduce_el_riesgo():
    h = horario_falso("2024-11-30", "2025-01-20", seco=False)
    r = clima.correr_fwi(clima.valores_de_mediodia(h))
    antes, despues = r.loc["2024-12-09", "fwi"], r.loc["2024-12-10", "fwi"]
    assert despues < antes, (antes, despues)
    assert r.loc["2025-01-19", "dc"] > r.loc["2024-12-10", "dc"]     # la sequia profunda vuelve a crecer
    assert r.loc["2024-12-10", "lluvia"] == 20.0


def test_indice_y_categorias():
    cuant = list(np.linspace(0, 40, 101))
    assert clima.indice_desde_fwi(0, cuant) < 0.05
    assert clima.indice_desde_fwi(39.9, cuant) > 0.95
    assert clima.categoria(0.2) == "Bajo" and clima.categoria(0.99) == "Extremo"


def test_pipeline_completo_con_datos_simulados():
    with tempfile.TemporaryDirectory() as d:
        clima.DATOS = Path(d)
        clima.descargar_archivo = lambda ini, fin: horario_falso(ini, fin, seco=False)
        hoy = pd.Timestamp.now(tz=clima.TZ).date()
        clima.descargar_pronostico = lambda pasados=15, futuros=5: horario_falso(
            hoy - timedelta(days=pasados), hoy + timedelta(days=futuros))
        clima.ANIO_INICIO_CALIBRACION = date.today().year - 4
        clima.cmd_calibrar()
        umbr = json.loads((Path(d) / "umbrales_fwi.json").read_text())
        assert len(umbr["cuantiles"]) == 101 and umbr["n_dias"] > 100
        clima.cmd_hoy()
        out = json.loads((Path(d) / "clima_hoy.json").read_text())
        assert 0 <= out["hoy"]["indice"] <= 1 and len(out["pronostico"]) == clima.DIAS_PRONOSTICO
        clima.cmd_hoy()   # segunda corrida el mismo dia: no debe duplicar filas
        hist = pd.read_csv(Path(d) / "clima_historial.csv")
        assert len(hist) == 1


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f()
            print("OK ", nombre)
