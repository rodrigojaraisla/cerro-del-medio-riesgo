"""
clima.py - Modulo de clima para el indice de riesgo de incendio de Cerro del Medio.

Que hace:
  1. Descarga clima horario de Open-Meteo (historico + pronostico) para el centro del cerro.
  2. Calcula el sistema canadiense FWI (FFMC, DMC, DC, ISI, BUI, FWI) con valores de las 12:00 locales.
  3. Convierte el FWI del dia en un indice de 0 a 1 (percentil respecto de la historia del lugar).
  4. Guarda data/clima_hoy.json (para el dashboard) y data/clima_historial.csv.

Uso:
  python clima.py test        # prueba las formulas con un caso conocido (no necesita internet)
  python clima.py calibrar    # se corre UNA vez: arma la distribucion historica del FWI (necesita internet)
  python clima.py hoy         # se corre todos los dias (lo hara GitHub Actions)

Datos: Open-Meteo.com (licencia CC BY 4.0). Uso gratuito solo no comercial.
"""
import argparse
import json
import math
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------------------
# CONFIGURACION (lo unico que normalmente editaras)
# ----------------------------------------------------------------------------
UTM_ESTE, UTM_NORTE, UTM_ZONA = 357012.3, 6309405.4, 19   # centro del cerro, EPSG:32719
TZ = "America/Santiago"
INICIO_TEMPORADA = (9, 1)          # el FWI "arranca" cada 1 de septiembre
ANIO_INICIO_CALIBRACION = 2001     # historia usada para calibrar
VENTANA_CALIBRACION = ((11, 1), (3, 31))   # nov-mar: nucleo de la temporada de incendios
DIAS_PRONOSTICO = 5
DATOS = Path(__file__).parent / "data"
URL_ARCHIVO = "https://archive-api.open-meteo.com/v1/archive"
URL_PRONOSTICO = "https://api.open-meteo.com/v1/forecast"
VARIABLES = "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
# Categorias segun el percentil del FWI de hoy frente a la historia nov-mar
CATEGORIAS = [(0.50, "Bajo"), (0.75, "Moderado"), (0.90, "Alto"), (0.97, "Muy alto"), (1.01, "Extremo")]


# ----------------------------------------------------------------------------
# 1. COORDENADAS: UTM (QGIS) -> latitud/longitud (lo que pide Open-Meteo)
# ----------------------------------------------------------------------------
def utm_a_latlon(este, norte, zona, hemisferio_sur=True):
    """Inversa de la proyeccion UTM (formulas de Snyder, elipsoide WGS84)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x = este - 500000.0
    y = norte - (10000000.0 if hemisferio_sur else 0.0)
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
            + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
            + (151 * e1**3 / 96) * math.sin(6 * mu)
            + (1097 * e1**4 / 512) * math.sin(8 * mu))
    n1 = a / math.sqrt(1 - e2 * math.sin(phi1) ** 2)
    t1 = math.tan(phi1) ** 2
    c1 = ep2 * math.cos(phi1) ** 2
    r1 = a * (1 - e2) / (1 - e2 * math.sin(phi1) ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = phi1 - (n1 * math.tan(phi1) / r1) * (
        d**2 / 2
        - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * ep2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * ep2 - 3 * c1**2) * d**6 / 720)
    lon0 = math.radians(zona * 6 - 183)
    lon = lon0 + (d - (1 + 2 * t1 + c1) * d**3 / 6
                  + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * ep2 + 24 * t1**2) * d**5 / 120) / math.cos(phi1)
    return math.degrees(lat), math.degrees(lon)


LAT, LON = utm_a_latlon(UTM_ESTE, UTM_NORTE, UTM_ZONA)


# ----------------------------------------------------------------------------
# 2. SISTEMA CANADIENSE FWI (Van Wagner 1987)
# ----------------------------------------------------------------------------
# Factores de largo del dia, enero..diciembre. Estan calibrados para el hemisferio norte;
# en el sur se usa el mes desplazado 6 meses (aproximacion, ver README).
_EL_DMC = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.2, 8.0, 7.0, 6.0]
_FL_DC = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6]


def fwi_dia(ffmc0, dmc0, dc0, mes, t, rh, w, lluvia):
    """Avanza un dia. t en C, rh en %, w (viento 10 m) en km/h, lluvia de 24 h en mm."""
    rh = min(rh, 100.0)
    i = (mes - 1 + 6) % 12          # mes equivalente del hemisferio norte

    # --- FFMC: humedad del combustible fino ---
    mo = 147.2 * (101 - ffmc0) / (59.5 + ffmc0)
    if lluvia > 0.5:
        rf = lluvia - 0.5
        mo += 42.5 * rf * math.exp(-100 / (251 - mo)) * (1 - math.exp(-6.93 / rf))
        if mo > 150:
            mo += 0.0015 * (mo - 150) ** 2 * math.sqrt(rf)
        mo = min(mo, 250.0)
    ed = 0.942 * rh**0.679 + 11 * math.exp((rh - 100) / 10) + 0.18 * (21.1 - t) * (1 - math.exp(-0.115 * rh))
    if mo > ed:   # secado
        ko = 0.424 * (1 - (rh / 100) ** 1.7) + 0.0694 * math.sqrt(w) * (1 - (rh / 100) ** 8)
        m = ed + (mo - ed) * 10 ** (-(ko * 0.581 * math.exp(0.0365 * t)))
    else:
        ew = 0.618 * rh**0.753 + 10 * math.exp((rh - 100) / 10) + 0.18 * (21.1 - t) * (1 - math.exp(-0.115 * rh))
        if mo < ew:   # humedecimiento
            kl = 0.424 * (1 - ((100 - rh) / 100) ** 1.7) + 0.0694 * math.sqrt(w) * (1 - ((100 - rh) / 100) ** 8)
            m = ew - (ew - mo) * 10 ** (-(kl * 0.581 * math.exp(0.0365 * t)))
        else:
            m = mo
    ffmc = min(max(59.5 * (250 - m) / (147.2 + m), 0.0), 101.0)

    # --- DMC: humedad de la capa de materia organica media ---
    te = max(t, -1.1)
    rk = 1.894 * (te + 1.1) * (100 - rh) * _EL_DMC[i] * 1e-4
    if lluvia > 1.5:
        rw = 0.92 * lluvia - 1.27
        wmi = 20 + 280 / math.exp(0.023 * dmc0)
        if dmc0 <= 33:
            b = 100 / (0.5 + 0.3 * dmc0)
        elif dmc0 <= 65:
            b = 14 - 1.3 * math.log(dmc0)
        else:
            b = 6.2 * math.log(dmc0) - 17.2
        wmr = wmi + 1000 * rw / (48.77 + b * rw)
        pr = max(43.43 * (5.6348 - math.log(wmr - 20)), 0.0)
    else:
        pr = dmc0
    dmc = max(pr + rk, 0.0)

    # --- DC: sequia de la capa profunda ---
    te = max(t, -2.8)
    pe = max((0.36 * (te + 2.8) + _FL_DC[i]) / 2, 0.0)
    if lluvia > 2.8:
        rw = 0.83 * lluvia - 1.27
        smi = 800 * math.exp(-dc0 / 400)
        dr = max(dc0 - 400 * math.log(1 + 3.937 * rw / smi), 0.0)
        dc = dr + pe
    else:
        dc = dc0 + pe

    # --- indices derivados ---
    fm = 147.2 * (101 - ffmc) / (59.5 + ffmc)
    sf = 19.115 * math.exp(-0.1386 * fm) * (1 + fm**5.31 / 4.93e7)
    isi = sf * math.exp(0.05039 * w)                         # propagacion inicial
    if dmc <= 0.4 * dc:
        bui = 0.8 * dmc * dc / (dmc + 0.4 * dc) if (dmc + 0.4 * dc) > 0 else 0.0
    else:
        bui = dmc - (1 - 0.8 * dc / (dmc + 0.4 * dc)) * (0.92 + (0.0114 * dmc) ** 1.7)
    bui = max(bui, 0.0)                                      # combustible disponible
    if bui <= 80:
        bb = 0.1 * isi * (0.626 * bui**0.809 + 2)
    else:
        bb = 0.1 * isi * (1000 / (25 + 108.64 * math.exp(-0.023 * bui)))
    fwi = bb if bb <= 1 else math.exp(2.72 * (0.434 * math.log(bb)) ** 0.647)
    return dict(ffmc=ffmc, dmc=dmc, dc=dc, isi=isi, bui=bui, fwi=fwi)


def correr_fwi(diario, ffmc0=85.0, dmc0=6.0, dc0=15.0):
    """diario: DataFrame indexado por fecha con columnas t, rh, w, lluvia (valores de las 12:00)."""
    filas, estado = [], dict(ffmc=ffmc0, dmc=dmc0, dc=dc0)
    for fecha, r in diario.iterrows():
        estado = fwi_dia(estado["ffmc"], estado["dmc"], estado["dc"], fecha.month,
                         r["t"], r["rh"], r["w"], r["lluvia"])
        filas.append(estado)
    return pd.DataFrame(filas, index=diario.index).join(diario)


# ----------------------------------------------------------------------------
# 3. DESCARGA DE DATOS (Open-Meteo)
# ----------------------------------------------------------------------------
def _pedir(url, params, intentos=4):
    for k in range(intentos):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            print(f"  aviso: HTTP {r.status_code} en {url}", file=sys.stderr)
        except requests.RequestException as e:
            print(f"  aviso: {e}", file=sys.stderr)
        time.sleep(2 ** (k + 1))
    raise RuntimeError(f"No se pudo obtener datos de {url}")


def _horario_a_df(js):
    h = js["hourly"]
    df = pd.DataFrame({"t": h["temperature_2m"], "rh": h["relative_humidity_2m"],
                       "w": h["wind_speed_10m"], "p": h["precipitation"]},
                      index=pd.to_datetime(h["time"]))   # hora local (timezone=TZ)
    return df


def descargar_archivo(inicio, fin):
    js = _pedir(URL_ARCHIVO, dict(latitude=LAT, longitude=LON, start_date=inicio.isoformat(),
                                  end_date=fin.isoformat(), hourly=VARIABLES, timezone=TZ))
    return _horario_a_df(js)


def descargar_pronostico(dias_pasados=15, dias_futuros=DIAS_PRONOSTICO):
    js = _pedir(URL_PRONOSTICO, dict(latitude=LAT, longitude=LON, hourly=VARIABLES, timezone=TZ,
                                     past_days=dias_pasados, forecast_days=dias_futuros + 1))
    return _horario_a_df(js)


def valores_de_mediodia(horario):
    """Pasa de datos horarios a un valor diario a las 12:00 locales; la lluvia es la de las 24 h previas."""
    idx = pd.date_range(horario.index.min(), horario.index.max(), freq="h")
    h = horario.reindex(idx)
    faltan = int(h.isna().any(axis=1).sum())
    if faltan:
        print(f"  aviso: {faltan} horas con datos faltantes, se interpolan", file=sys.stderr)
        h = h.interpolate(limit=6).ffill().bfill()
    h["lluvia"] = h["p"].rolling(24, min_periods=24).sum()
    m = h[h.index.hour == 12].dropna().copy()
    m.index = m.index.normalize()
    return m[["t", "rh", "w", "lluvia"]]


# ----------------------------------------------------------------------------
# 4. INDICE 0-1 Y CATEGORIAS
# ----------------------------------------------------------------------------
def indice_desde_fwi(fwi, cuantiles):
    """Percentil (0-1) del FWI respecto de la historia nov-mar. cuantiles: 101 valores (p0..p100)."""
    return float(np.clip(np.searchsorted(cuantiles, fwi, side="right") / (len(cuantiles) - 1), 0, 1))


def categoria(indice):
    for limite, nombre in CATEGORIAS:
        if indice < limite:
            return nombre
    return CATEGORIAS[-1][1]


def _inicio_temporada(hoy):
    mes, dia = INICIO_TEMPORADA
    ini = date(hoy.year, mes, dia)
    return ini if hoy >= ini else date(hoy.year - 1, mes, dia)


# ----------------------------------------------------------------------------
# 5. COMANDOS
# ----------------------------------------------------------------------------
def cmd_calibrar():
    """Arma la distribucion historica del FWI (una sola vez; puede tardar unos minutos)."""
    DATOS.mkdir(exist_ok=True)
    (m0, d0), (m1, d1) = VENTANA_CALIBRACION
    valores = []
    for anio in range(ANIO_INICIO_CALIBRACION, date.today().year):
        ini, fin = date(anio, INICIO_TEMPORADA[0], INICIO_TEMPORADA[1]), date(anio + 1, m1, d1)
        if fin >= date.today() - timedelta(days=10):
            break
        print(f"Temporada {anio}-{anio + 1}...")
        horario = descargar_archivo(ini - timedelta(days=1), fin)
        res = correr_fwi(valores_de_mediodia(horario))
        ventana = res[((res.index.month > m0) | ((res.index.month == m0) & (res.index.day >= d0))) |
                      ((res.index.month < m1) | ((res.index.month == m1) & (res.index.day <= d1)))]
        valores.extend(ventana["fwi"].tolist())
        time.sleep(1)
    cuantiles = np.percentile(valores, np.arange(0, 101)).round(3).tolist()
    (DATOS / "umbrales_fwi.json").write_text(json.dumps(
        {"cuantiles": cuantiles, "n_dias": len(valores), "ventana": "nov-mar"}, indent=1))
    print(f"Listo: {len(valores)} dias. p50={cuantiles[50]}, p90={cuantiles[90]}, p97={cuantiles[97]}")


def cmd_hoy():
    ruta = DATOS / "umbrales_fwi.json"
    if not ruta.exists():
        sys.exit("Falta data/umbrales_fwi.json: corre primero 'python clima.py calibrar'.")
    cuantiles = json.loads(ruta.read_text())["cuantiles"]

    hoy = pd.Timestamp.now(tz=TZ).date()
    ini = _inicio_temporada(hoy)
    dias_pasados = 15
    corte = hoy - timedelta(days=dias_pasados)
    partes = []
    if ini < corte:   # tramo antiguo desde el archivo historico
        partes.append(descargar_archivo(ini - timedelta(days=1), corte))
    partes.append(descargar_pronostico(dias_pasados))
    horario = pd.concat(partes)
    horario = horario[~horario.index.duplicated(keep="first")].sort_index()
    res = correr_fwi(valores_de_mediodia(horario))
    res = res[res.index >= pd.Timestamp(ini)]
    res["indice"] = [indice_desde_fwi(v, cuantiles) for v in res["fwi"]]
    res["categoria"] = [categoria(v) for v in res["indice"]]

    def fila(f, r):
        return {"fecha": f.date().isoformat(), "indice": round(r["indice"], 3), "categoria": r["categoria"],
                "fwi": round(r["fwi"], 1), "ffmc": round(r["ffmc"], 1), "dmc": round(r["dmc"], 1),
                "dc": round(r["dc"], 1), "isi": round(r["isi"], 1), "bui": round(r["bui"], 1),
                "temperatura_c": round(r["t"], 1), "humedad_rel_pct": round(r["rh"]),
                "viento_kmh": round(r["w"], 1), "lluvia_24h_mm": round(r["lluvia"], 1)}

    f_hoy = pd.Timestamp(hoy)
    if f_hoy not in res.index:
        sys.exit(f"No hay datos para {hoy}.")
    salida = {"generado": pd.Timestamp.now(tz=TZ).isoformat(timespec="minutes"),
              "lat": round(LAT, 5), "lon": round(LON, 5),
              "fuera_de_temporada": hoy.month in (5, 6, 7, 8),
              "hoy": fila(f_hoy, res.loc[f_hoy]),
              "pronostico": [fila(f, r) for f, r in res[res.index > f_hoy].iterrows()],
              "temporada_previa": [fila(f, r) for f, r in res[res.index < f_hoy].iterrows()],
              "fuente": "Open-Meteo.com (CC BY 4.0)"}
    DATOS.mkdir(exist_ok=True)
    (DATOS / "clima_hoy.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False))

    # historial: una fila por dia (si ya existe la fecha, se actualiza)
    h_ruta = DATOS / "clima_historial.csv"
    nueva = pd.DataFrame([salida["hoy"]])
    if h_ruta.exists():
        hist = pd.read_csv(h_ruta)
        hist = hist[hist["fecha"] != salida["hoy"]["fecha"]]
        nueva = pd.concat([hist, nueva], ignore_index=True).sort_values("fecha")
    nueva.to_csv(h_ruta, index=False)
    print(f"{hoy}: FWI {salida['hoy']['fwi']} -> indice {salida['hoy']['indice']} ({salida['hoy']['categoria']})")


def cmd_test():
    """Caso de prueba clasico (Van Wagner y Pickett, 1985): abril, 17 C, 42 %, 25 km/h, sin lluvia."""
    r = fwi_dia(85, 6, 15, mes=10, t=17, rh=42, w=25, lluvia=0)  # mes 10 -> equivale a abril del norte
    esperado = dict(ffmc=87.692, dmc=8.545, dc=19.013, isi=10.853, bui=8.5, fwi=10.096)
    ok = True
    for k, v in esperado.items():
        bien = abs(r[k] - v) < 0.05
        ok &= bien
        print(f"{k:5s} calculado {r[k]:8.3f}  esperado {v:8.3f}  {'OK' if bien else 'ERROR'}")
    print(f"Coordenadas: lat {LAT:.5f}, lon {LON:.5f}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=["test", "calibrar", "hoy"])
    {"test": cmd_test, "calibrar": cmd_calibrar, "hoy": cmd_hoy}[p.parse_args().comando]()
