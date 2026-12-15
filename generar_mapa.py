"""
Genera el mapa diario de riesgo de incendio de Cerro del Medio.

    python generar_mapa.py            # descarga el clima de hoy (Open-Meteo) y arma el mapa
    python generar_mapa.py --offline  # usa data/clima_hoy.json tal como esta (pruebas)

Riesgo = parte_fija + PESO_CLIMA * indice_clima * factor_combustible
  - parte_fija.tif        : (sequedad, antropico, pendiente, orientacion, estero) x factor de combustible
  - factor_combustible.tif: 1 - 0.7 * fraccion de suelo desnudo en ventana 3x3
Ambos salen de QGIS (ver README) y se mantienen fijos hasta que se actualice la sequedad.

Salidas en docs/ (lo que publica GitHub Pages): mapa_0.png ... mapa_N.png, estado.json, historial.csv
historial.csv conserva un registro por dia (riesgo medio y maximo del cerro). Los dias previos a la primera
ejecucion se reconstruyen con el clima de la temporada y las capas fijas actuales (origen = reconstruido).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import clima

RAIZ = Path(__file__).parent
DATOS = RAIZ / "data"
SALIDA = RAIZ / "docs"

PESO_CLIMA = 0.316
EPSG_UTM = 32719
SEQUEDAD_IMAGEN = "2026-11-28"      # fecha de la imagen Sentinel-2 usada para la sequedad (editar al actualizarla)
OPACIDAD = 0.78
FACTOR_ZOOM = 2                     # el PNG se muestrea a ~5 m para que el borde no se vea tan escalonado

# ColorBrewer RdYlGn invertida: 0 = verde (riesgo bajo) ... 1 = rojo (riesgo alto)
_PARADAS = ["006837", "1a9850", "66bd63", "a6d96a", "d9ef8b", "ffffbf",
            "fee08b", "fdae61", "f46d43", "d73027", "a50026"]
RAMPA = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in _PARADAS], dtype=float)


# ---------------------------------------------------------------- lectura del GeoTIFF
def leer_tif(ruta):
    """Devuelve (matriz float32 con NaN en NoData, [oeste, norte, res_x, res_y])."""
    im = Image.open(ruta)
    a = np.array(im, dtype="float32")
    tags = im.tag_v2
    esc, tie = tags[33550], tags[33922]
    nodata = float(tags[42113]) if 42113 in tags else None
    if nodata is not None:
        a[a == np.float32(nodata)] = np.nan
    a[a < -1e30] = np.nan
    return a, (tie[3], tie[4], esc[0], esc[1])


# ---------------------------------------------------------------- UTM directo (lat/lon -> este/norte)
def latlon_a_utm(lat, lon, zona=19):
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    al = [n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240]
    phi, dl = np.radians(lat), np.radians(lon) - math.radians(zona * 6 - 183)
    c = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - c * np.arctanh(c * np.sin(phi)))
    xi = np.arctan2(t, np.cos(dl))
    eta = np.arctanh(np.sin(dl) / np.sqrt(1 + t**2))
    este = 500000 + k0 * A * (eta + sum(al[j - 1] * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j in (1, 2, 3)))
    norte = 10000000 + k0 * A * (xi + sum(al[j - 1] * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j in (1, 2, 3)))
    return este, norte


# ---------------------------------------------------------------- riesgo y color
def calcular_riesgo(parte_fija, factor, indice):
    return np.clip(parte_fija + PESO_CLIMA * indice * factor, 0, 1)


def colorear(r):
    """r: matriz 0-1 con NaN -> imagen RGBA (rampa fija 0-1, transparente fuera del cerro)."""
    x = np.clip(np.nan_to_num(r, nan=0.0), 0, 1) * (len(RAMPA) - 1)
    i = np.minimum(x.astype(int), len(RAMPA) - 2)
    fr = (x - i)[..., None]
    rgb = RAMPA[i] * (1 - fr) + RAMPA[i + 1] * fr
    alfa = np.where(np.isnan(r), 0, int(255 * OPACIDAD))
    return np.dstack([rgb.round().astype("uint8"), alfa.astype("uint8")])


HISTORIAL_COLUMNAS = ["fecha", "indice_clima", "categoria", "riesgo_medio", "riesgo_max", "fwi",
                      "temperatura_c", "humedad_rel_pct", "viento_kmh", "lluvia_24h_mm", "origen"]


def actualizar_historial(parte_fija, factor, hoy, previos):
    """Agrega hoy (siempre se sobrescribe) y los dias previos que falten. Devuelve el DataFrame guardado."""
    import pandas as pd

    ruta = SALIDA / "historial.csv"
    hist = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=HISTORIAL_COLUMNAS)

    def fila(d, origen):
        r = calcular_riesgo(parte_fija, factor, d["indice"])
        return {"fecha": d["fecha"], "indice_clima": d["indice"], "categoria": d["categoria"],
                "riesgo_medio": round(float(np.nanmean(r)), 3), "riesgo_max": round(float(np.nanmax(r)), 3),
                "fwi": d["fwi"], "temperatura_c": d["temperatura_c"], "humedad_rel_pct": d["humedad_rel_pct"],
                "viento_kmh": d["viento_kmh"], "lluvia_24h_mm": d["lluvia_24h_mm"], "origen": origen}

    nuevas = [fila(d, "reconstruido") for d in previos if d["fecha"] not in set(hist["fecha"])]
    hist = hist[hist["fecha"] != hoy["fecha"]]
    nuevas.append(fila(hoy, "diario"))
    hist = pd.concat([hist, pd.DataFrame(nuevas)], ignore_index=True)[HISTORIAL_COLUMNAS]
    hist = hist.sort_values("fecha").reset_index(drop=True)
    hist.to_csv(ruta, index=False)
    return hist


def malla_latlon(shape, geo):
    """Define la malla de salida en lat/lon y, para cada pixel, la fila/columna del raster UTM."""
    oeste, norte, rx, ry = geo
    filas, cols = shape
    este_max, sur = oeste + cols * rx, norte - filas * ry
    lat_c, lon_c = [], []
    for e, n in [(oeste, norte), (este_max, norte), (oeste, sur), (este_max, sur)]:
        la, lo = clima.utm_a_latlon(e, n, 19)
        lat_c.append(la); lon_c.append(lo)
    lat_min, lat_max, lon_min, lon_max = min(lat_c), max(lat_c), min(lon_c), max(lon_c)
    h, w = filas * FACTOR_ZOOM, cols * FACTOR_ZOOM
    lat = lat_max - (np.arange(h) + 0.5) / h * (lat_max - lat_min)
    lon = lon_min + (np.arange(w) + 0.5) / w * (lon_max - lon_min)
    LO, LA = np.meshgrid(lon, lat)
    e, n = latlon_a_utm(LA, LO)
    col = np.floor((e - oeste) / rx).astype(int)
    fil = np.floor((norte - n) / ry).astype(int)
    dentro = (col >= 0) & (col < cols) & (fil >= 0) & (fil < filas)
    return fil.clip(0, filas - 1), col.clip(0, cols - 1), dentro, [[lat_min, lon_min], [lat_max, lon_max]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="no descargar clima; usar data/clima_hoy.json")
    args = ap.parse_args()

    if not args.offline:
        clima.cmd_hoy()
    ruta = DATOS / "clima_hoy.json"
    if not ruta.exists():
        sys.exit("Falta data/clima_hoy.json")
    cl = json.loads(ruta.read_text())

    parte_fija, geo = leer_tif(DATOS / "parte_fija.tif")
    factor, _ = leer_tif(DATOS / "factor_combustible.tif")
    valido = ~np.isnan(parte_fija) & ~np.isnan(factor)
    parte_fija, factor = np.where(valido, parte_fija, np.nan), np.where(valido, factor, np.nan)
    fil, col, dentro, limites = malla_latlon(parte_fija.shape, geo)

    SALIDA.mkdir(exist_ok=True)
    dias = [cl["hoy"]] + cl["pronostico"]
    resumen = []
    for k, d in enumerate(dias):
        r = calcular_riesgo(parte_fija, factor, d["indice"])
        rimg = np.where(dentro, r[fil, col], np.nan)
        Image.fromarray(colorear(rimg), "RGBA").save(SALIDA / f"mapa_{k}.png", optimize=True)
        resumen.append({"fecha": d["fecha"], "indice_clima": d["indice"], "categoria": d["categoria"],
                        "riesgo_medio": round(float(np.nanmean(r)), 3),
                        "riesgo_max": round(float(np.nanmax(r)), 3),
                        "fwi": d["fwi"], "temperatura_c": d["temperatura_c"],
                        "humedad_rel_pct": d["humedad_rel_pct"], "viento_kmh": d["viento_kmh"],
                        "lluvia_24h_mm": d["lluvia_24h_mm"]})
    hist = actualizar_historial(parte_fija, factor, cl["hoy"], cl.get("temporada_previa", []))
    # borra mapas de ejecuciones anteriores que sobren
    for f in SALIDA.glob("mapa_*.png"):
        if int(f.stem.split("_")[1]) >= len(dias):
            f.unlink()

    estado = {"generado": cl["generado"], "limites": limites, "centro": [cl["lat"], cl["lon"]],
              "sequedad_imagen": SEQUEDAD_IMAGEN, "fuera_de_temporada": cl["fuera_de_temporada"],
              "dias": resumen, "fuente_clima": cl["fuente"]}
    (SALIDA / "estado.json").write_text(json.dumps(estado, indent=1, ensure_ascii=False))
    h = resumen[0]
    print(f"{h['fecha']}: clima {h['indice_clima']} ({h['categoria']}) -> riesgo medio {h['riesgo_medio']}, "
          f"max {h['riesgo_max']}; {len(dias)} mapas y {len(hist)} dias de historial en {SALIDA}")


if __name__ == "__main__":
    main()
