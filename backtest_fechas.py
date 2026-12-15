"""
backtest_fechas.py - Prueba simple del componente de CLIMA con incendios reales cercanos.

Para cada fecha de la lista, calcula el FWI de ese dia (con clima real de Open-Meteo en el centro
del cerro), su percentil frente a la historia nov-mar y la clase de la escala europea (EEA).
Asi se ve si los dias con incendio cercano tenian un clima "alto" segun el modelo.

Uso (desde la carpeta del proyecto, con internet):
    python backtest_fechas.py
    python backtest_fechas.py 2024-01-14 2025-12-29      # fechas propias

Resultado: tabla en pantalla y data/backtest_fechas.csv

LIMITES (importante para interpretar):
  - Son pocos casos: no prueban nada por si solos, solo dan una primera senal.
  - Casi todos los incendios en Chile son de origen humano: un dia "bajo" con incendio no invalida el
    modelo, y un dia "alto" sin incendio tampoco.
  - Las fechas son de noticias y no estan confirmadas con el registro de CONAF; ajustalas si tienes
    la fecha exacta de inicio.
  - Esto prueba solo el clima. No prueba el mapa espacial.
"""
import json
import sys
from datetime import date, timedelta

import pandas as pd

import clima

# (fecha de inicio aproximada, descripcion). Fuente: prensa; verificar con CONAF.
INCENDIOS = [
    ("2024-01-14", "Pie Andino, Colina-Lo Barnechea (>900 ha)"),
    ("2024-12-31", "Pastizales ladera Mapocho, Lo Barnechea (pirotecnia)"),
    ("2025-12-10", "Incendio forestal en Lo Barnechea (superficie sin informar)"),
    ("2025-12-29", "San Carlos de Apoquindo, Las Condes (>470 ha)"),
]

# Escala europea de referencia (EEA, datos ERA5). NO es una escala oficial chilena.
CLASES_EEA = [(5.2, "muy bajo"), (11.2, "bajo"), (21.3, "moderado"), (38.0, "alto"), (50.0, "muy alto")]


def clase_eea(fwi):
    for limite, nombre in CLASES_EEA:
        if fwi < limite:
            return nombre
    return "extremo"


def main():
    ruta = clima.DATOS / "umbrales_fwi.json"
    if not ruta.exists():
        sys.exit("Falta data/umbrales_fwi.json: corre primero 'python clima.py calibrar'.")
    cuantiles = json.loads(ruta.read_text())["cuantiles"]

    casos = [(a, "fecha indicada por ti") for a in sys.argv[1:]] or INCENDIOS
    por_temporada = {}
    for f, desc in casos:
        d = date.fromisoformat(f)
        por_temporada.setdefault(clima._inicio_temporada(d), []).append((d, desc))

    filas = []
    for ini, lista in sorted(por_temporada.items()):
        fin = max(d for d, _ in lista) + timedelta(days=2)
        print(f"Temporada desde {ini} ...")
        horario = clima.descargar_archivo(ini - timedelta(days=1), fin)
        res = clima.correr_fwi(clima.valores_de_mediodia(horario))
        res["indice"] = [clima.indice_desde_fwi(v, cuantiles) for v in res["fwi"]]
        for d, desc in lista:
            f = pd.Timestamp(d)
            if f not in res.index:
                print(f"  sin datos para {d}")
                continue
            r = res.loc[f]
            previos = res.loc[f - pd.Timedelta(days=3): f - pd.Timedelta(days=1)]
            filas.append({
                "fecha": d.isoformat(), "incendio": desc,
                "fwi": round(r["fwi"], 1), "percentil": round(r["indice"], 2),
                "categoria_modelo": clima.categoria(r["indice"]),
                "clase_eea": clase_eea(r["fwi"]),
                "temp_c": round(r["t"], 1), "hr_pct": round(r["rh"]), "viento_kmh": round(r["w"], 1),
                "lluvia_24h_mm": round(r["lluvia"], 1),
                "fwi_max_3_dias_previos": round(previos["fwi"].max(), 1) if len(previos) else None,
            })

    if not filas:
        sys.exit("No se calculo ninguna fecha.")
    df = pd.DataFrame(filas)
    clima.DATOS.mkdir(exist_ok=True)
    df.to_csv(clima.DATOS / "backtest_fechas.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 40)
    print()
    print(df.to_string(index=False))
    print("\nGuardado en data/backtest_fechas.csv")
    print("Referencia: p50 =", cuantiles[50], "| p90 =", cuantiles[90], "| p97 =", cuantiles[97])


if __name__ == "__main__":
    main()
