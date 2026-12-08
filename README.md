# Riesgo de incendio · Cerro del Medio

Mapa que se actualiza solo cada día y se publica como página web.

## Cómo funciona

    riesgo = parte_fija + 0.316 × índice_clima × factor_combustible

- `data/parte_fija.tif` y `data/factor_combustible.tif` salen de QGIS (sequedad, zona urbana, senderos, pendiente, orientación, estero y cobertura). Cambian solo cuando se actualiza alguna capa.
- `clima.py` descarga el clima de Open-Meteo, calcula el FWI y lo convierte en un índice 0–1 (percentil frente a nov–mar desde 2001).
- `generar_mapa.py` junta todo y escribe en `docs/` el mapa de hoy y de los próximos 5 días.
- `docs/index.html` es la página (Leaflet). GitHub Pages publica la carpeta `docs/`.
- `.github/workflows/diario.yml` corre todo cada día ~06:00 (Santiago) y guarda el resultado en el repositorio.

## Probar en el computador

    pip install -r requirements.txt
    python clima.py test          # pruebas de las fórmulas, sin internet
    python clima.py calibrar      # una sola vez (o cada pocos años)
    python generar_mapa.py        # descarga clima de hoy y genera docs/
    python -m http.server -d docs # abrir http://localhost:8000

## Publicar (una sola vez)

1. Crear una cuenta en github.com y un repositorio nuevo (por ejemplo `cerro-del-medio-riesgo`). Si la directiva no debe ver el código, ponerlo privado: Pages en repos privados requiere un plan de pago, así que en el plan gratis el repositorio debe ser público.
2. Subir TODO el contenido de esta carpeta (incluida la carpeta oculta `.github`) con "Add file → Upload files" o con git.
3. En el repositorio: Settings → Pages → Source: "Deploy from a branch", rama `main`, carpeta `/docs`.
4. En la pestaña Actions, abrir "Actualizar mapa de riesgo" y pulsar "Run workflow" para la primera corrida.
5. El enlace queda como `https://<usuario>.github.io/<repositorio>/`.

## Actualizar la sequedad

Cuando haya una imagen Sentinel-2 nueva: recalcular NDMI y sequedad en QGIS, rehacer `parte_fija.tif` (= riesgo sin clima × factor) y reemplazarlo en `data/`; cambiar `SEQUEDAD_IMAGEN` en `generar_mapa.py`.

## Limitaciones conocidas

- La sequedad usa una sola imagen (28-11-2026) y los umbrales de NDMI son provisionales (−0,07 y 0,22).
- El factor de suelo desnudo (0,7) es un valor propio, no calibrado.
- El clima es un único valor para todo el cerro.
- Pesos AHP y escala no validados con incendios históricos.
