# Esquema de datos y política de privacidad

## Insumos (no se versionan)

| Archivo | Contenido | Origen |
|---|---|---|
| `data/data_wrangling_20250324_202229.csv` | 3 739 avisos crudos de alquiler (marzo de 2025), con descripción y dirección | Web scraping de un portal inmobiliario |
| `csv/cochera_llm_cache.jsonl` | Respuestas del modelo de lenguaje por fragmento de texto | notebook 2b |

## Tablas derivadas (no se versionan)

| Archivo | Unidad | Clave | Generado por |
|---|---|---|---|
| `csv/data_causal_base.csv` | Aviso auditado | `id_aviso` | notebook 2 |
| `csv/cochera_extraccion.csv` | Aviso | `id_aviso` | notebook 2b |
| `csv/validacion_cochera_para_etiquetar.csv` | Aviso (muestra de 249) | `id_aviso` | notebook 2b |

## Diccionario

El diccionario completo, con faltantes por variable, está en `notebooks/resultados/tablas/R1_diccionario.csv`. Las variables del análisis son:

| Variable | Tipo | Descripción |
|---|---|---|
| `precio` | numérica | Precio de oferta mensual en soles; Y = ln(precio) |
| `T_cochera` | binaria | 1 = cochera incluida, 0 = sin cochera; vacío si es de costo extra o ambigua |
| `area`, `dormitorios`, `banos` | numéricas | Atributos declarados en el aviso |
| `antiguedad` | numérica | Años del edificio; faltante codificado con indicador |
| `distrito`, `latitud`, `longitud` | ubicación | Geocodificación con la API de Google |
| `precision` | categórica | ROOFTOP, RANGE_INTERPOLATED, GEOMETRIC_CENTER o APPROXIMATE |
| `edificio_id`, `celda_1km` | agrupamiento | Edificio (mismas coordenadas) y bloque espacial de 1 km |
| `es_duplicado` | binaria | Re-publicación o publicación cruzada detectada en la auditoría |

## Cobertura

Por distrito: `notebooks/resultados/tablas/R1_cobertura_distrito.csv`. Flujo de exclusiones: `R1_exclusiones.csv`.

## Privacidad

- Los datos crudos, las tablas derivadas y la clave de la API (`.env`) están en `.gitignore`.
- La base analítica no contiene descripciones, direcciones, teléfonos ni correos (lo verifica `tests/test_pipeline.py`).
- Antes de enviar texto a la API se enmascaran teléfonos, correos y enlaces, y solo se envía el fragmento alrededor de la mención de cochera.
- Las tablas y figuras publicadas solo muestran agregados.
