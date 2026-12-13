# Efecto causal de la cochera en el alquiler de departamentos en Lima

Tesis de Luis Angel Azaña Vega (Ciencia de la Computación, UNI). Asesor: Cesar Jesús Lara Ávila.

**Pregunta:** bajo los supuestos declarados, ¿cuánto cambia el precio de oferta de un alquiler en Lima cuando el aviso incluye al menos una cochera, comparando departamentos equivalentes en lo observado?
**Resultado principal:** +7.5 % (IC 95 %: 3.7–11.4 %), unos S/ 199 al mes, en avisos con dirección exacta y soporte común. Difiere por clase de distrito (1.5 %, 10.3 % y 17.8 %).
**Versión evaluada:** los resultados de la tesis corresponden al commit `dc6b1d15d1a7d026312681cba70c638e827aec03`.

## Notebooks (`notebooks/`), en orden de ejecución

| Notebook | Qué hace |
|---|---|
| `notebook2_auditoria` | Limpia el crudo: duplicados, geocodificación, solo ROOFTOP. Genera `csv/data_causal_base.csv` |
| `notebook2b_extraccion_ia` | Mide la cochera desde el texto (regex + `gpt-4.1-mini`, con caché). Necesita `API_KEY_OPENAI` en `.env` |
| `notebook3b_efecto_cochera` | **Resultado principal**: DML-IRM, soporte común, grilla, sensibilidad y GATE |
| `notebook3c_placebo_cate` | Refutadores (placebo, causa común aleatoria, submuestras) y CATE con bosque causal validado con BLP |
| `notebook3_estimacion_causal` | Análisis secundario: efecto de un baño adicional |
| `notebook4_semisintetico` | Validación con verdad conocida (≈ 8 min) |
| `notebook_resumen` | **Recorrido de toda la tesis** con el EDA resumido (lee los resultados; corre en segundos) |

Módulos: `causal_utils.py` (estimadores), `extraccion_ia.py` (prompt y API), `semisintetico.py` (simulación).
Trabajo previo (EDA): `notebook0_data_wrangling`, `notebook1`.

## Reproducir todo

```
python -m venv .venv
# Windows: .venv/Scripts/python.exe   ·   Linux y macOS: .venv/bin/python
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe main.py            # notebooks en orden y manifest.sha256
.venv/Scripts/python.exe -m pytest tests -q # pruebas de no fuga
```

`main.py` ejecuta los notebooks en el orden de la tabla y escribe `manifest.sha256` con la huella SHA-256 de cada archivo de
`notebooks/resultados/` (los de texto, con fin de línea LF, para que coincida en Windows y en Linux). `main.py --rapido` omite la
simulación. Necesita los insumos privados `data/data_wrangling_20250324_202229.csv` y `csv/cochera_llm_cache.jsonl`; sin ellos no
se puede reejecutar, y las pruebas que usan datos se omiten. El protocolo declarado está en `protocol/` y el esquema de datos y la
política de privacidad en `data_schema/`.

Los datos (`data/`, `csv/`) y la clave (`.env`) no se versionan.
