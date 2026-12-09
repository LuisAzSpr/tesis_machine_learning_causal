# Efecto causal de la cochera en el alquiler de departamentos en Lima

Tesis de Luis Angel Azaña Vega (Ciencia de la Computación, UNI). Asesor: Cesar Jesús Lara Ávila.

**Pregunta:** ¿cuánto aumenta el precio de oferta de un alquiler en Lima por incluir cochera, comparando departamentos equivalentes en todo lo demás?
**Resultado principal:** +7.5 % (IC 95 %: 3.7–11.4 %), unos S/ 199 al mes. Es casi nulo donde la cochera es habitual y llega a ≈ 18 % donde escasea.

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

## Informe (`informe/`)

- `tesis.tex` → `tesis.pdf` y `tesis.docx` (manuscrito; el DOCX lo genera `a_docx.py`), `presentacion.tex` → `presentacion.pdf`, `guia_explicativa.pdf`, `resumen_modelo_irm.pdf`.
- Para regenerar las tablas y compilar (desde `informe/`): `../.venv/Scripts/python.exe tablas_manuscrito.py`, luego `./tectonic.exe --keep-intermediates tesis.tex` y `../.venv/Scripts/python.exe a_docx.py`.

## Reproducir todo

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe main.py            # notebooks, tablas, PDF, DOCX y manifest.sha256
.venv/Scripts/python.exe -m pytest tests -q # pruebas de no fuga
```

`main.py --rapido` omite la simulación; `main.py --solo-informe` solo rehace tablas, PDF y DOCX. El protocolo preespecificado está en `protocol/` y el esquema de datos y la política de privacidad en `data_schema/`.

Los datos (`data/`, `csv/`) y la clave (`.env`) no se versionan.
