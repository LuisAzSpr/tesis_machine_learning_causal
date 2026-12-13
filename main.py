"""Reconstruye los resultados de la tesis con una sola orden.

Uso, desde la raíz del repositorio:
    .venv/Scripts/python.exe main.py             # todos los notebooks y manifest.sha256
    .venv/Scripts/python.exe main.py --rapido    # omite la simulación semisintética (~8 min)

Insumos autorizados (no se versionan): data/data_wrangling_20250324_202229.csv y la caché
csv/cochera_llm_cache.jsonl. Con la caché completa, el notebook 2b no llama a la API.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parent
NB = RAIZ / "notebooks"
ORDEN = ["notebook2_auditoria", "notebook2b_extraccion_ia", "notebook3b_efecto_cochera", "notebook3c_placebo_cate",
         "notebook3_estimacion_causal", "notebook4_semisintetico", "notebook_resumen"]


def correr_notebook(nombre):
    ruta = NB / f"{nombre}.ipynb"
    t0 = time.time()
    nb = nbformat.read(ruta, as_version=4)
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbformat.write(nb, ruta)
    print(f"  {nombre}: {time.time() - t0:.0f} s")


def huella(p):
    """SHA-256 del archivo; en los de texto, con fin de línea LF para que coincida en Windows y en Linux."""
    b = p.read_bytes()
    if p.suffix in (".csv", ".json", ".txt"):
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def manifest():
    rutas = sorted(p for p in (NB / "resultados").rglob("*.*") if p.is_file())
    lineas = [f"{huella(p)}  {p.relative_to(RAIZ).as_posix()}" for p in rutas]
    (RAIZ / "manifest.sha256").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"  manifest.sha256: {len(lineas)} archivos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="omite notebook4_semisintetico")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    faltan = [p for p in ("data/data_wrangling_20250324_202229.csv", "csv/cochera_llm_cache.jsonl") if not (RAIZ / p).exists()]
    if faltan:
        sys.exit(f"Faltan insumos: {', '.join(faltan)}")
    print("1. Notebooks")
    for n in ORDEN:
        if a.rapido and n == "notebook4_semisintetico":
            continue
        correr_notebook(n)
    print("2. Integridad")
    manifest()


if __name__ == "__main__":
    main()
