"""Reconstruye los resultados de la tesis con una sola orden.

Uso, desde la raíz del repositorio:
    .venv/Scripts/python.exe main.py             # notebooks, tablas, PDF, DOCX y manifest
    .venv/Scripts/python.exe main.py --rapido    # omite la simulación semisintética (~8 min)
    .venv/Scripts/python.exe main.py --solo-informe

Insumos autorizados (no se versionan): data/data_wrangling_20250324_202229.csv y la caché
csv/cochera_llm_cache.jsonl. Con la caché completa, el notebook 2b no llama a la API.
"""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parent
NB = RAIZ / "notebooks"
INF = RAIZ / "informe"
ORDEN = ["notebook2_auditoria", "notebook2b_extraccion_ia", "notebook3b_efecto_cochera", "notebook3c_placebo_cate",
         "notebook3_estimacion_causal", "notebook4_semisintetico", "notebook_resumen"]


def correr_notebook(nombre):
    ruta = NB / f"{nombre}.ipynb"
    t0 = time.time()
    nb = nbformat.read(ruta, as_version=4)
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbformat.write(nb, ruta)
    print(f"  {nombre}: {time.time() - t0:.0f} s")


def compilar(tex):
    subprocess.run([str(INF / "tectonic.exe"), "--keep-intermediates", tex], cwd=INF, check=True, capture_output=True)
    print(f"  {tex} -> {Path(tex).with_suffix('.pdf').name}")


def manifest():
    rutas = sorted([*(NB / "resultados").rglob("*.*"), *(INF / "tablas").glob("*.tex"), *INF.glob("*.pdf"), *INF.glob("*.docx")])
    lineas = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(RAIZ).as_posix()}" for p in rutas if p.is_file()]
    (RAIZ / "manifest.sha256").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"  manifest.sha256: {len(lineas)} archivos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="omite notebook4_semisintetico")
    ap.add_argument("--solo-informe", action="store_true", help="solo tablas, PDF, DOCX y manifest")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if not a.solo_informe:
        faltan = [p for p in ("data/data_wrangling_20250324_202229.csv", "csv/cochera_llm_cache.jsonl") if not (RAIZ / p).exists()]
        if faltan:
            sys.exit(f"Faltan insumos: {', '.join(faltan)}")
        print("1. Notebooks")
        for n in ORDEN:
            if a.rapido and n == "notebook4_semisintetico":
                continue
            correr_notebook(n)

    print("2. Tablas del manuscrito")
    subprocess.run([sys.executable, "tablas_manuscrito.py"], cwd=INF, check=True)
    print("3. PDF")
    for tex in ("tesis.tex", "presentacion.tex"):
        compilar(tex)
    print("4. DOCX")
    subprocess.run([sys.executable, "a_docx.py"], cwd=INF, check=True)
    print("5. Integridad")
    manifest()


if __name__ == "__main__":
    main()
