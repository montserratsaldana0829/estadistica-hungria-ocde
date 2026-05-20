# ============================================================
# 01_descarga_datos.py
# Descarga automática de 3 datasets de OCDE para Hungría
# usando la API SDMX-JSON de OECD Data Explorer
# ============================================================

import requests
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

# ── BASE URL de la API OECD ──────────────────────────────────
BASE = "https://sdmx.oecd.org/public/rest/data"

# ============================================================
# DATASET 1: Población por edad y sexo — Hungría
# Endpoint: OECD.ELS.SAE,DF_DEMO,1.0 
# ============================================================
print("Descargando Dataset 1: Población...")

url1 = (
    f"{BASE}/OECD.ELS.SAE,DF_DEMO,1.0/"
    "HUN.A.POP...?startPeriod=1960&endPeriod=2023"
    "&format=csvfilewithlabels"
)

r1 = requests.get(url1, timeout=120)
with open("data/dataset1_poblacion.csv", "wb") as f:
    f.write(r1.content)
print(f"  ✓ Dataset 1 guardado ({len(r1.content)//1024} KB)")

# ============================================================
# DATASET 2: PIB y precios — Hungría
# Endpoint: OECD.SDD.NAD,DSD_NAMAIN1,1.0
# ============================================================
print("Descargando Dataset 2: PIB y Precios...")

url2 = (
    f"{BASE}/OECD.SDD.NAD,DSD_NAMAIN1,1.0/"
    "HUN.A.B1GQ+P3+P5+P6+P7....XDC.V.?startPeriod=1960&endPeriod=2023"
    "&format=csvfilewithlabels"
)

r2 = requests.get(url2, timeout=120)
with open("data/dataset2_economia.csv", "wb") as f:
    f.write(r2.content)
print(f"  ✓ Dataset 2 guardado ({len(r2.content)//1024} KB)")

# ============================================================
# DATASET 3: Fuerza Laboral — Hungría
# Endpoint: OECD.ELS.SAE,DF_STLABOUR,4.0
# ============================================================
print("Descargando Dataset 3: Empleo...")

url3 = (
    f"{BASE}/OECD.ELS.SAE,DF_STLABOUR,4.0/"
    "HUN.A...?startPeriod=1980&endPeriod=2023"
    "&format=csvfilewithlabels"
)

r3 = requests.get(url3, timeout=120)
with open("data/dataset3_empleo.csv", "wb") as f:
    f.write(r3.content)
print(f"  ✓ Dataset 3 guardado ({len(r3.content)//1024} KB)")

print("\n✅ Todos los datasets descargados correctamente en /data") 