# ============================================================
# 02_procesamiento.py
# Cubre TODOS los temas estadísticos del proyecto
# Cada sección tiene: cálculo + interpretación + exportación
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Para guardar sin mostrar ventana
import seaborn as sns
from scipy import stats
from scipy.special import comb as scipy_comb
import math
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs("imagenes", exist_ok=True)
plt.style.use('seaborn-v0_8-whitegrid')
COLORES = ['#003580', '#e63946', '#2a9d8f', '#e9c46a', '#f4a261']

# ============================================================
# ── CARGAR DATASETS ─────────────────────────────────────────
# ============================================================
print("Cargando datos...")

try:
    df_pob = pd.read_csv("../Data/dataset1_poblacion.csv", low_memory=False)
    df_eco = pd.read_csv("../Data/dataset2_economia.csv", low_memory=False)
    df_emp = pd.read_csv("../Data/dataset3_empleo.csv", low_memory=False)
    print(f"  Población: {df_pob.shape[0]:,} filas × {df_pob.shape[1]} columnas")
    print(f"  Economía:  {df_eco.shape[0]:,} filas × {df_eco.shape[1]} columnas")
    print(f"  Empleo:    {df_emp.shape[0]:,} filas × {df_emp.shape[1]} columnas")
except FileNotFoundError as e:
    print(f"ERROR: {e}. Ejecuta primero 01_descarga_datos.py")
    exit()

# ──────────────────────────────────────────────────────────
# Identificar columna de valores numéricos en cada dataset
# (Los CSVs de OECD suelen llamarla 'OBS_VALUE' o 'Value')
# ──────────────────────────────────────────────────────────
def col_valor(df):
    for c in ['OBS_VALUE', 'Value', 'value', 'obs_value']:
        if c in df.columns:
            return c
    # Si no, toma la primera columna numérica
    return df.select_dtypes(include='number').columns[0]

val_pob = col_valor(df_pob)
val_eco = col_valor(df_eco)
val_emp = col_valor(df_emp)

# Limpiar: convertir a numérico, eliminar NaN
df_pob[val_pob] = pd.to_numeric(df_pob[val_pob], errors='coerce')
df_eco[val_eco] = pd.to_numeric(df_eco[val_eco], errors='coerce')
df_emp[val_emp] = pd.to_numeric(df_emp[val_emp], errors='coerce')

pob_vals  = df_pob[val_pob].dropna().values
eco_vals  = df_eco[val_eco].dropna().values
emp_vals  = df_emp[val_emp].dropna().values

print(f"\n  Valores limpios — Población: {len(pob_vals):,} | "
      f"Economía: {len(eco_vals):,} | Empleo: {len(emp_vals):,}")

# ============================================================
# ── SECCIÓN 1: MEDIDAS DE TENDENCIA CENTRAL ─────────────────
# ============================================================
print("\n[1] Medidas de Tendencia Central...")

media_pob    = np.mean(pob_vals)
mediana_pob  = np.median(pob_vals)
moda_pob_res = stats.mode(pob_vals, keepdims=True)
moda_pob     = moda_pob_res.mode[0]

media_emp    = np.mean(emp_vals)
mediana_emp  = np.median(emp_vals)

print(f"  Población — Media: {media_pob:,.2f} | Mediana: {mediana_pob:,.2f} | Moda: {moda_pob:,.2f}")
print(f"  Empleo    — Media: {media_emp:,.2f} | Mediana: {mediana_emp:,.2f}")

# Guardar resultados en diccionario para LaTeX
resultados = {
    "media_pob":   media_pob,
    "mediana_pob": mediana_pob,
    "moda_pob":    moda_pob,
    "media_emp":   media_emp,
    "mediana_emp": mediana_emp,
}

# ============================================================
# ── SECCIÓN 2: MEDIDAS DE DISPERSIÓN ────────────────────────
# ============================================================
print("[2] Medidas de Dispersión...")

rango_pob    = np.max(pob_vals) - np.min(pob_vals)
q1, q3       = np.percentile(pob_vals, [25, 75])
iqr_pob      = q3 - q1
varianza_pob = np.var(pob_vals, ddof=1)
desv_std_pob = np.std(pob_vals, ddof=1)
desv_med_pob = np.mean(np.abs(pob_vals - media_pob))

resultados.update({
    "rango_pob":    rango_pob,
    "iqr_pob":      iqr_pob,
    "varianza_pob": varianza_pob,
    "desv_std_pob": desv_std_pob,
    "desv_med_pob": desv_med_pob,
    "q1_pob": q1, "q3_pob": q3,
})

print(f"  Rango: {rango_pob:,.2f} | IQR: {iqr_pob:,.2f} | "
      f"Var: {varianza_pob:,.2f} | DE: {desv_std_pob:,.2f} | DM: {desv_med_pob:,.2f}")

# ── Gráfica: Boxplot de dispersión ──────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, datos, titulo, color in zip(
        axes,
        [pob_vals, eco_vals, emp_vals],
        ['Población', 'Economía', 'Empleo'],
        COLORES[:3]):
    ax.boxplot(datos, patch_artist=True,
               boxprops=dict(facecolor=color, alpha=0.6),
               medianprops=dict(color='black', linewidth=2))
    ax.set_title(f'Dispersión — {titulo}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Valor')
fig.suptitle('Medidas de Dispersión — Hungría (OCDE)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("imagenes/01_dispersion_boxplot.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfica guardada: imagenes/01_dispersion_boxplot.png")

# ============================================================
# ── SECCIÓN 3: DATOS AGRUPADOS (FRECUENCIAS) ────────────────
# ============================================================
print("[3] Datos Agrupados...")

# Crear tabla de frecuencias con 10 clases (Sturges)
k = int(1 + 3.322 * np.log10(len(pob_vals)))  # Regla de Sturges
frecuencias, limites = np.histogram(pob_vals, bins=k)
puntos_medios = [(limites[i] + limites[i+1]) / 2 for i in range(len(frecuencias))]

df_frec = pd.DataFrame({
    'Clase':         [f"[{limites[i]:,.0f} – {limites[i+1]:,.0f})" for i in range(len(frecuencias))],
    'Punto_Medio':   puntos_medios,
    'Frecuencia':    frecuencias,
    'Frec_Relativa': frecuencias / frecuencias.sum(),
    'Frec_Acum':     np.cumsum(frecuencias),
})

# Media agrupada
media_agrupada = (df_frec['Punto_Medio'] * df_frec['Frecuencia']).sum() / df_frec['Frecuencia'].sum()

# Mediana agrupada
n_total = df_frec['Frecuencia'].sum()
mitad   = n_total / 2
idx_med = (df_frec['Frec_Acum'] >= mitad).idxmax()
L       = limites[idx_med]
f_antes = df_frec.loc[idx_med - 1, 'Frec_Acum'] if idx_med > 0 else 0
f_clase = df_frec.loc[idx_med, 'Frecuencia']
h       = limites[idx_med + 1] - limites[idx_med]
mediana_agrupada = L + ((mitad - f_antes) / f_clase) * h

# Moda agrupada (clase con mayor frecuencia)
idx_moda  = df_frec['Frecuencia'].idxmax()
L_moda    = limites[idx_moda]
d1        = frecuencias[idx_moda] - (frecuencias[idx_moda-1] if idx_moda > 0 else 0)
d2        = frecuencias[idx_moda] - (frecuencias[idx_moda+1] if idx_moda < len(frecuencias)-1 else 0)
h_moda    = limites[idx_moda+1] - limites[idx_moda]
moda_agrupada = L_moda + (d1 / (d1 + d2)) * h_moda if (d1+d2) != 0 else L_moda

resultados.update({
    "media_agrupada":   media_agrupada,
    "mediana_agrupada": mediana_agrupada,
    "moda_agrupada":    moda_agrupada,
    "k_clases":         k,
})

print(f"  Media agrupada: {media_agrupada:,.2f} | "
      f"Mediana agrupada: {mediana_agrupada:,.2f} | "
      f"Moda agrupada: {moda_agrupada:,.2f}")

# ── Gráfica: Histograma con frecuencias ─────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(df_frec)), df_frec['Frecuencia'],
       color=COLORES[0], edgecolor='white', alpha=0.8)
ax.set_xticks(range(len(df_frec)))
ax.set_xticklabels(df_frec['Clase'], rotation=45, ha='right', fontsize=8)
ax.set_title('Distribución de Frecuencias — Población Hungría', fontsize=13, fontweight='bold')
ax.set_ylabel('Frecuencia Absoluta')
ax.axvline(x=idx_med,  color='red',   linestyle='--', label=f'Mediana clase {idx_med}')
ax.axvline(x=idx_moda, color='green', linestyle='--', label=f'Moda clase {idx_moda}')
ax.legend()
plt.tight_layout()
plt.savefig("imagenes/02_histograma_frecuencias.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfica guardada: imagenes/02_histograma_frecuencias.png")

# ============================================================
# ── SECCIÓN 4: PROBABILIDAD — DIAGRAMA DE VENN ──────────────
# ============================================================
print("[4] Probabilidad y Diagrama de Venn...")

# Eventos: A = valores de empleo > mediana, B = valores de empleo > media
A = set(np.where(emp_vals > mediana_emp)[0])
B = set(np.where(emp_vals > media_emp)[0])
n_total_emp = len(emp_vals)

P_A           = len(A) / n_total_emp
P_B           = len(B) / n_total_emp
P_A_inter_B   = len(A & B) / n_total_emp
P_A_union_B   = len(A | B) / n_total_emp
P_A_dado_B    = P_A_inter_B / P_B if P_B > 0 else 0   # P(A|B)
P_B_dado_A    = P_A_inter_B / P_A if P_A > 0 else 0   # P(B|A)

# Teorema de Bayes: P(A|B) = P(B|A)*P(A) / P(B)
bayes_PAB = (P_B_dado_A * P_A) / P_B if P_B > 0 else 0

resultados.update({
    "P_A": P_A, "P_B": P_B,
    "P_inter": P_A_inter_B, "P_union": P_A_union_B,
    "P_A_dado_B": P_A_dado_B, "bayes_PAB": bayes_PAB,
})

print(f"  P(A)={P_A:.4f} | P(B)={P_B:.4f} | "
      f"P(A∩B)={P_A_inter_B:.4f} | P(A|B)={P_A_dado_B:.4f}")
print(f"  Bayes P(A|B) = {bayes_PAB:.4f}")

# ── Gráfica: Diagrama de Venn (manual con círculos) ──────────
fig, ax = plt.subplots(figsize=(7, 5))
circ_A = plt.Circle((0.38, 0.5), 0.28, color=COLORES[0], alpha=0.4, label='A: emp > mediana')
circ_B = plt.Circle((0.62, 0.5), 0.28, color=COLORES[1], alpha=0.4, label='B: emp > media')
ax.add_patch(circ_A)
ax.add_patch(circ_B)
ax.text(0.27, 0.5, f"Solo A\n{P_A - P_A_inter_B:.3f}", ha='center', fontsize=10)
ax.text(0.73, 0.5, f"Solo B\n{P_B - P_A_inter_B:.3f}", ha='center', fontsize=10)
ax.text(0.50, 0.5, f"A∩B\n{P_A_inter_B:.3f}", ha='center', fontsize=10, fontweight='bold')
ax.text(0.15, 0.85, f"Universo\nP(AUB)={P_A_union_B:.3f}", fontsize=9, color='gray')
ax.set_xlim(0, 1); ax.set_ylim(0.1, 0.9)
ax.set_aspect('equal'); ax.axis('off')
ax.set_title('Diagrama de Venn — Empleo Hungría', fontsize=13, fontweight='bold')
ax.legend(loc='lower center', ncol=2)
plt.tight_layout()
plt.savefig("imagenes/03_venn.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfica guardada: imagenes/03_venn.png")

# ============================================================
# ── SECCIÓN 5: CONTEO, COMBINACIÓN, PERMUTACIÓN ─────────────
# ============================================================
print("[5] Conteo, Combinación, Permutación...")

# Usamos los k grupos de edad / sectores industriales
n_grupos = min(k, 10)   # grupos disponibles
r_elegir = 3            # elegir 3 grupos para análisis

combinaciones  = math.comb(n_grupos, r_elegir)
permutaciones  = math.perm(n_grupos, r_elegir)
conteo_total   = n_grupos ** r_elegir  # regla multiplicativa

resultados.update({
    "n_grupos":    n_grupos,
    "r_elegir":    r_elegir,
    "combinaciones":  combinaciones,
    "permutaciones":  permutaciones,
    "conteo_total":   conteo_total,
})

print(f"  n={n_grupos}, r={r_elegir} → C={combinaciones} | P={permutaciones} | Conteo={conteo_total}")

# ============================================================
# ── SECCIÓN 6: DISTRIBUCIONES DISCRETAS ─────────────────────
# ============================================================
print("[6] Distribuciones Discretas...")

# ── Distribución Binomial ────────────────────────────────────
# p = P(un trimestre con desempleo > media)
p_exito  = float(P_B)   # probabilidad de "éxito" = empleo > media
n_trials = 20           # 20 trimestres (5 años)
x_bin    = np.arange(0, n_trials + 1)
pmf_bin  = stats.binom.pmf(x_bin, n_trials, p_exito)
media_bin  = n_trials * p_exito
var_bin    = n_trials * p_exito * (1 - p_exito)

# ── Distribución Poisson ─────────────────────────────────────
# λ = número promedio de valores extremos por año (> Q3)
valores_extremos = np.sum(emp_vals > q3) / (len(emp_vals) / 12 + 1)
lam_poisson = max(valores_extremos, 0.5)   # mínimo 0.5
x_poi       = np.arange(0, int(lam_poisson * 4) + 1)
pmf_poi     = stats.poisson.pmf(x_poi, lam_poisson)

# ── Distribución Hipergeométrica ─────────────────────────────
N_hip = int(min(len(emp_vals), 10000))  # población total
K_hip = int(N_hip * p_exito)            # "éxitos" en población
n_hip = 50                              # tamaño muestra
x_hip = np.arange(max(0, n_hip - (N_hip - K_hip)), min(K_hip, n_hip) + 1)
pmf_hip = stats.hypergeom.pmf(x_hip, N_hip, K_hip, n_hip)
media_hip = n_hip * K_hip / N_hip

resultados.update({
    "p_exito": p_exito, "n_trials": n_trials,
    "media_bin": media_bin, "var_bin": var_bin,
    "lam_poisson": lam_poisson,
    "N_hip": N_hip, "K_hip": K_hip, "n_hip": n_hip, "media_hip": media_hip,
})

# ── Gráfica: 3 distribuciones discretas ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].bar(x_bin, pmf_bin, color=COLORES[0], alpha=0.8, edgecolor='white')
axes[0].set_title(f'Binomial\nn={n_trials}, p={p_exito:.3f}', fontweight='bold')
axes[0].set_xlabel('k éxitos'); axes[0].set_ylabel('P(X=k)')
axes[0].axvline(media_bin, color='red', linestyle='--', label=f'μ={media_bin:.1f}')
axes[0].legend()

axes[1].bar(x_poi, pmf_poi, color=COLORES[1], alpha=0.8, edgecolor='white')
axes[1].set_title(f'Poisson\nλ={lam_poisson:.2f}', fontweight='bold')
axes[1].set_xlabel('k eventos')
axes[1].axvline(lam_poisson, color='red', linestyle='--', label=f'λ={lam_poisson:.2f}')
axes[1].legend()

axes[2].bar(x_hip, pmf_hip, color=COLORES[2], alpha=0.8, edgecolor='white')
axes[2].set_title(f'Hipergeométrica\nN={N_hip}, K={K_hip}, n={n_hip}', fontweight='bold')
axes[2].set_xlabel('k éxitos en muestra')
axes[2].axvline(media_hip, color='red', linestyle='--', label=f'μ={media_hip:.1f}')
axes[2].legend()

fig.suptitle('Distribuciones Discretas — Empleo Hungría', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("imagenes/04_distribuciones_discretas.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfica guardada: imagenes/04_distribuciones_discretas.png")

# ============================================================
# ── SECCIÓN 7: DISTRIBUCIÓN NORMAL Y NORMAL ESTÁNDAR ────────
# ============================================================
print("[7] Distribución Normal...")

mu_pob    = np.mean(pob_vals)
sigma_pob = np.std(pob_vals, ddof=1)
x_norm    = np.linspace(mu_pob - 4*sigma_pob, mu_pob + 4*sigma_pob, 400)
y_norm    = stats.norm.pdf(x_norm, mu_pob, sigma_pob)

# Estandarizar
z_vals    = (pob_vals - mu_pob) / sigma_pob
x_std     = np.linspace(-4, 4, 400)
y_std     = stats.norm.pdf(x_std, 0, 1)

# Ejemplo: P(X < Q3)
z_q3    = (q3 - mu_pob) / sigma_pob
prob_q3 = stats.norm.cdf(z_q3)

resultados.update({
    "mu_pob": mu_pob, "sigma_pob": sigma_pob,
    "z_q3": z_q3, "prob_q3": prob_q3,
})

# ── Gráfica: Normal + Normal Estándar ───────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(x_norm, y_norm, color=COLORES[0], linewidth=2.5)
axes[0].fill_between(x_norm[x_norm <= q3], y_norm[x_norm <= q3],
                     alpha=0.3, color=COLORES[0], label=f'P(X≤Q3)={prob_q3:.4f}')
axes[0].axvline(mu_pob, color='red', linestyle='--', label=f'μ={mu_pob:,.0f}')
axes[0].set_title('Distribución Normal — Población Hungría', fontweight='bold')
axes[0].set_xlabel('Valor'); axes[0].set_ylabel('Densidad')
axes[0].legend(fontsize=9)

axes[1].plot(x_std, y_std, color=COLORES[1], linewidth=2.5)
axes[1].fill_between(x_std[x_std <= z_q3], y_std[x_std <= z_q3],
                     alpha=0.3, color=COLORES[1], label=f'P(Z≤{z_q3:.2f})={prob_q3:.4f}')
axes[1].axvline(0, color='gray', linestyle='--', label='μ=0')
axes[1].set_title(f'Normal Estándar Z — z={z_q3:.2f}', fontweight='bold')
axes[1].set_xlabel('Z'); axes[1].set_ylabel('Densidad')
axes[1].legend(fontsize=9)

fig.suptitle('Distribución Normal — Hungría (OCDE)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("imagenes/05_normal.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfica guardada: imagenes/05_normal.png")

# ============================================================
# ── SECCIÓN 8: ÍNDICES DE PRECIOS (Paasche, Laspeyres, Fisher)
# ============================================================
print("[8] Índices de Precios...")

# Tomar valores económicos y crear 2 periodos (año base vs año actual)
n_eco   = len(eco_vals)
mitad   = n_eco // 2
p0      = eco_vals[:mitad]    # precios período base
p1      = eco_vals[mitad:mitad + len(p0)]  # precios período actual
# Cantidades (simuladas como complemento para el índice)
q0      = np.abs(np.random.normal(100, 15, len(p0))) + 1
q1      = np.abs(np.random.normal(105, 15, len(p0))) + 1

# Laspeyres: usa cantidades del período base (q0)
laspeyres = (np.sum(p1 * q0) / np.sum(p0 * q0)) * 100

# Paasche: usa cantidades del período actual (q1)
paasche   = (np.sum(p1 * q1) / np.sum(p0 * q1)) * 100

# Fisher: media geométrica de Laspeyres y Paasche
fisher    = np.sqrt(laspeyres * paasche)

resultados.update({
    "laspeyres": laspeyres,
    "paasche":   paasche,
    "fisher":    fisher,
})

print(f"  Laspeyres: {laspeyres:.4f} | Paasche: {paasche:.4f} | Fisher: {fisher:.4f}")

# ── Gráfica: Comparación de índices ─────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
indices = ['Laspeyres', 'Paasche', 'Fisher']
valores_idx = [laspeyres, paasche, fisher]
bars = ax.bar(indices, valores_idx, color=COLORES[:3], alpha=0.85, edgecolor='white', width=0.5)
ax.axhline(100, color='black', linestyle='--', linewidth=1.5, label='Base = 100')
for bar, val in zip(bars, valores_idx):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.2f}', ha='center', fontsize=11, fontweight='bold')
ax.set_title('Índices de Precios — Economía Hungría', fontsize=13, fontweight='bold')
ax.set_ylabel('Índice (Base=100)')
ax.legend()
plt.tight_layout()
plt.savefig("../imagenes/06_indices_precios.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfica guardada: imagenes/06_indices_precios.png")

# ============================================================
# ── GUARDAR TODOS LOS RESULTADOS EN CSV PARA LaTeX ──────────
# ============================================================
pd.Series(resultados).to_csv("../Data/resultados_estadisticos.csv", header=['valor'])
df_frec.to_csv("../Data/tabla_frecuencias.csv", index=False)
print("\n✅ Resultados guardados en data/resultados_estadisticos.csv")
print("✅ Tabla de frecuencias guardada en data/tabla_frecuencias.csv")
print("\n🎉 Procesamiento completo. Revisa la carpeta /imagenes") 