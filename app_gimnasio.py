import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Gimnasio: dónde invertir", layout="wide")

# ---------------------------------------------------------------
# Constantes de diseño
# ---------------------------------------------------------------
COLOR = "#0F766E"          # único color fuerte: lo que importa
GRIS = "#B8BEC4"           # contexto
PALETA = ["#0F766E", "#B45309", "#6D28D9", "#BE123C", "#1D4ED8", "#65A30D"]

# Metas de referencia (supuestos del proyecto, no cifras oficiales)
META_MEJORA = 12.0         # % de mejora de rendimiento en 12 semanas
META_ASISTENCIA = 3.0      # días por semana
META_ENTRENADOR = 50.0     # % de socios con entrenador
META_SATISFACCION = 8.0    # escala de 1 a 10

ACCIONES = {
    "Constantes con entrenador": (
        "Mantener y reconocer: metas avanzadas, reconocimiento mensual y un "
        "programa de referidos para que inviten a nuevos socios."),
    "Ocasionales": (
        "Reactivar: recordatorios, un reto de 4 semanas para llegar a 3 días "
        "por semana y una sesión de prueba con entrenador."),
    "Veteranos estancados": (
        "Renovar: revisar su rutina cada trimestre, evaluar su progreso con "
        "entrenador y ofrecer retos nuevos para romper el estancamiento."),
}


# ---------------------------------------------------------------
# Datos y cálculos
# ---------------------------------------------------------------
@st.cache_data
def cargar():
    return pd.read_csv(Path(__file__).parent / "socios_limpios.csv")


df = cargar()
VARS = ["asistencia_semanal", "satisfaccion", "mejora_rendimiento_pct", "meses_inscrito"]


@st.cache_data
def segmentar(k):
    """K-means sobre las variables estandarizadas (z-score)."""
    Z = ((df[VARS] - df[VARS].mean()) / df[VARS].std()).to_numpy()
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    return km.labels_, float(silhouette_score(Z, km.labels_))


def perfil_segmentos(etiquetas):
    d = df.assign(seg=etiquetas)
    p = d.groupby("seg").agg(
        socios=("id_socio", "count"),
        asistencia=("asistencia_semanal", "mean"),
        satisfaccion=("satisfaccion", "mean"),
        mejora=("mejora_rendimiento_pct", "mean"),
        meses=("meses_inscrito", "mean"),
        con_entrenador=("usa_entrenador", "mean"),
    )
    return p


def nombrar_k3(p):
    """Pone nombre a cada segmento según su perfil (no según su número)."""
    constantes = p["asistencia"].idxmax()
    resto = p.drop(constantes)
    veteranos = resto["meses"].idxmax()
    ocasionales = [i for i in resto.index if i != veteranos][0]
    return {constantes: "Constantes con entrenador",
            ocasionales: "Ocasionales",
            veteranos: "Veteranos estancados"}


def limpiar(ax):
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=0)


# Segmentación base (k = 3) y modelo de regresión del simulador
etq3, sil3 = segmentar(3)
perfil3 = perfil_segmentos(etq3)
nombres3 = nombrar_k3(perfil3)

A = np.column_stack([np.ones(len(df)), df["asistencia_semanal"], df["usa_entrenador"]])
coef, *_ = np.linalg.lstsq(A, df["mejora_rendimiento_pct"].to_numpy(), rcond=None)
pred = A @ coef
ss_res = float(((df["mejora_rendimiento_pct"] - pred) ** 2).sum())
ss_tot = float(((df["mejora_rendimiento_pct"] - df["mejora_rendimiento_pct"].mean()) ** 2).sum())
r2 = 1 - ss_res / ss_tot
r2_aj = 1 - (1 - r2) * (len(df) - 1) / (len(df) - 3)

con = df.loc[df["usa_entrenador"] == 1, "mejora_rendimiento_pct"]
sin = df.loc[df["usa_entrenador"] == 0, "mejora_rendimiento_pct"]
dif_global = con.mean() - sin.mean()
p_global = stats.ttest_ind(con, sin, equal_var=True, alternative="greater").pvalue

# ---------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------
st.title("Los socios con entrenador mejoran más: ahí conviene invertir primero")
st.caption(
    "Panel para el administrador del gimnasio. "
    "**Datos simulados con fines académicos**: los resultados muestran el método, "
    "no la realidad de un gimnasio. Las metas son supuestos del proyecto."
)

with st.expander("Sobre este proyecto (clic para leer)"):
    st.markdown(f"""
**Situación.** Un gimnasio quiere que sus socios sean constantes y mejoren su
rendimiento, pero no sabe si le conviene invertir en entrenadores, horarios o
tipos de rutina.

**Pregunta de decisión.** ¿Qué factores explican mejor el progreso de los socios
y dónde conviene invertir primero?

**Datos.** {len(df)} socios **simulados** con semilla fija (reproducibles), sin
datos personales ni de salud. Se generaron con faltantes y errores de captura a
propósito, y se limpiaron con imputación por mediana, capping de errores
extremos y estandarización z-score. Los valores altos reales se conservaron.

**Análisis.**
- *Estadística descriptiva:* medidas, histogramas, diagramas de caja y regla de
  Tukey (IQR) para distinguir errores de datos reales.
- *Inferencia:* prueba t con intervalo de confianza al 95 % (con entrenador
  contra sin entrenador) y regresión con correlación de Pearson (asistencia
  contra mejora), con supuestos verificados.
- *K-means:* segmentos de socios, con k elegido por el coeficiente de silueta.

**Cómo usar el panel.**
1. *Filtros* (barra lateral): rutina, horario y antigüedad; actualizan las
   tarjetas y las secciones 1 y 2.
2. *Comparador* (sección 2): elige cómo agrupar y qué métrica comparar.
3. *Slider de k* (sección 3): cambia el número de segmentos y mira cómo varía
   la silueta. Las acciones están definidas para k = 3.
4. *Simulador* (sección 4): captura asistencia, entrenador y antigüedad de un
   socio y obtén su mejora esperada, su segmento y una acción sugerida.

**Límites.** Los datos son simulados: los resultados validan el método, no la
realidad de un gimnasio. Los resultados muestran asociaciones, no causalidad.
""")

# ---------------------------------------------------------------
# Filtros (barra lateral)
# ---------------------------------------------------------------
st.sidebar.header("Filtros")
rutinas = sorted(df["tipo_rutina"].unique())
horarios = ["Mañana", "Tarde", "Noche"]
f_rut = st.sidebar.multiselect("Tipo de rutina", rutinas, default=rutinas)
f_hor = st.sidebar.multiselect("Horario", horarios, default=horarios)
mmin, mmax = int(df["meses_inscrito"].min()), int(df["meses_inscrito"].max())
f_mes = st.sidebar.slider("Antigüedad (meses inscrito)", mmin, mmax, (mmin, mmax))
st.sidebar.caption("Los filtros actualizan las tarjetas y las gráficas de las "
                   "secciones 1 y 2.")

f = df[df["tipo_rutina"].isin(f_rut)
       & df["horario"].isin(f_hor)
       & df["meses_inscrito"].between(*f_mes)]
if len(f) < 10:
    st.warning("Hay muy pocos socios con estos filtros. Amplía la selección.")
    st.stop()

# ---------------------------------------------------------------
# Tarjetas KPI
# ---------------------------------------------------------------
mej = f["mejora_rendimiento_pct"].median()
asis = f["asistencia_semanal"].mean()
pct_ent = f["usa_entrenador"].mean() * 100
sat = f["satisfaccion"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Mejora (mediana)", f"{mej:.1f} %",
          f"{mej - META_MEJORA:+.1f} vs meta de {META_MEJORA:.0f} %")
k2.metric("Asistencia semanal (promedio)", f"{asis:.1f} días",
          f"{asis - META_ASISTENCIA:+.1f} vs meta de {META_ASISTENCIA:.0f} días")
k3.metric("Socios con entrenador", f"{pct_ent:.0f} %",
          f"{pct_ent - META_ENTRENADOR:+.0f} pts vs meta de {META_ENTRENADOR:.0f} %")
k4.metric("Satisfacción (promedio)", f"{sat:.1f} / 10",
          f"{sat - META_SATISFACCION:+.1f} vs meta de {META_SATISFACCION:.0f}")
st.caption(f"{len(f)} socios con los filtros actuales.")

# ---------------------------------------------------------------
# 1. Entrenador y asistencia
# ---------------------------------------------------------------
st.divider()
st.subheader("1. ¿Qué se asocia con una mayor mejora?")
c1, c2 = st.columns(2)

with c1:
    med = f.groupby("usa_entrenador")["mejora_rendimiento_pct"].median().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    etiquetas = ["Sin entrenador", "Con entrenador"]
    valores = med.fillna(0).to_numpy()
    barras = ax.bar(etiquetas, valores, color=[GRIS, COLOR], width=0.55)
    n_ent = f["usa_entrenador"].value_counts().reindex([0, 1]).fillna(0).astype(int)
    for b, v, ok, n_i in zip(barras, valores, med.notna(), n_ent):
        if ok:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f} %\n(n = {n_i})",
                    ha="center", fontsize=10)
    ax.set_ylabel("Mejora mediana (%)")
    ax.set_ylim(0, max(valores.max() * 1.35, 1))
    if med.notna().all():
        ax.set_title(f"Con entrenador la mejora es {med[1] - med[0]:+.1f} puntos mayor",
                     loc="left", fontsize=11)
    else:
        ax.set_title("Mejora mediana según entrenador", loc="left", fontsize=11)
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)

with c2:
    x = f["asistencia_semanal"].to_numpy()
    y = f["mejora_rendimiento_pct"].to_numpy()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.scatter(x + rng.uniform(-0.12, 0.12, len(x)), y, color=GRIS, s=18)
    if len(np.unique(x)) > 1:
        b1, b0 = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, b0 + b1 * xs, color=COLOR, lw=3)
        ax.set_title(f"Cada día más de asistencia suma {b1:.1f} puntos de mejora",
                     loc="left", fontsize=11)
    else:
        ax.set_title("Mejora según días de asistencia", loc="left", fontsize=11)
    ax.set_xlabel("Días de asistencia por semana")
    ax.set_ylabel("Mejora (%)")
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------
# 2. Comparador por grupo (dos selectores)
# ---------------------------------------------------------------
st.divider()
st.subheader("2. Compara grupos de socios")
ca, cb = st.columns([1, 3])
with ca:
    por = st.selectbox("Agrupar por", ["Tipo de rutina", "Horario", "Entrenador"])
    met = st.selectbox("Métrica (mediana)", ["Mejora de rendimiento (%)",
                                             "Asistencia semanal (días)",
                                             "Satisfacción (1 a 10)"])
col_g = {"Tipo de rutina": "tipo_rutina", "Horario": "horario",
         "Entrenador": "usa_entrenador"}[por]
col_m = {"Mejora de rendimiento (%)": "mejora_rendimiento_pct",
         "Asistencia semanal (días)": "asistencia_semanal",
         "Satisfacción (1 a 10)": "satisfaccion"}[met]

g = f.groupby(col_g)[col_m].median()
if col_g == "usa_entrenador":
    g.index = g.index.map({0: "Sin entrenador", 1: "Con entrenador"})
g = g.sort_values(ascending=False)
n_g = f.groupby(col_g)[col_m].size()
if col_g == "usa_entrenador":
    n_g.index = n_g.index.map({0: "Sin entrenador", 1: "Con entrenador"})

with cb:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    colores = [COLOR if i == 0 else GRIS for i in range(len(g))]
    barras = ax.bar(g.index.astype(str), g.to_numpy(), color=colores, width=0.5)
    for b, v, nombre in zip(barras, g.to_numpy(), g.index):
        ax.text(b.get_x() + b.get_width() / 2, v + g.max() * 0.03, f"{v:.1f}\n(n={n_g[nombre]})",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, g.max() * 1.35 if g.max() > 0 else 1)
    ax.set_title(f"{g.index[0]} lidera en {met.lower()}", loc="left", fontsize=11)
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)
st.caption("Cuidado con los grupos pequeños: una diferencia con pocos socios "
           "puede ser azar.")

# ---------------------------------------------------------------
# 3. Segmentos de socios (K-means con k ajustable)
# ---------------------------------------------------------------
st.divider()
st.subheader("3. Segmentos de socios")
s1, s2 = st.columns([1, 3])
with s1:
    k = st.slider("Número de segmentos (k)", 2, 6, 3)
    etq, sil = segmentar(k)
    st.metric("Coeficiente de silueta", f"{sil:.3f}")
    st.caption("Mide qué tan separados quedan los grupos (más alto es mejor). "
               "k = 2 y k = 3 son casi iguales; se usa k = 3 para tener "
               "acciones distintas por segmento.")

perfil = perfil_segmentos(etq)
if k == 3:
    nombre_seg = nombres3
else:
    nombre_seg = {i: f"Segmento {i + 1}" for i in perfil.index}

with s2:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rng = np.random.default_rng(1)
    for i in perfil.index:
        m = etq == i
        ax.scatter(df.loc[m, "asistencia_semanal"] + rng.uniform(-0.12, 0.12, m.sum()),
                   df.loc[m, "mejora_rendimiento_pct"], s=22,
                   color=PALETA[i % len(PALETA)], label=nombre_seg[i])
    ax.set_xlabel("Días de asistencia por semana")
    ax.set_ylabel("Mejora (%)")
    if k == 3:
        oc = [i for i, n in nombre_seg.items() if n == "Ocasionales"][0]
        pct_oc = perfil.loc[oc, "socios"] / len(df) * 100
        ax.set_title(f"El {pct_oc:.0f} % de los socios asiste poco y mejora poco",
                     loc="left", fontsize=11)
    else:
        ax.set_title("Segmentos según asistencia y mejora", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)

tabla = pd.DataFrame({
    "Segmento": [nombre_seg[i] for i in perfil.index],
    "Socios": perfil["socios"].astype(int).to_numpy(),
    "% del total": (perfil["socios"] / len(df) * 100).round(0).astype(int).to_numpy(),
    "Asistencia (días)": perfil["asistencia"].round(1).to_numpy(),
    "Satisfacción": perfil["satisfaccion"].round(1).to_numpy(),
    "Mejora (%)": perfil["mejora"].round(1).to_numpy(),
    "Meses inscrito": perfil["meses"].round(0).astype(int).to_numpy(),
    "Con entrenador (%)": (perfil["con_entrenador"] * 100).round(0).astype(int).to_numpy(),
})
if k == 3:
    tabla["Acción recomendada"] = [ACCIONES[nombre_seg[i]] for i in perfil.index]
else:
    st.info("Las acciones recomendadas están definidas para k = 3. "
            "Vuelve a k = 3 para verlas.")
st.dataframe(tabla, hide_index=True, width="stretch")

# ---------------------------------------------------------------
# 4. Simulador
# ---------------------------------------------------------------
st.divider()
st.subheader("4. Simula a un socio")
m1, m2, m3 = st.columns(3)
asis_in = m1.slider("Días de asistencia por semana", 0, 7, 3)
ent_in = m2.radio("¿Usa entrenador?", ["No", "Sí"], horizontal=True)
mes_in = m3.slider("Meses inscrito del socio", 1, 36, 6)

e = 1 if ent_in == "Sí" else 0
est = coef[0] + coef[1] * asis_in + coef[2] * e
est_sin = coef[0] + coef[1] * asis_in
est_con = coef[0] + coef[1] * asis_in + coef[2]

sd_a, sd_m = df["asistencia_semanal"].std(), df["meses_inscrito"].std()
dist = {nombres3[i]: ((asis_in - p.asistencia) / sd_a) ** 2
        + ((mes_in - p.meses) / sd_m) ** 2 for i, p in perfil3.iterrows()}
seg_sim = min(dist, key=dist.get)

r1, r2c, r3 = st.columns(3)
r1.metric("Mejora esperada en 12 semanas", f"{est:.1f} %")
r2c.metric("Sin entrenador / con entrenador", f"{est_sin:.1f} % / {est_con:.1f} %")
r3.markdown("Segmento al que más se parece")
r3.subheader(seg_sim)
st.write(f"**Acción sugerida:** {ACCIONES[seg_sim]}")
st.caption(f"Estimación de un modelo de regresión con asistencia y entrenador "
           f"(R² ajustado = {r2_aj:.2f}). Muestra una asociación, no una garantía.")

# ---------------------------------------------------------------
# 5. Conclusión y recomendación
# ---------------------------------------------------------------
st.divider()
st.subheader("5. Conclusión y recomendación")
mej_g = df["mejora_rendimiento_pct"].median()
pct_g = df["usa_entrenador"].mean() * 100
oc_idx = [i for i, n in nombres3.items() if n == "Ocasionales"][0]
n_oc = int(perfil3.loc[oc_idx, "socios"])

st.markdown(f"""
1. **Resultado principal.** Los socios con entrenador mejoran en promedio
   **{dif_global:.1f} puntos porcentuales más** que los que no lo usan
   (p = {p_global:.1e}).
2. **Comparación con la meta.** La mejora mediana del gimnasio es
   {mej_g:.1f} %, frente a una meta de {META_MEJORA:.0f} %, y solo
   {pct_g:.0f} % de los socios usa entrenador (meta: {META_ENTRENADOR:.0f} %).
3. **Interpretación.** El entrenador y la asistencia se asocian con mejores
   resultados. {n_oc} socios ({n_oc / len(df) * 100:.0f} %) forman el grupo de
   ocasionales, que asiste poco y mejora poco.
4. **Propuesta.** Un piloto de 8 semanas: ofrecer sesiones con entrenador a un
   grupo de socios ocasionales y medir su asistencia y su mejora contra otro
   grupo similar sin entrenador.
5. **Decisión solicitada.** Aprobar el piloto y destinar horas de entrenador
   para ejecutarlo.
""")

q1, q2, q3 = st.columns(3)
with q1:
    st.markdown("**Lo que sabemos**")
    st.write("Con entrenador se asocia una mejora mayor y más asistencia, y los "
             "efectos se mantienen con errores robustos y sin valores extremos.")
with q2:
    st.markdown("**Lo que aún no sabemos**")
    st.write("Si el entrenador causa la mejora o si ya eran socios más "
             "motivados. Los datos son simulados y los residuos del modelo no "
             "son normales.")
with q3:
    st.markdown("**Cómo lo sabremos**")
    st.write("Con el piloto: asignar entrenador a un grupo, comparar contra "
             "otro grupo y medir de nuevo a las 8 semanas.")