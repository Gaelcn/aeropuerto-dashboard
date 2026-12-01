import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Aeropuerto: retrasos de vuelos", layout="wide")

# ---------------------------------------------------------------
# Constantes de diseño
# ---------------------------------------------------------------
COLOR = "#B45309"          # único color fuerte: lo que importa
GRIS = "#B8BEC4"           # contexto
PALETA = ["#B45309", "#0F766E", "#6D28D9", "#BE123C", "#1D4ED8", "#65A30D"]

# Metas de referencia (supuestos del proyecto, no cifras oficiales)
META_RETRASO = 15.0        # minutos de retraso (mediana)
META_PUNTUALES = 85.0      # % de vuelos con retraso de 30 min o menos
META_REFUERZO = 50.0       # % de vuelos atendidos con personal extra en tierra
META_SATISFACCION = 8.0    # escala de 1 a 10

ACCIONES = {
    "Tormentas críticas": (
        "Activar un protocolo de contingencia por lluvia nocturna: avisos "
        "anticipados, reasignación de puertas y personal extra en tierra."),
    "Llenos y lentos": (
        "Reforzar el personal en tierra en estos vuelos y abrir el abordaje por "
        "zonas para reducir los minutos de abordaje."),
    "Ligeros y puntuales": (
        "Mantener el proceso actual y usar estos vuelos como referencia de "
        "buenas prácticas."),
}


# ---------------------------------------------------------------
# Datos y cálculos
# ---------------------------------------------------------------
@st.cache_data
def cargar():
    return pd.read_csv(Path(__file__).parent / "vuelos_limpios.csv")


df = cargar()
VARS = ["retraso_min", "pasajeros", "minutos_abordaje", "satisfaccion"]


@st.cache_data
def segmentar(k):
    """K-means sobre las variables estandarizadas (z-score)."""
    Z = ((df[VARS] - df[VARS].mean()) / df[VARS].std()).to_numpy()
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    return km.labels_, float(silhouette_score(Z, km.labels_))


def perfil_segmentos(etiquetas):
    d = df.assign(seg=etiquetas)
    return d.groupby("seg").agg(
        vuelos=("id_vuelo", "count"),
        retraso=("retraso_min", "mean"),
        pasajeros=("pasajeros", "mean"),
        abordaje=("minutos_abordaje", "mean"),
        satisfaccion=("satisfaccion", "mean"),
        con_refuerzo=("refuerzo_en_tierra", "mean"),
    )


def nombrar_k3(p):
    """Pone nombre a cada segmento según su perfil (no según su número)."""
    tormentas = p["retraso"].idxmax()
    resto = p.drop(tormentas)
    llenos = resto["pasajeros"].idxmax()
    ligeros = [i for i in resto.index if i != llenos][0]
    return {tormentas: "Tormentas críticas",
            llenos: "Llenos y lentos",
            ligeros: "Ligeros y puntuales"}


def limpiar(ax):
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    ax.tick_params(length=0)


etq3, sil3 = segmentar(3)
perfil3 = perfil_segmentos(etq3)
nombres3 = nombrar_k3(perfil3)

# Modelo del simulador: retraso ~ pasajeros + refuerzo + lluvia + franja
A = np.column_stack([
    np.ones(len(df)), df["pasajeros"], df["refuerzo_en_tierra"], df["llueve"],
    (df["franja"] == "Tarde").astype(int), (df["franja"] == "Noche").astype(int)])
coef, *_ = np.linalg.lstsq(A, df["retraso_min"].to_numpy(), rcond=None)
pred = A @ coef
ss_res = float(((df["retraso_min"] - pred) ** 2).sum())
ss_tot = float(((df["retraso_min"] - df["retraso_min"].mean()) ** 2).sum())
r2 = 1 - ss_res / ss_tot
r2_aj = 1 - (1 - r2) * (len(df) - 1) / (len(df) - A.shape[1])

con = df.loc[df["refuerzo_en_tierra"] == 1, "retraso_min"]
sin = df.loc[df["refuerzo_en_tierra"] == 0, "retraso_min"]
dif_global = sin.mean() - con.mean()
p_global = stats.ttest_ind(sin, con, equal_var=True, alternative="greater").pvalue

# ---------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------
st.title("Los vuelos con personal extra en tierra se retrasan menos: ahí conviene reforzar")
st.caption(
    "Panel para el gerente de operaciones de un aeropuerto regional. "
    "**Datos simulados con fines académicos**: los resultados muestran el método, "
    "no la realidad de un aeropuerto. Las metas son supuestos del proyecto."
)

with st.expander("Sobre este proyecto (clic para leer)"):
    st.markdown(f"""
**Situación.** Un aeropuerto regional tiene vuelos que salen con retraso, pero no
sabe qué factores pesan más ni dónde conviene reforzar la operación.

**Pregunta de decisión.** ¿Qué factores explican los retrasos y dónde conviene
reforzar primero (personal en tierra, franjas horarias o aerolíneas)?

**Datos.** {len(df)} vuelos **simulados** con semilla fija (reproducibles), sin
datos personales. Se generaron con faltantes y errores de captura a propósito, y
se limpiaron con imputación por mediana, capping de errores extremos y
estandarización z-score. Los retrasos grandes por tormenta son reales y se
conservaron.

**Análisis.**
- *Estadística descriptiva:* medidas, histogramas, diagramas de caja y regla de
  Tukey (IQR) para distinguir errores de datos reales.
- *Inferencia:* prueba t con intervalo de confianza al 95 % (con personal extra
  contra sin personal extra) y regresión con correlación de Pearson (pasajeros
  contra retraso), con supuestos verificados.
- *K-means:* segmentos de vuelos, con k elegido por el coeficiente de silueta.

**Cómo usar el panel.**
1. *Filtros* (barra lateral): aerolínea, franja horaria y número de pasajeros;
   actualizan las tarjetas y las secciones 1 y 2.
2. *Comparador* (sección 2): elige cómo agrupar y qué métrica comparar.
3. *Slider de k* (sección 3): cambia el número de segmentos y mira cómo varía la
   silueta. Las acciones están definidas para k = 3.
4. *Simulador* (sección 4): captura las condiciones de un vuelo y obtén su
   retraso esperado, con y sin personal extra.

**Ética y privacidad.** No se usan datos de personas reales. Los nombres y
códigos se enmascaran, no se muestran grupos con menos de 5 vuelos y las
transformaciones quedan registradas en una bitácora (ver la sección 6).

**Límites.** Los datos son simulados: los resultados validan el método, no la
realidad de un aeropuerto. Los resultados muestran asociaciones, no causalidad.
""")

# ---------------------------------------------------------------
# Filtros (barra lateral)
# ---------------------------------------------------------------
st.sidebar.header("Filtros")
aerolineas = sorted(df["aerolinea"].unique())
franjas = ["Mañana", "Tarde", "Noche"]
f_aer = st.sidebar.multiselect("Aerolínea", aerolineas, default=aerolineas)
f_fra = st.sidebar.multiselect("Franja horaria", franjas, default=franjas)
pmin, pmax = int(df["pasajeros"].min()), int(df["pasajeros"].max())
f_pas = st.sidebar.slider("Pasajeros por vuelo", pmin, pmax, (pmin, pmax))
st.sidebar.caption("Los filtros actualizan las tarjetas y las gráficas de las "
                   "secciones 1 y 2.")

f = df[df["aerolinea"].isin(f_aer)
       & df["franja"].isin(f_fra)
       & df["pasajeros"].between(*f_pas)]
if len(f) < 10:
    st.warning("Hay muy pocos vuelos con estos filtros. Amplía la selección.")
    st.stop()

# ---------------------------------------------------------------
# Tarjetas KPI
# ---------------------------------------------------------------
ret = f["retraso_min"].median()
punt = (f["retraso_min"] <= 30).mean() * 100
pct_ref = f["refuerzo_en_tierra"].mean() * 100
sat = f["satisfaccion"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Retraso (mediana)", f"{ret:.0f} min",
          f"{ret - META_RETRASO:+.0f} min vs meta de {META_RETRASO:.0f}",
          delta_color="inverse")
k2.metric("Vuelos con retraso ≤ 30 min", f"{punt:.0f} %",
          f"{punt - META_PUNTUALES:+.0f} pts vs meta de {META_PUNTUALES:.0f} %")
k3.metric("Vuelos con personal extra", f"{pct_ref:.0f} %",
          f"{pct_ref - META_REFUERZO:+.0f} pts vs meta de {META_REFUERZO:.0f} %")
k4.metric("Satisfacción (promedio)", f"{sat:.1f} / 10",
          f"{sat - META_SATISFACCION:+.1f} vs meta de {META_SATISFACCION:.0f}")
st.caption(f"{len(f)} vuelos con los filtros actuales.")

# ---------------------------------------------------------------
# 1. Personal extra y pasajeros
# ---------------------------------------------------------------
st.divider()
st.subheader("1. ¿Qué se asocia con menos retraso?")
c1, c2 = st.columns(2)

with c1:
    med = f.groupby("refuerzo_en_tierra")["retraso_min"].median().reindex([0, 1])
    n_ref = f["refuerzo_en_tierra"].value_counts().reindex([0, 1]).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    etiquetas = ["Sin personal extra", "Con personal extra"]
    valores = med.fillna(0).to_numpy()
    barras = ax.bar(etiquetas, valores, color=[GRIS, COLOR], width=0.55)
    for b, v, ok, n_i in zip(barras, valores, med.notna(), n_ref):
        if ok:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.0f} min\n(n = {n_i})",
                    ha="center", fontsize=10)
    ax.set_ylabel("Retraso mediano (min)")
    ax.set_ylim(0, max(valores.max() * 1.35, 1))
    if med.notna().all():
        ax.set_title(f"Con personal extra el retraso es {med[0] - med[1]:.0f} min menor",
                     loc="left", fontsize=11)
    else:
        ax.set_title("Retraso mediano según personal extra", loc="left", fontsize=11)
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)

with c2:
    x = f["pasajeros"].to_numpy()
    y = f["retraso_min"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.scatter(x, y, color=GRIS, s=18)
    if len(np.unique(x)) > 1:
        b1, b0 = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, b0 + b1 * xs, color=COLOR, lw=3)
        ax.set_title(f"Cada 10 pasajeros más suman {b1 * 10:.1f} min de retraso",
                     loc="left", fontsize=11)
    else:
        ax.set_title("Retraso según pasajeros", loc="left", fontsize=11)
    ax.set_xlabel("Pasajeros por vuelo")
    ax.set_ylabel("Retraso (min)")
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------
# 2. Comparador por grupo (dos selectores)
# ---------------------------------------------------------------
st.divider()
st.subheader("2. Compara grupos de vuelos")
ca, cb = st.columns([1, 3])
with ca:
    por = st.selectbox("Agrupar por", ["Franja horaria", "Aerolínea", "Tipo de día",
                                       "Lluvia", "Tipo de vuelo", "Personal extra"])
    met = st.selectbox("Métrica (mediana)", ["Retraso (min)", "Minutos de abordaje",
                                             "Satisfacción (1 a 10)"])
col_g = {"Franja horaria": "franja", "Aerolínea": "aerolinea", "Tipo de día": "tipo_dia",
         "Lluvia": "llueve", "Tipo de vuelo": "tipo_vuelo",
         "Personal extra": "refuerzo_en_tierra"}[por]
col_m = {"Retraso (min)": "retraso_min", "Minutos de abordaje": "minutos_abordaje",
         "Satisfacción (1 a 10)": "satisfaccion"}[met]

g = f.groupby(col_g)[col_m].median()
n_g = f.groupby(col_g)[col_m].size()
if col_g == "llueve":
    mapa = {0: "Sin lluvia", 1: "Con lluvia"}
    g.index = g.index.map(mapa)
    n_g.index = n_g.index.map(mapa)
elif col_g == "refuerzo_en_tierra":
    mapa = {0: "Sin personal extra", 1: "Con personal extra"}
    g.index = g.index.map(mapa)
    n_g.index = n_g.index.map(mapa)
# Privacidad: no se muestran grupos con menos de 5 vuelos (supresión de grupos pequeños)
MIN_GRUPO = 5
ocultos = [i for i in g.index if n_g[i] < MIN_GRUPO]
g = g.drop(index=ocultos).sort_values(ascending=False)

with cb:
    if g.empty:
        st.info("Ningún grupo tiene al menos 5 vuelos con estos filtros.")
    else:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        colores = [COLOR if i == 0 else GRIS for i in range(len(g))]
        barras = ax.bar(g.index.astype(str), g.to_numpy(), color=colores, width=0.5)
        for b, v, nombre in zip(barras, g.to_numpy(), g.index):
            ax.text(b.get_x() + b.get_width() / 2, v + g.max() * 0.03,
                    f"{v:.1f}\n(n={n_g[nombre]})", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, g.max() * 1.35 if g.max() > 0 else 1)
        ax.set_title(f"{g.index[0]} tiene el valor más alto en {met.lower()}",
                     loc="left", fontsize=11)
        limpiar(ax)
        st.pyplot(fig)
        plt.close(fig)
msg = ("Cuidado con los grupos pequeños: una diferencia con pocos vuelos puede ser azar.")
if ocultos:
    msg += (f" Se ocultaron {len(ocultos)} grupo(s) con menos de {MIN_GRUPO} vuelos "
            "por privacidad y por poca confiabilidad.")
st.caption(msg)

# ---------------------------------------------------------------
# 3. Segmentos de vuelos (K-means con k ajustable)
# ---------------------------------------------------------------
st.divider()
st.subheader("3. Segmentos de vuelos")
s1, s2 = st.columns([1, 3])
with s1:
    k = st.slider("Número de segmentos (k)", 2, 6, 3)
    etq, sil = segmentar(k)
    st.metric("Coeficiente de silueta", f"{sil:.3f}")
    st.caption("Mide qué tan separados quedan los grupos (más alto es mejor). "
               "Con k = 3 la silueta es la más alta, y además da tres perfiles "
               "con acciones distintas.")

perfil = perfil_segmentos(etq)
if k == 3:
    nombre_seg = nombres3
else:
    nombre_seg = {i: f"Segmento {i + 1}" for i in perfil.index}

with s2:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i in perfil.index:
        m = etq == i
        ax.scatter(df.loc[m, "pasajeros"], df.loc[m, "retraso_min"], s=22,
                   color=PALETA[i % len(PALETA)], label=nombre_seg[i])
    ax.set_xlabel("Pasajeros por vuelo")
    ax.set_ylabel("Retraso (min)")
    if k == 3:
        ll = [i for i, n in nombre_seg.items() if n == "Llenos y lentos"][0]
        pct_ll = perfil.loc[ll, "vuelos"] / len(df) * 100
        ax.set_title(f"El {pct_ll:.0f} % de los vuelos va lleno y sale con retraso",
                     loc="left", fontsize=11)
    else:
        ax.set_title("Segmentos según pasajeros y retraso", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    limpiar(ax)
    st.pyplot(fig)
    plt.close(fig)

tabla = pd.DataFrame({
    "Segmento": [nombre_seg[i] for i in perfil.index],
    "Vuelos": perfil["vuelos"].astype(int).to_numpy(),
    "% del total": (perfil["vuelos"] / len(df) * 100).round(0).astype(int).to_numpy(),
    "Retraso (min)": perfil["retraso"].round(0).astype(int).to_numpy(),
    "Pasajeros": perfil["pasajeros"].round(0).astype(int).to_numpy(),
    "Abordaje (min)": perfil["abordaje"].round(0).astype(int).to_numpy(),
    "Satisfacción": perfil["satisfaccion"].round(1).to_numpy(),
    "Con personal extra (%)": (perfil["con_refuerzo"] * 100).round(0).astype(int).to_numpy(),
})
st.dataframe(tabla, hide_index=True, width="stretch")

if k == 3:
    st.markdown("**Acción recomendada por segmento**")
    for i in perfil.index:
        st.markdown(f"- **{nombre_seg[i]}:** {ACCIONES[nombre_seg[i]]}")
else:
    st.info("Las acciones recomendadas están definidas para k = 3. "
            "Vuelve a k = 3 para verlas.")

# ---------------------------------------------------------------
# 4. Simulador
# ---------------------------------------------------------------
st.divider()
st.subheader("4. Simula un vuelo")
m1, m2, m3, m4 = st.columns(4)
pas_in = m1.slider("Pasajeros", pmin, pmax, 110)
fra_in = m2.selectbox("Franja horaria", franjas, index=1, key="fra_sim")
llu_in = m3.radio("¿Llueve?", ["No", "Sí"], horizontal=True)
ref_in = m4.radio("¿Personal extra?", ["No", "Sí"], horizontal=True)


def estimar(pasajeros, franja, lluvia, refuerzo):
    x = np.array([1, pasajeros, refuerzo, lluvia,
                  1 if franja == "Tarde" else 0, 1 if franja == "Noche" else 0])
    return float(coef @ x)


lluvia = 1 if llu_in == "Sí" else 0
est_sin = estimar(pas_in, fra_in, lluvia, 0)
est_con = estimar(pas_in, fra_in, lluvia, 1)
est = est_con if ref_in == "Sí" else est_sin

umbral = (perfil3.loc[[i for i, n in nombres3.items() if n == "Ligeros y puntuales"][0], "pasajeros"]
          + perfil3.loc[[i for i, n in nombres3.items() if n == "Llenos y lentos"][0], "pasajeros"]) / 2
if lluvia == 1 and fra_in == "Noche":
    seg_sim = "Tormentas críticas"
elif pas_in >= umbral:
    seg_sim = "Llenos y lentos"
else:
    seg_sim = "Ligeros y puntuales"

r1, r2c, r3 = st.columns(3)
r1.metric("Retraso esperado", f"{est:.0f} min")
r2c.metric("Sin personal extra / con personal extra", f"{est_sin:.0f} / {est_con:.0f} min")
r3.markdown("Perfil al que más se parece")
r3.subheader(seg_sim)
st.write(f"**Acción sugerida:** {ACCIONES[seg_sim]}")
st.caption(f"Estimación de un modelo de regresión con pasajeros, personal extra, "
           f"lluvia y franja (R² ajustado = {r2_aj:.2f}). Muestra una asociación, "
           f"no una garantía.")

# ---------------------------------------------------------------
# 5. Conclusión y recomendación
# ---------------------------------------------------------------
st.divider()
st.subheader("5. Conclusión y recomendación")
ret_g = df["retraso_min"].median()
pct_g = df["refuerzo_en_tierra"].mean() * 100
ll_idx = [i for i, n in nombres3.items() if n == "Llenos y lentos"][0]
n_ll = int(perfil3.loc[ll_idx, "vuelos"])

st.markdown(f"""
1. **Resultado principal.** Los vuelos atendidos con personal extra en tierra se
   retrasan en promedio **{dif_global:.1f} minutos menos** que los demás
   (p = {p_global:.1e}).
2. **Comparación con la meta.** El retraso mediano del aeropuerto es
   {ret_g:.0f} min, frente a una meta de {META_RETRASO:.0f} min, y solo
   {pct_g:.0f} % de los vuelos cuenta con personal extra (meta: {META_REFUERZO:.0f} %).
3. **Interpretación.** El personal extra, la lluvia, la franja nocturna y la
   cantidad de pasajeros se asocian con el retraso. {n_ll} vuelos
   ({n_ll / len(df) * 100:.0f} %) forman el grupo de vuelos llenos y lentos.
4. **Propuesta.** Un piloto de 8 semanas: asignar personal extra a un grupo de
   vuelos llenos y nocturnos, y medir su retraso contra otro grupo similar sin
   refuerzo.
5. **Decisión solicitada.** Aprobar el piloto y destinar horas de personal en
   tierra para ejecutarlo.
""")

q1, q2, q3 = st.columns(3)
with q1:
    st.markdown("**Lo que sabemos**")
    st.write("Con personal extra en tierra se asocia un retraso menor, y la "
             "relación se mantiene al controlar por lluvia y pasajeros.")
with q2:
    st.markdown("**Lo que aún no sabemos**")
    st.write("Si el personal extra causa la mejora o si se asignó a vuelos más "
             "fáciles. Los datos son simulados y los residuos del modelo no son "
             "normales.")
with q3:
    st.markdown("**Cómo lo sabremos**")
    st.write("Con el piloto: asignar personal extra a un grupo, comparar contra "
             "otro grupo y medir de nuevo a las 8 semanas.")

# ---------------------------------------------------------------
# 6. Privacidad y ética de los datos
# ---------------------------------------------------------------
st.divider()
st.subheader("6. Privacidad y ética de los datos")
st.write("Así se protegen los datos en este proyecto. Los nombres de ejemplo son "
         "ficticios y, aun así, se muestran enmascarados.")

muestra = df[["codigo_vuelo_mask", "jefe_de_turno_mask", "id_turno",
              "aerolinea", "franja", "retraso_min"]].head(8).rename(columns={
    "codigo_vuelo_mask": "Código de vuelo", "jefe_de_turno_mask": "Jefe de turno",
    "id_turno": "Seudónimo", "aerolinea": "Aerolínea", "franja": "Franja",
    "retraso_min": "Retraso (min)"})
st.dataframe(muestra, hide_index=True, width="stretch")

etica = pd.DataFrame({
    "Unidad": ["U1 Situación y datos", "U2 Descriptiva", "U3 Limpieza",
               "U4 Inferencia", "U5 K-means", "U6 Dashboard"],
    "Medida ética aplicada": [
        "Datos simulados, sin personas reales; se clasifican las variables por "
        "sensibilidad y se declara el propósito académico.",
        "Se ocultan los grupos con menos de 5 vuelos para evitar identificar casos "
        "y conclusiones poco confiables.",
        "Nombres y códigos enmascarados, seudónimo en lugar del nombre, bitácora de "
        "cada cambio, y no se borran los valores reales extremos.",
        "Se reportan supuestos que fallan, tamaño del efecto y límites; no se "
        "presenta una asociación como causa.",
        "Los segmentos describen vuelos, no personas; no se usan variables "
        "sensibles y toda decisión pasa por revisión humana.",
        "Solo se muestran agregados y datos enmascarados; aviso de datos "
        "simulados; sin descarga de datos crudos."],
})
st.dataframe(etica, hide_index=True, width="stretch")
st.caption("En un caso real, el archivo con nombres se guardaría en privado y solo "
           "el archivo anonimizado se publicaría con la app.")
