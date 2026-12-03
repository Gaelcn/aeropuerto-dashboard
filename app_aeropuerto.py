import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Aeropuerto: análisis de retrasos", page_icon="✈️",
                   layout="wide")

# ---------------------------------------------------------------
# Constantes de diseño
# ---------------------------------------------------------------
COLOR = "#B45309"          # único color fuerte: lo que importa
GRIS = "#B8BEC4"           # contexto
TEAL = "#0F766E"           # 50 % central de los datos
PALETA = ["#B45309", "#0F766E", "#6D28D9", "#BE123C", "#1D4ED8", "#65A30D"]
MIN_GRUPO = 5              # privacidad: no se muestran grupos con menos vuelos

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
# Datos y funciones de apoyo
# ---------------------------------------------------------------
@st.cache_data
def cargar():
    return pd.read_csv(Path(__file__).parent / "vuelos_limpios.csv")


df = cargar()
if "minutos_abordaje_original" not in df.columns:
    st.error("Falta actualizar el archivo vuelos_limpios.csv en el repositorio "
             "(debe incluir las columnas de valores originales).")
    st.stop()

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


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def txt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def tukey(serie):
    s = serie.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    li, ls = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return q1, q3, iqr, li, ls, int(((s < li) | (s > ls)).sum())


def caja(ax, x, titulo):
    estilo = dict(patch_artist=True,
                  boxprops=dict(facecolor="#6FB3AB", color="#374151"),
                  medianprops=dict(color="black"),
                  flierprops=dict(marker="o", markerfacecolor=COLOR, markeredgecolor=COLOR))
    try:
        ax.boxplot(x.dropna(), orientation="horizontal", **estilo)   # matplotlib >= 3.10
    except TypeError:
        ax.boxplot(x.dropna(), vert=False, **estilo)                 # versiones anteriores
    ax.set_yticks([])
    ax.set_title(titulo, loc="left", fontsize=10)
    limpiar(ax)


def histo_tukey(ax, serie, titulo, ancho, zoom=False):
    """Histograma cuyas barras se colorean según su zona respecto a Tukey."""
    s = serie.dropna()
    q1, q3, iqr, li, ls, n_out = tukey(s)
    bordes = np.arange(np.floor(s.min() / ancho) * ancho, s.max() + 2 * ancho, ancho)
    cuentas, bordes = np.histogram(s, bins=bordes)
    colores = []
    for izq, der in zip(bordes[:-1], bordes[1:]):
        if der <= li or izq >= ls:
            colores.append(COLOR)            # atípicos
        elif der > q1 and izq < q3:
            colores.append(TEAL)             # toca el 50 % central
        else:
            colores.append(GRIS)             # resto dentro de los límites
    ax.bar(bordes[:-1], cuentas, width=ancho * 0.92, align="edge", color=colores)
    ax.axvline(s.median(), color="black", ls="--", lw=1.2)
    if zoom:   # se amplía la zona normal; los atípicos lejanos se anotan aparte
        tope_x = ls + 4 * ancho
        fuera = s[s > tope_x]
        ax.set_xlim(s.min() - ancho, tope_x)
        if len(fuera):
            ax.text(0.98, 0.30, f"→ {len(fuera)} atípicos entre {fuera.min():.0f} y "
                    f"{fuera.max():.0f}\n(fuera de esta vista; ver la caja)",
                    transform=ax.transAxes, ha="right", va="top", color=COLOR, fontsize=8)
    ax.set_title(titulo, loc="left", fontsize=10)
    ax.legend(handles=[Patch(color=TEAL, label="50 % central (entre Q1 y Q3)"),
                       Patch(color=GRIS, label="Resto dentro de los límites"),
                       Patch(color=COLOR, label="Atípicos (fuera de los límites)"),
                       Line2D([0], [0], color="black", ls="--", label="Mediana")],
              frameon=False, fontsize=8, loc="upper right")
    ax.set_ylabel("Vuelos")
    limpiar(ax)


# Segmentación base (k = 3)
etq3, sil3 = segmentar(3)
perfil3 = perfil_segmentos(etq3)
nombres3 = nombrar_k3(perfil3)

# Modelo múltiple (para el simulador): retraso ~ pasajeros + refuerzo + lluvia + franja
A = np.column_stack([
    np.ones(len(df)), df["pasajeros"], df["refuerzo_en_tierra"], df["llueve"],
    (df["franja"] == "Tarde").astype(int), (df["franja"] == "Noche").astype(int)])
coef, *_ = np.linalg.lstsq(A, df["retraso_min"].to_numpy(), rcond=None)
pred = A @ coef
ss_res = float(((df["retraso_min"] - pred) ** 2).sum())
ss_tot = float(((df["retraso_min"] - df["retraso_min"].mean()) ** 2).sum())
r2m = 1 - ss_res / ss_tot
r2_aj = 1 - (1 - r2m) * (len(df) - 1) / (len(df) - A.shape[1])

# Pruebas estadísticas globales (U4)
sin = df.loc[df["refuerzo_en_tierra"] == 0, "retraso_min"]
con = df.loc[df["refuerzo_en_tierra"] == 1, "retraso_min"]
lev_p = stats.levene(sin, con).pvalue
iguales = lev_p > 0.05
res_t = stats.ttest_ind(sin, con, equal_var=iguales, alternative="greater")
res_t2 = stats.ttest_ind(sin, con, equal_var=iguales)
ci_t = res_t2.confidence_interval(0.95)
dif_global = sin.mean() - con.mean()
p_global = res_t.pvalue
n1, n2 = len(sin), len(con)
sp = np.sqrt(((n1 - 1) * sin.var(ddof=1) + (n2 - 1) * con.var(ddof=1)) / (n1 + n2 - 2))
d_cohen = dif_global / sp
mw_p = stats.mannwhitneyu(sin, con, alternative="greater").pvalue
sh_sin, sh_con = stats.shapiro(sin).pvalue, stats.shapiro(con).pvalue

reg = stats.linregress(df["pasajeros"], df["retraso_min"])
t_crit = stats.t.ppf(0.975, len(df) - 2)
ic_pend = (reg.slope - t_crit * reg.stderr, reg.slope + t_crit * reg.stderr)
resid = df["retraso_min"] - (reg.intercept + reg.slope * df["pasajeros"])
sh_res = stats.shapiro(resid).pvalue

# ---------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------
st.title("✈️ Aeropuerto regional: panel de análisis de retrasos")
st.caption(
    "Aplicación web para explorar qué factores retrasan los vuelos y dónde conviene "
    "reforzar la operación · Análisis y Exploración de Datos (INC-2505) · "
    "**Datos simulados con fines académicos**")
st.caption("Cada pestaña corresponde a una unidad del curso. Los filtros de la barra "
           "lateral actúan sobre la pestaña U2.")

# ---------------------------------------------------------------
# Filtros (barra lateral)
# ---------------------------------------------------------------
st.sidebar.header("Filtros (U2)")
aerolineas = sorted(df["aerolinea"].unique())
franjas = ["Mañana", "Tarde", "Noche"]
f_aer = st.sidebar.multiselect("Aerolínea", aerolineas, default=aerolineas)
f_fra = st.sidebar.multiselect("Franja horaria", franjas, default=franjas)
pmin, pmax = int(df["pasajeros"].min()), int(df["pasajeros"].max())
f_pas = st.sidebar.slider("Pasajeros por vuelo", pmin, pmax, (pmin, pmax))
st.sidebar.caption("Actualizan las tarjetas y las gráficas de la pestaña U2.")

f = df[df["aerolinea"].isin(f_aer)
       & df["franja"].isin(f_fra)
       & df["pasajeros"].between(*f_pas)]

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "U1 · Situación y ética", "U2 · Estadística descriptiva", "U3 · Limpieza",
    "U4 · Inferencia", "U5 · Segmentos", "U6 · Conclusión y simulador"])

# ===============================================================
# U1. Situación, datos y ética
# ===============================================================
with tab1:
    st.header("Situación y datos")
    st.markdown(
        "Un aeropuerto regional tiene vuelos que salen con retraso, pero no sabe "
        "qué factores pesan más ni dónde conviene reforzar la operación.")
    st.info("**Pregunta de decisión:** ¿qué factores explican los retrasos y dónde "
            "conviene reforzar primero (personal en tierra, franjas horarias o "
            "aerolíneas)?")
    st.markdown(
        f"**Fuente.** {len(df)} vuelos **simulados** por el autor, con semilla fija "
        "(reproducibles). Reproducen la estructura de un aeropuerto: distintas "
        "aerolíneas, franjas, clima y carga de pasajeros, con y sin personal extra "
        "en tierra. Por eso sirven para medir qué se asocia con el retraso sin "
        "exponer a nadie. Se incluyeron faltantes y errores de captura a propósito "
        "para practicar la limpieza.")

    st.subheader("Variables y tipos de dato")
    diccionario = pd.DataFrame({
        "Variable": ["codigo_vuelo", "jefe_de_turno", "aerolinea", "franja",
                     "tipo_dia", "tipo_vuelo", "llueve", "refuerzo_en_tierra",
                     "pasajeros", "minutos_abordaje", "satisfaccion", "retraso_min"],
        "Qué mide": ["Identificador del vuelo", "Persona responsable del turno",
                     "Aerolínea (A a D)", "Mañana, tarde o noche",
                     "Entre semana o fin de semana", "Nacional o internacional",
                     "Si hubo lluvia", "Si se atendió con personal extra en tierra",
                     "Pasajeros a bordo", "Tiempo de abordaje", "Satisfacción (1 a 10)",
                     "Minutos de retraso en la salida"],
        "Tipo": ["Identificador", "Identificador (texto)", "Categórica nominal",
                 "Categórica", "Categórica", "Categórica", "Binaria", "Binaria",
                 "Numérica discreta", "Numérica continua", "Ordinal",
                 "Numérica continua"],
        "Dato personal": ["Sí (se enmascara)", "Sí (se enmascara y se seudonimiza)",
                          "No", "No", "No", "No", "No", "No", "No", "No", "No", "No"],
    })
    st.dataframe(diccionario, hide_index=True, width="stretch")

    st.header("Protocolo ético")
    st.markdown("""
- **Minimización:** solo se usan las variables necesarias para la pregunta.
- **Enmascaramiento:** los nombres y códigos se muestran con asteriscos.
- **Seudonimia:** el nombre se reemplaza por un código que no se puede revertir fácilmente.
- **Grupos pequeños:** no se muestran resultados de grupos con menos de 5 vuelos.
- **Trazabilidad:** cada transformación de la limpieza queda registrada (pestaña U3).
- **Uso responsable:** el análisis es del proceso, no de las personas: no sirve para
  evaluar a un jefe de turno, y las decisiones pasan por revisión humana.
- **Transparencia:** se declara que los datos son simulados y que los resultados
  validan el método, no la realidad.
""")

    st.subheader("Así se ven los datos personales en la aplicación")
    muestra = df[["codigo_vuelo_mask", "jefe_de_turno_mask", "id_turno",
                  "aerolinea", "franja", "retraso_min"]].head(8).rename(columns={
        "codigo_vuelo_mask": "Código de vuelo", "jefe_de_turno_mask": "Jefe de turno",
        "id_turno": "Seudónimo", "aerolinea": "Aerolínea", "franja": "Franja",
        "retraso_min": "Retraso (min)"})
    st.dataframe(muestra, hide_index=True, width="stretch")
    st.caption("Los nombres de ejemplo son ficticios y, aun así, se tratan como si "
               "fueran reales. En un caso real, el archivo con nombres se guardaría "
               "en privado y solo el anonimizado se publicaría.")

    st.subheader("Medidas éticas por unidad")
    etica = pd.DataFrame({
        "Unidad": ["U1 Situación y datos", "U2 Descriptiva", "U3 Limpieza",
                   "U4 Inferencia", "U5 K-means", "U6 Dashboard"],
        "Medida ética aplicada": [
            "Datos simulados, sin personas reales; variables clasificadas por "
            "sensibilidad y propósito académico declarado.",
            "Se ocultan los grupos con menos de 5 vuelos para evitar identificar "
            "casos y conclusiones poco confiables.",
            "Nombres y códigos enmascarados, seudónimo, bitácora de cada cambio y "
            "los valores reales extremos no se borran.",
            "Se reportan supuestos que fallan, tamaño del efecto y límites; no se "
            "presenta una asociación como causa.",
            "Los segmentos describen vuelos, no personas; sin variables sensibles; "
            "toda decisión pasa por revisión humana.",
            "Solo agregados y datos enmascarados; aviso de datos simulados; sin "
            "descarga de datos crudos."],
    })
    st.dataframe(etica, hide_index=True, width="stretch")

# ===============================================================
# U2. Estadística descriptiva
# ===============================================================
with tab2:
    st.header("Estadística descriptiva")
    if len(f) < 10:
        st.warning("Hay muy pocos vuelos con estos filtros. Amplía la selección.")
    else:
        # --- Indicadores clave ---
        ret = f["retraso_min"].median()
        punt = (f["retraso_min"] <= 30).mean() * 100
        pct_ref = f["refuerzo_en_tierra"].mean() * 100
        sat = f["satisfaccion"].mean()

        st.subheader("Indicadores clave")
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
        st.caption(f"{len(f)} vuelos con los filtros actuales. Las metas son "
                   "supuestos del proyecto.")

        # --- Medidas y Tukey (datos originales, antes de limpiar) ---
        st.subheader("Medidas descriptivas y regla de Tukey (datos originales)")
        cols_d = {"Pasajeros": f["pasajeros"],
                  "Minutos de abordaje": f["minutos_abordaje_original"],
                  "Satisfacción": f["satisfaccion_original"],
                  "Retraso (min)": f["retraso_min"]}
        med_tab = pd.DataFrame({
            nombre: [s.mean(), s.median(), s.std(), s.min(), s.max(), s.max() - s.min()]
            for nombre, s in cols_d.items()},
            index=["Media", "Mediana", "Desv. estándar", "Mínimo", "Máximo", "Rango"]).T.round(1)
        filas = []
        for nombre, s in cols_d.items():
            q1, q3, iqr, li, ls, n_out = tukey(s)
            filas.append([nombre, round(q1, 1), round(q3, 1), round(iqr, 1),
                          round(li, 1), round(ls, 1), n_out])
        tuk_tab = pd.DataFrame(filas, columns=["Variable", "Q1", "Q3", "IQR",
                                               "Límite inf.", "Límite sup.", "Atípicos"])
        t1c, t2c = st.columns(2)
        t1c.dataframe(med_tab, width="stretch")
        t2c.dataframe(tuk_tab, hide_index=True, width="stretch")
        st.caption("Si la media es mucho mayor que la mediana, hay valores extremos. "
                   "Tukey solo los marca como sospechosos: tú decides si son errores "
                   "o datos reales.")

        # --- Histogramas y cajas ---
        fig, ax = plt.subplots(2, 2, figsize=(10, 5.2))
        ab = f["minutos_abordaje_original"].dropna()
        n_ab = tukey(f["minutos_abordaje_original"])[5]
        n_re = tukey(f["retraso_min"])[5]
        histo_tukey(ax[0, 0], ab, "Minutos de abordaje (histograma, zona ampliada)", 5, zoom=True)
        caja(ax[0, 1], ab, f"Abordaje: {n_ab} valores atípicos según Tukey")
        histo_tukey(ax[1, 0], f["retraso_min"], "Retraso (histograma)", 5)
        caja(ax[1, 1], f["retraso_min"], f"Retraso: {n_re} valores atípicos según Tukey")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "**Cómo leer estas gráficas.** El **histograma** (izquierda) cuenta cuántos "
            "vuelos caen en cada rango: mientras más alta la barra, más vuelos. Los "
            "colores dicen qué papel juega cada barra: **verde azulado** = el 50 % "
            "central de los datos (entre Q1 y Q3), **gris** = el resto de los datos "
            "normales y **naranja** = valores atípicos según Tukey. La línea punteada "
            "es la mediana. El **diagrama de caja** (derecha) resume lo mismo: la caja "
            "es el 50 % central, la línea dentro de la caja es la mediana, los bigotes "
            "llegan hasta los límites de Tukey y cada punto naranja es un vuelo "
            "atípico. Los colores de las barras son aproximados, porque cada barra "
            "agrupa varios valores. En el histograma de abordaje se amplió la zona "
            "normal para que se distingan las barras; los atípicos lejanos se anotan "
            "aparte y se ven en el diagrama de caja.")

        # --- Qué se asocia con menos retraso ---
        st.subheader("¿Qué se asocia con menos retraso?")
        c1, c2 = st.columns(2)
        with c1:
            med = f.groupby("refuerzo_en_tierra")["retraso_min"].median().reindex([0, 1])
            n_ref = f["refuerzo_en_tierra"].value_counts().reindex([0, 1]).fillna(0).astype(int)
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            valores = med.fillna(0).to_numpy()
            barras = ax.bar(["Sin personal extra", "Con personal extra"], valores,
                            color=[GRIS, COLOR], width=0.55)
            for b, v, ok, n_i in zip(barras, valores, med.notna(), n_ref):
                if ok:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.4,
                            f"{v:.0f} min\n(n = {n_i})", ha="center", fontsize=10)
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
            st.caption("Cada barra es la mediana del retraso de un grupo de vuelos. "
                       "La barra naranja es el grupo con personal extra; (n) es cuántos "
                       "vuelos tiene cada grupo.")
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
            st.caption("Cada punto gris es un vuelo: más a la derecha tiene más pasajeros "
                       "y más arriba, más retraso. La línea naranja es la tendencia "
                       "general (recta de regresión).")

        # --- Comparador ---
        st.subheader("Compara grupos de vuelos")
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
            g.index, n_g.index = g.index.map(mapa), n_g.index.map(mapa)
        elif col_g == "refuerzo_en_tierra":
            mapa = {0: "Sin personal extra", 1: "Con personal extra"}
            g.index, n_g.index = g.index.map(mapa), n_g.index.map(mapa)

        # Privacidad: no se muestran grupos con menos de 5 vuelos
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
                            f"{v:.1f}\n(n={n_g[nombre]})", ha="center", va="bottom",
                            fontsize=9)
                ax.set_ylim(0, g.max() * 1.35 if g.max() > 0 else 1)
                ax.set_title(f"{g.index[0]} tiene el valor más alto en {met.lower()}",
                             loc="left", fontsize=11)
                limpiar(ax)
                st.pyplot(fig)
                plt.close(fig)
        msg = ("Cada barra es la mediana de la métrica elegida en un grupo de vuelos; la naranja "
               "es la más alta y (n) es cuántos vuelos tiene el grupo. Cuidado con los grupos "
               "pequeños: una diferencia con pocos vuelos puede ser azar.")
        if ocultos:
            msg += (f" Se ocultaron {len(ocultos)} grupo(s) con menos de {MIN_GRUPO} "
                    "vuelos por privacidad y por poca confiabilidad.")
        st.caption(msg)

# ===============================================================
# U3. Preparación y limpieza
# ===============================================================
with tab3:
    st.header("Preparación y limpieza de datos")
    n_imp_ab = int(df["minutos_abordaje_imputado"].sum())
    n_imp_sa = int(df["satisfaccion_imputado"].sum())
    n_cap = int(df["minutos_abordaje_capeado"].sum())
    tope = df["minutos_abordaje"].max()

    st.markdown("Los datos se generaron con problemas de calidad a propósito. Se "
                "aplicaron tres técnicas, y cada una tiene su justificación:")
    tecnicas = pd.DataFrame({
        "Técnica": ["Imputación con la mediana", "Capping (winsorización)",
                    "Estandarización z-score"],
        "Qué se hizo": [
            f"Se rellenaron {n_imp_ab} valores de minutos de abordaje y {n_imp_sa} de "
            "satisfacción.",
            f"{n_cap} minutos de abordaje imposibles se limitaron a {tope:.0f} min.",
            "Se pasaron retraso, pasajeros, abordaje y satisfacción a la misma escala."],
        "Por qué": [
            "La mediana no se deja arrastrar por los extremos, y borrar filas "
            "perdería el resto de la información del vuelo.",
            "Son errores de captura. Los retrasos grandes NO se tocan: son tormentas reales.",
            "K-means mide distancias; sin esto, la variable con números más grandes "
            "dominaría a las demás."],
    })
    st.dataframe(tecnicas, hide_index=True, width="stretch")

    st.subheader("Antes y después")
    filas = []
    for nombre, antes, desp in [
            ("Minutos de abordaje", df["minutos_abordaje_original"], df["minutos_abordaje"]),
            ("Satisfacción", df["satisfaccion_original"], df["satisfaccion"])]:
        for medida, fa, fd in [("Media", antes.mean(), desp.mean()),
                               ("Mediana", antes.median(), desp.median()),
                               ("Desv. estándar", antes.std(), desp.std()),
                               ("Máximo", antes.max(), desp.max())]:
            filas.append([nombre, medida, round(fa, 2), round(fd, 2)])
    st.dataframe(pd.DataFrame(filas, columns=["Variable", "Medida", "Antes", "Después"]),
                 hide_index=True, width="stretch")
    st.caption("La mediana casi no cambia: por eso se eligió para imputar. En cambio, "
               "la media y la desviación sí cambian, porque los errores las "
               "distorsionaban.")

    fig, ax = plt.subplots(2, 2, figsize=(10, 5.2))
    caja(ax[0, 0], df["minutos_abordaje_original"], "Minutos de abordaje: antes")
    caja(ax[0, 1], df["minutos_abordaje"], "Minutos de abordaje: después")
    bins_s = np.arange(0.5, 10.6, 1)
    ax[1, 0].hist(df["satisfaccion_original"].dropna(), bins=bins_s, color=GRIS)
    ax[1, 0].set_title("Satisfacción: antes (con datos faltantes)", loc="left", fontsize=10)
    imp = df["satisfaccion_imputado"] == 1
    ax[1, 1].hist([df.loc[~imp, "satisfaccion"], df.loc[imp, "satisfaccion"]], bins=bins_s,
                  stacked=True, color=[GRIS, COLOR])
    ax[1, 1].set_title("Satisfacción: después", loc="left", fontsize=10)
    ax[1, 1].legend(handles=[Patch(color=GRIS, label="Dato original"),
                             Patch(color=COLOR, label="Rellenado con la mediana")],
                    frameon=False, fontsize=8, loc="upper left")
    for a in (ax[1, 0], ax[1, 1]):
        a.set_ylabel("Vuelos")
        limpiar(a)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "**Arriba:** diagrama de caja de los minutos de abordaje. Antes de limpiar hay "
        "puntos naranjas lejanos (los errores de captura); después ya no, porque se "
        "limitaron al valor máximo razonable. **Abajo:** histograma de la satisfacción "
        "(1 a 10). Después de limpiar, la parte **naranja** de las barras son los "
        "valores que faltaban y se rellenaron con la mediana, por eso esa barra crece.")

    st.subheader("Verificación del z-score")
    zcols = [c + "_z" for c in VARS]
    ver = pd.DataFrame({"Media": df[zcols].mean().round(3),
                        "Desv. estándar": df[zcols].std().round(3)})
    st.dataframe(ver, width="stretch")

    st.subheader("Bitácora de limpieza (trazabilidad)")
    st.markdown(f"""
- Se eliminaron los campos con nombres y códigos reales del archivo publicado; se
  crearon versiones enmascaradas y un seudónimo.
- Imputación con la mediana en minutos de abordaje: {n_imp_ab} valores.
- Imputación con la mediana en satisfacción: {n_imp_sa} valores.
- Capping de minutos de abordaje a {tope:.0f} min: {n_cap} errores de captura.
- No se modificó el retraso: los retrasos grandes son tormentas reales.
- Estandarización z-score de retraso, pasajeros, abordaje y satisfacción.
""")
    st.markdown("**Limitaciones.** El capping lleva el error a un valor razonable, pero "
                "no recupera el dato real. Imputar con una sola mediana reduce un poco "
                "la variabilidad.")

# ===============================================================
# U4. Análisis inferencial
# ===============================================================
with tab4:
    st.header("Análisis inferencial")

    st.subheader("Prueba t: ¿el personal extra en tierra se asocia con menos retraso?")
    st.markdown("**H₀:** μ(sin personal extra) − μ(con personal extra) ≤ 0  \n"
                "**H₁:** μ(sin personal extra) − μ(con personal extra) > 0  \n"
                "Nivel de significancia: α = 0.05")
    ta, tb = st.columns([1, 1])
    with ta:
        resultados_t = pd.DataFrame({
            "Concepto": ["Sin personal extra (n, media)", "Con personal extra (n, media)",
                         "Diferencia de medias", "Prueba usada", "Estadístico t",
                         "p-valor (una cola)", "IC 95 % de la diferencia",
                         "d de Cohen", "Mann-Whitney (comprobación), p"],
            "Resultado": [f"{n1}, {sin.mean():.1f} min", f"{n2}, {con.mean():.1f} min",
                          f"{dif_global:.1f} min",
                          "t de Student" if iguales else "t de Welch",
                          f"{res_t.statistic:.2f}", fmt_p(p_global),
                          f"({ci_t.low:.1f}, {ci_t.high:.1f}) min", f"{d_cohen:.2f}",
                          fmt_p(mw_p)]})
        st.dataframe(resultados_t, hide_index=True, width="stretch")
        st.caption(f"Supuestos: Shapiro sin personal extra p = {fmt_p(sh_sin)}; "
                   f"con personal extra p = {fmt_p(sh_con)}; Levene p = {fmt_p(lev_p)}.")
    with tb:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        bp = ax.boxplot([sin, con], patch_artist=True, medianprops=dict(color="black"),
                        flierprops=dict(marker="o", markerfacecolor=GRIS, markeredgecolor=GRIS))
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Sin personal extra", "Con personal extra"])
        for parche, col in zip(bp["boxes"], [GRIS, COLOR]):
            parche.set_facecolor(col)
        ax.set_ylabel("Retraso (min)")
        ax.set_title("El retraso es menor con personal extra", loc="left", fontsize=11)
        limpiar(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Compara el retraso de los vuelos sin y con personal extra. La caja es "
                   "el 50 % central de cada grupo, la línea negra es la mediana y los "
                   "puntos son vuelos atípicos. Si la caja naranja (con personal extra) "
                   "queda más abajo, esos vuelos se retrasan menos.")
    st.success(
        f"**Decisión:** como {txt_p(p_global)}, que es menor que 0.05, se rechaza H₀. Los vuelos con "
        f"personal extra se retrasan {dif_global:.1f} min menos en promedio "
        f"(IC 95 %: {ci_t.low:.1f} a {ci_t.high:.1f} min).")
    st.caption("El p-valor es la probabilidad de ver una diferencia tan grande como esta "
               "si en realidad el personal extra no hiciera nada (si H₀ fuera cierta). "
               "Como es muy pequeña, H₀ no se sostiene. El intervalo de confianza no "
               "incluye el 0, lo cual es consistente con la decisión.")

    st.subheader("Correlación de Pearson y regresión simple: pasajeros y retraso")
    st.markdown("**H₀:** β₁ = 0 (los pasajeros no se asocian con el retraso)  \n"
                "**H₁:** β₁ ≠ 0 (los pasajeros sí se asocian con el retraso)  \n"
                "Nivel de significancia: α = 0.05")
    ra, rb = st.columns([1, 1])
    with ra:
        tabla_reg = pd.DataFrame({
            "Concepto": ["Correlación de Pearson (r)", "p-valor", "Pendiente (min por pasajero)",
                         "IC 95 % de la pendiente", "R²", "Shapiro de los residuos, p"],
            "Resultado": [f"{reg.rvalue:.2f}", fmt_p(reg.pvalue), f"{reg.slope:.3f}",
                          f"({ic_pend[0]:.3f}, {ic_pend[1]:.3f})", f"{reg.rvalue ** 2:.3f}",
                          fmt_p(sh_res)]})
        st.dataframe(tabla_reg, hide_index=True, width="stretch")
        st.caption(f"Cada 10 pasajeros más se asocian con {reg.slope * 10:.1f} min más de "
                   f"retraso. El modelo explica solo el {reg.rvalue ** 2 * 100:.0f} % de la "
                   "variación: es una relación real pero modesta.")
    with rb:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.scatter(df["pasajeros"], df["retraso_min"], color=GRIS, s=16)
        xs = np.linspace(df["pasajeros"].min(), df["pasajeros"].max(), 50)
        ax.plot(xs, reg.intercept + reg.slope * xs, color=COLOR, lw=3)
        ax.set_xlabel("Pasajeros por vuelo")
        ax.set_ylabel("Retraso (min)")
        ax.set_title("Más pasajeros, más retraso", loc="left", fontsize=11)
        limpiar(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Cada punto gris es un vuelo. La línea naranja es la recta de "
                   "regresión: su inclinación indica cuántos minutos más de retraso se "
                   "asocian con cada pasajero adicional.")

    st.success(
        f"**Decisión:** como {txt_p(reg.pvalue)}, que es menor que 0.05, se rechaza H₀: hay una "
        f"asociación positiva entre pasajeros y retraso (r = {reg.rvalue:.2f}). Cada "
        f"pasajero adicional se asocia con {reg.slope:.2f} min más de retraso.")

    st.subheader("Comprobación: controlando por otras variables")
    xa, xb = st.columns([1, 1])
    with xa:
        nombres_c = ["Intercepto", "Pasajeros (min por pasajero)", "Personal extra (min)",
                     "Lluvia (min)", "Franja tarde (min)", "Franja noche (min)"]
        st.dataframe(pd.DataFrame({"Variable": nombres_c, "Coeficiente": coef.round(2)}),
                     hide_index=True, width="stretch")
        st.caption(f"R² ajustado = {r2_aj:.2f}. Al controlar por lluvia y franja, el "
                   "efecto del personal extra se mantiene.")
    with xb:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.hist(resid, bins=25, color=GRIS)
        ax.set_title("Residuos del modelo simple: cola hacia la derecha",
                     loc="left", fontsize=11)
        ax.set_xlabel("Residuo (min)")
        limpiar(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Residuo = lo que el modelo no explica (retraso real menos retraso "
                   "estimado). Si el modelo fuera perfecto, los residuos formarían una "
                   "campana centrada en 0. Aquí hay una cola hacia la derecha: vuelos con "
                   "retrasos mucho mayores a los que el modelo predice, como las tormentas.")

    st.subheader("Limitaciones")
    st.markdown("""
- **Correlación no implica causalidad:** que el personal extra se asocie con menos retraso
  no prueba que lo cause (podría haberse asignado a vuelos más fáciles).
- **Normalidad:** los retrasos tienen cola larga y los residuos no son normales, por eso
  se agregó la prueba de Mann-Whitney como comprobación.
- **Datos simulados:** los resultados validan el método, no la realidad de un aeropuerto.
- **Valores imputados y ajustados:** pueden sesgar levemente las estimaciones.
""")

# ===============================================================
# U5. Segmentos (K-means)
# ===============================================================
with tab5:
    st.header("Segmentos de vuelos (K-means)")
    s1, s2 = st.columns([1, 3])
    with s1:
        k = st.slider("Número de segmentos (k)", 2, 6, 3)
        etq, sil = segmentar(k)
        st.metric("Coeficiente de silueta", f"{sil:.3f}")
        st.caption("Mide qué tan separados quedan los grupos (más alto es mejor). Con "
                   "k = 3 la silueta es la más alta, y además da tres perfiles con "
                   "acciones distintas. Se agrupa por retraso, pasajeros, abordaje y "
                   "satisfacción; no se usan variables sensibles.")

    perfil = perfil_segmentos(etq)
    nombre_seg = nombres3 if k == 3 else {i: f"Segmento {i + 1}" for i in perfil.index}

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
        st.caption("Cada punto es un vuelo y cada color es un segmento que K-means "
                   "encontró agrupando vuelos parecidos en retraso, pasajeros, abordaje "
                   "y satisfacción. Los segmentos se nombran según su perfil.")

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
        st.caption("Los segmentos describen vuelos, no personas, y son una ayuda para "
                   "decidir: la decisión final la toma una persona.")
    else:
        st.info("Las acciones recomendadas están definidas para k = 3. "
                "Vuelve a k = 3 para verlas.")

# ===============================================================
# U6. Conclusión y simulador
# ===============================================================
with tab6:
    st.header("Conclusión y recomendación")
    st.success("**Mensaje principal:** los vuelos con personal extra en tierra se "
               "retrasan menos; ahí conviene reforzar primero.")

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

    q1c, q2c, q3c = st.columns(3)
    with q1c:
        st.markdown("**Lo que sabemos**")
        st.write("Con personal extra en tierra se asocia un retraso menor, y la "
                 "relación se mantiene al controlar por lluvia y pasajeros.")
    with q2c:
        st.markdown("**Lo que aún no sabemos**")
        st.write("Si el personal extra causa la mejora o si se asignó a vuelos más "
                 "fáciles. Los datos son simulados y los residuos del modelo no son "
                 "normales.")
    with q3c:
        st.markdown("**Cómo lo sabremos**")
        st.write("Con el piloto: asignar personal extra a un grupo, comparar contra "
                 "otro grupo y medir de nuevo a las 8 semanas.")

    st.divider()
    st.subheader("Simula un vuelo")
    m1, m2, m3, m4 = st.columns(4)
    pas_in = m1.slider("Pasajeros", pmin, pmax, 110)
    fra_in = m2.selectbox("Franja del vuelo", franjas, index=1, key="fra_sim")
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
              + perfil3.loc[ll_idx, "pasajeros"]) / 2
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
