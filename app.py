import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

st.set_page_config(
    page_title="Café México — Dashboard (Altair)",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _q1_theme():
    return {
        "config": {
            "view": {"stroke": "transparent"},
            "axis": {
                "labelFont": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
                "titleFont": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
                "labelFontSize": 12,
                "titleFontSize": 12,
                "gridColor": "rgba(0,0,0,0.08)",
                "tickColor": "rgba(0,0,0,0.20)",
                "domainColor": "rgba(0,0,0,0.25)",
            },
            "legend": {
                "labelFont": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
                "titleFont": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
                "labelFontSize": 12,
                "titleFontSize": 12,
                "orient": "right",
            },
            "title": {
                "font": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
                "fontSize": 15,
                "anchor": "start",
            },
        }
    }

alt.themes.register("q1", _q1_theme)
alt.themes.enable("q1")
alt.data_transformers.disable_max_rows()

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.0rem; padding-bottom: 2.5rem; max-width: 1200px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(0,0,0,0.06);}
    .hero {
      border-radius: 22px;
      padding: 22px 22px 14px 22px;
      border: 1px solid rgba(0,0,0,0.08);
      overflow: hidden;
      background: linear-gradient(120deg, rgba(20,20,20,0.92), rgba(25,75,70,0.92), rgba(60,35,25,0.92));
      background-size: 300% 300%;
      animation: gradientMove 10s ease infinite;
      box-shadow: 0 18px 45px rgba(0,0,0,0.10);
      color: white;
    }
    @keyframes gradientMove {
      0% {background-position: 0% 50%;}
      50% {background-position: 100% 50%;}
      100% {background-position: 0% 50%;}
    }
    .hero h1 {font-size: 2.0rem; margin: 0; line-height: 1.15;}
    .hero p {margin: 6px 0 0 0; color: rgba(255,255,255,0.78); font-size: 1.03rem;}
    .badge {
      display: inline-block;
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(255,255,255,0.12);
      border: 1px solid rgba(255,255,255,0.14);
      color: rgba(255,255,255,0.9);
      font-size: 0.85rem;
      margin-right: 6px;
      margin-top: 10px;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.72);
        border: 1px solid rgba(0,0,0,0.07);
        border-radius: 16px;
        padding: 12px 16px;
        box-shadow: 0 14px 30px rgba(0,0,0,0.05);
    }
    .card {
        border: 1px solid rgba(0,0,0,0.07);
        border-radius: 18px;
        padding: 14px 16px;
        background: rgba(255,255,255,0.72);
        box-shadow: 0 14px 30px rgba(0,0,0,0.05);
    }
    .muted {color: rgba(0,0,0,0.55); font-size: 0.95rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

STATE_COLS = ["Veracruz", "Puebla", "Chiapas", "Oaxaca", "Guerrero"]

PRICE_MINMAX_PAIRS = [
    ("cereza_conv","Precio mínimo por Kilo de fruto o cereza convencional","Precio máximo por Kilo de fruto o cereza convencional"),
    ("perg_lav_conv","Precio mínimo por Kilo de pergamino lavado convencional","Precio máximo por Kilo de pergamino lavado convencional"),
    ("natural_conv","Precio mínimo por Kilo de natural convencional","Precio máximo por Kilo de natural convencional"),
    ("verde_conv","Precio mínimo por Kilo de verde, oro, morteado convencional","Precio máximo por Kilo de verde, oro, morteado convencional"),
    ("perg_lav_esp","Precio mínimo por Kilo de pergamino lavado especial","Precio máximo por Kilo de Pergamino lavado especial"),
    ("perg_honey_esp","Precio mínimo por Kilo de pergamino honey especial","Precio máximo por Kilo de pergamino honey especial"),
    ("perg_semilav_esp","Precio mínimo por Kilo de pergamino semilavado especial","Precio máximo por Kilo de pergamino semilavado especial"),
    ("natural_esp","Precio mínimo por Kilo de natural especial","Precio máximo por Kilo de natural especial"),
    ("verde_esp","Precio mínimo por Kilo de café verde, oro, morteado especial","Precio máximo por Kilo de café verde, oro o morteado especial"),
]

SPECIAL_COLS = ["verde_esp","natural_esp","perg_lav_esp","perg_honey_esp","perg_semilav_esp"]
CONV_COLS = ["verde_conv","natural_conv","perg_lav_conv","cereza_conv"]
ALL_COLS = SPECIAL_COLS + CONV_COLS

CENTROIDS = {
    "Chiapas": (16.75, -92.63),
    "Veracruz": (19.18, -96.14),
    "Puebla": (19.04, -98.20),
    "Oaxaca": (17.07, -96.72),
    "Guerrero": (17.55, -99.50),
}

def derive_estado(row: pd.Series) -> str:
    for s in STATE_COLS:
        v = row.get(s, "")
        if isinstance(v, str) and v.strip():
            return v.strip()
    other = row.get("Otro (especifique)", "")
    if isinstance(other, str) and other.strip():
        return other.strip()
    return "No especificado"

def midpoint_or_single(a, b):
    if pd.notna(a) and pd.notna(b):
        return (a + b) / 2.0
    if pd.notna(a):
        return a
    if pd.notna(b):
        return b
    return np.nan

def first_nonnull(row: pd.Series, cols: list[str]):
    for c in cols:
        v = row.get(c)
        if pd.notna(v):
            return v
    return np.nan

def build_variables(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for key, cmin, cmax in PRICE_MINMAX_PAIRS:
        if (cmin in df.columns) or (cmax in df.columns):
            a = df[cmin] if cmin in df.columns else pd.Series([np.nan]*len(df))
            b = df[cmax] if cmax in df.columns else pd.Series([np.nan]*len(df))
            df[key] = [midpoint_or_single(x, y) for x, y in zip(a, b)]
        else:
            df[key] = np.nan

    if any(c in df.columns for c in STATE_COLS):
        df["Estado"] = df.apply(derive_estado, axis=1)
    else:
        df["Estado"] = "No especificado"

    if all(c in df.columns for c in SPECIAL_COLS):
        df["I_spec"] = df[SPECIAL_COLS].notna().any(axis=1).astype(int)
    else:
        df["I_spec"] = 0
    df["Segmento"] = np.where(df["I_spec"] == 1, "Especialidad", "Convencional")

    if all(c in df.columns for c in SPECIAL_COLS) and all(c in df.columns for c in CONV_COLS):
        df["p_i"] = df.apply(
            lambda r: first_nonnull(r, SPECIAL_COLS) if pd.notna(first_nonnull(r, SPECIAL_COLS)) else first_nonnull(r, CONV_COLS),
            axis=1
        )
    else:
        df["p_i"] = np.nan

    p = pd.to_numeric(df["p_i"], errors="coerce")
    if p.notna().sum() >= 10:
        lo, hi = np.nanquantile(p, [0.01, 0.99])
        df["p_iW"] = p.clip(lo, hi)
        df.attrs["winsor_lo"] = float(lo)
        df.attrs["winsor_hi"] = float(hi)
    else:
        df["p_iW"] = p
        df.attrs["winsor_lo"] = np.nan
        df.attrs["winsor_hi"] = np.nan

    return df

def pca_2d(X: pd.DataFrame, min_nonmissing=2):
    mask = X.notna().sum(axis=1) >= min_nonmissing
    Xs = X.loc[mask].copy()
    imp = SimpleImputer(strategy="mean")
    Ximp = pd.DataFrame(imp.fit_transform(Xs), columns=Xs.columns, index=Xs.index)
    Z = StandardScaler().fit_transform(Ximp)
    pca = PCA(n_components=2)
    scores = pca.fit_transform(Z)
    loadings = pd.DataFrame(pca.components_.T, index=Xs.columns, columns=["PC1","PC2"])
    evr = pca.explained_variance_ratio_
    return (
        pd.DataFrame(scores, index=Xs.index, columns=["PC1","PC2"]),
        loadings,
        evr,
    )

st.markdown(
    """
    <div class="hero">
      <h1>☕ Café México — Dashboard (Altair, Q1)</h1>
      <p>Sube tu CSV y explora: distribución de precios, robustez (winsor), correlaciones y PCA (biplot).</p>
      <span class="badge">Altair</span>
      <span class="badge">Q1-style</span>
      <span class="badge">Correlaciones</span>
      <span class="badge">PCA</span>
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown("")

st.sidebar.markdown("## 1) Sube la base (CSV)")
uploaded = st.sidebar.file_uploader("Arrastra tu CSV aquí", type=["csv"])

if uploaded is None:
    st.info("Sube un archivo CSV para comenzar.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"No pude leer el CSV. Error: {e}")
    st.stop()

df = build_variables(raw)

st.sidebar.markdown("---")
st.sidebar.markdown("## 2) Filtros")
use_winsor = st.sidebar.toggle("Usar $p_i^W$ (winsorizado)", value=True)
price_col = "p_iW" if use_winsor else "p_i"

states = sorted(df["Estado"].dropna().unique().tolist()) if "Estado" in df.columns else []
default_states = [s for s in ["Chiapas","Oaxaca","Veracruz","Puebla","Guerrero"] if s in states]
sel_states = st.sidebar.multiselect("Estado", states, default=default_states or states[:5]) if states else []

seg = st.sidebar.radio("Segmento", ["Todos","Especialidad","Convencional"], index=0)

p = pd.to_numeric(df[price_col], errors="coerce")
if p.notna().any():
    minp, maxp = float(np.nanmin(p)), float(np.nanmax(p))
    pr_range = st.sidebar.slider("Rango de precio (MXN/kg)", min_value=minp, max_value=maxp, value=(minp, maxp))
else:
    pr_range = None

st.sidebar.markdown("---")
st.sidebar.download_button(
    "⬇️ Descargar CSV (con variables derivadas)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="base_con_variables.csv",
    mime="text/csv",
)

dff = df.copy()
if sel_states:
    dff = dff[dff["Estado"].isin(sel_states)]
if seg != "Todos":
    dff = dff[dff["Segmento"] == seg]
if pr_range is not None:
    dff = dff[(dff[price_col].isna()) | ((dff[price_col] >= pr_range[0]) & (dff[price_col] <= pr_range[1]))]

lo, hi = df.attrs.get("winsor_lo", np.nan), df.attrs.get("winsor_hi", np.nan)
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Observaciones (filtradas)", f"{len(dff):,}")
with k2:
    s = pd.to_numeric(dff[price_col], errors="coerce")
    st.metric("Mediana", f"{np.nanmedian(s):,.2f} MXN/kg" if s.notna().any() else "—")
with k3:
    s = pd.to_numeric(dff[price_col], errors="coerce")
    st.metric("P10–P90", f"{np.nanquantile(s,0.10):,.1f}–{np.nanquantile(s,0.90):,.1f}" if s.notna().sum()>=5 else "—")
with k4:
    st.metric("Winsor (global)", f"{lo:,.2f} / {hi:,.2f}" if np.isfinite(lo) and np.isfinite(hi) else "—")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["Explorar", "Correlaciones", "PCA", "Datos"])

with tab1:
    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Distribución de precios (Altair)")
        tmp = dff.dropna(subset=[price_col]).copy()
        if tmp.empty:
            st.warning("No hay datos de precio con los filtros actuales.")
        else:
            base = alt.Chart(tmp).transform_calculate(Precio=f"datum['{price_col}']")
            hist = base.mark_bar(opacity=0.85).encode(
                x=alt.X("Precio:Q", bin=alt.Bin(maxbins=35), title="Precio (MXN/kg)"),
                y=alt.Y("count():Q", title="Frecuencia"),
                color=alt.Color("Segmento:N", title="Segmento"),
                tooltip=[alt.Tooltip("count():Q", title="n")]
            ).properties(height=320)
            rule = alt.Chart(pd.DataFrame({"x": [float(np.nanmedian(tmp[price_col]))]})).mark_rule(strokeDash=[4,4]).encode(x="x:Q")
            st.altair_chart((hist + rule).interactive(), use_container_width=True)
        st.markdown('<div class="muted">Lectura: comparar Especialidad vs Convencional sugiere prima; winsor estabiliza colas.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Mediana por estado (ranking)")
        tmp = dff.dropna(subset=[price_col]).copy()
        if tmp.empty:
            st.warning("No hay datos suficientes.")
        else:
            g = tmp.groupby("Estado")[price_col].median().sort_values().reset_index()
            g.columns = ["Estado","Mediana"]
            chart = alt.Chart(g).mark_bar().encode(
                y=alt.Y("Estado:N", sort="-x", title=""),
                x=alt.X("Mediana:Q", title="Mediana (MXN/kg)"),
                tooltip=[alt.Tooltip("Estado:N"), alt.Tooltip("Mediana:Q", format=",.2f")]
            ).properties(height=320)
            st.altair_chart(chart, use_container_width=True)
        st.markdown('<div class="muted">Lectura: diferencias por estado motivan lectura territorial y controles.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Mapa exploratorio (centroides) — mediana estatal")
    tmp = dff.dropna(subset=[price_col]).copy()
    if tmp.empty:
        st.info("No hay datos suficientes para el mapa con los filtros actuales.")
    else:
        agg = tmp.groupby("Estado")[price_col].agg(mediana="median", N="count").reset_index()
        agg = agg[agg["Estado"].isin(CENTROIDS.keys())].copy()
        if agg.empty:
            st.info("No hay estados objetivo con datos bajo los filtros actuales.")
        else:
            agg["lat"] = agg["Estado"].map(lambda s: CENTROIDS[s][0])
            agg["lon"] = agg["Estado"].map(lambda s: CENTROIDS[s][1])
            chart = alt.Chart(agg).mark_circle(opacity=0.9).encode(
                x=alt.X("lon:Q", title="Longitud"),
                y=alt.Y("lat:Q", title="Latitud"),
                size=alt.Size("N:Q", title="N", scale=alt.Scale(range=[100, 1800])),
                color=alt.Color("mediana:Q", title="Mediana", scale=alt.Scale(scheme="viridis")),
                tooltip=[alt.Tooltip("Estado:N"), alt.Tooltip("mediana:Q", format=",.2f"), alt.Tooltip("N:Q")]
            ).properties(height=420)
            st.altair_chart(chart.interactive(), use_container_width=True)
            st.caption("Mapa exploratorio con centroides. Para polígonos Q1: GeoJSON/INEGI + PyDeck.")

with tab2:
    st.markdown("### Correlaciones (heatmaps)")
    st.markdown('<div class="muted">Niveles vs estandarizadas.</div>', unsafe_allow_html=True)

    if not all(c in dff.columns for c in ALL_COLS):
        st.warning("No encuentro todas las columnas de precios esperadas para correlaciones.")
    else:
        X = dff[ALL_COLS].copy()
        corr_raw = X.corr(min_periods=15)
        Z = (X - X.mean()) / X.std(ddof=1)
        corr_std = Z.corr(min_periods=15)

        def corr_long(C: pd.DataFrame, label: str) -> pd.DataFrame:
            L = C.stack(dropna=False).reset_index()
            L.columns = ["var1","var2","corr"]
            L["tipo"] = label
            return L

        L = pd.concat([corr_long(corr_raw, "Niveles"), corr_long(corr_std, "Estandarizadas")], ignore_index=True)
        L["var1"] = pd.Categorical(L["var1"], categories=ALL_COLS, ordered=True)
        L["var2"] = pd.Categorical(L["var2"], categories=ALL_COLS, ordered=True)

        heat = alt.Chart(L).mark_rect().encode(
            x=alt.X("var2:N", title="", sort=ALL_COLS),
            y=alt.Y("var1:N", title="", sort=ALL_COLS),
            color=alt.Color("corr:Q", title="Corr", scale=alt.Scale(domain=[-1,1], scheme="redblue")),
            tooltip=[alt.Tooltip("var1:N"), alt.Tooltip("var2:N"), alt.Tooltip("corr:Q", format=".2f")]
        ).properties(height=340)

        text = alt.Chart(L).mark_text(fontSize=10).encode(
            x="var2:N", y="var1:N",
            text=alt.Text("corr:Q", format=".2f"),
            color=alt.condition("abs(datum.corr) > 0.65", alt.value("black"), alt.value("rgba(0,0,0,0.50)"))
        )

        charts = (heat + text).facet(column=alt.Column("tipo:N", title=""))
        st.altair_chart(charts, use_container_width=True)

with tab3:
    st.markdown("### PCA (Altair) — biplot Q1")
    st.markdown('<div class="muted">Scores + loadings (flechas) con hover.</div>', unsafe_allow_html=True)

    if not all(c in dff.columns for c in ALL_COLS):
        st.warning("No encuentro todas las columnas de precios esperadas para PCA.")
    else:
        pca_choice = st.radio("Bloque PCA", ["Especialidad","Convencional","Todo (precios)"], horizontal=True)
        if pca_choice == "Especialidad":
            X = dff[SPECIAL_COLS]; title = "PCA — Especialidad"; min_nonmissing = 2
        elif pca_choice == "Convencional":
            X = dff[CONV_COLS]; title = "PCA — Convencional"; min_nonmissing = 2
        else:
            X = dff[ALL_COLS]; title = "PCA — Todo (precios)"; min_nonmissing = 3

        scores, loadings, evr = pca_2d(X, min_nonmissing=min_nonmissing)
        s = scores.copy()
        s["Segmento"] = dff.loc[s.index, "Segmento"].values
        s["Estado"] = dff.loc[s.index, "Estado"].values

        ev_df = pd.DataFrame({"Componente":["PC1","PC2"], "Varianza (%)":[evr[0]*100, evr[1]*100]})
        ev_chart = alt.Chart(ev_df).mark_bar().encode(
            x=alt.X("Componente:N", title=""),
            y=alt.Y("Varianza (%):Q", title="Varianza explicada (%)"),
            tooltip=[alt.Tooltip("Varianza (%):Q", format=".2f")]
        ).properties(height=200, title="Varianza explicada")
        st.altair_chart(ev_chart, use_container_width=True)

        st.markdown("#### Biplot")
        sel = alt.selection_point(fields=["Segmento"], bind="legend")

        points = alt.Chart(s.reset_index(drop=True)).mark_circle(size=60, opacity=0.55).encode(
            x=alt.X("PC1:Q", title="PC1"),
            y=alt.Y("PC2:Q", title="PC2"),
            color=alt.Color("Segmento:N", title="Segmento"),
            tooltip=[alt.Tooltip("PC1:Q", format=".2f"),
                     alt.Tooltip("PC2:Q", format=".2f"),
                     alt.Tooltip("Estado:N"),
                     alt.Tooltip("Segmento:N")]
        ).add_params(sel).transform_filter(sel).properties(height=520, title=title)

        scale = 3.0
        Ld = loadings.copy()
        Ld["x"] = 0.0; Ld["y"] = 0.0
        Ld["x2"] = Ld["PC1"] * scale
        Ld["y2"] = Ld["PC2"] * scale
        Ld["var"] = Ld.index

        segs = alt.Chart(Ld.reset_index(drop=True)).mark_rule(opacity=0.9, strokeWidth=2.5).encode(
            x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q",
            tooltip=[alt.Tooltip("var:N"), alt.Tooltip("PC1:Q", format=".2f"), alt.Tooltip("PC2:Q", format=".2f")]
        )
        labels = alt.Chart(Ld.reset_index(drop=True)).mark_text(align="left", dx=6, dy=-6, fontSize=11).encode(
            x="x2:Q", y="y2:Q", text="var:N"
        )

        st.altair_chart((points + segs + labels).interactive(), use_container_width=True)

        st.markdown("#### Interpretación (guía)")
        st.markdown(
            "- **PC1**: factor común (nivel/valorización).
"
            "- **PC2**: contraste de proceso/etapa.
"
            "- Flechas largas ⇒ variable influyente; alineadas ⇒ co-movimiento; opuestas ⇒ trade-off."
        )

with tab4:
    st.markdown("### Datos (filtrados)")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.dataframe(dff.head(400), use_container_width=True, height=520)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Cómo se construyen $p_i$ y $p_i^W$"):
        st.markdown(
            r"""
- La base reporta **mínimos y máximos** por etapa/segmento; usamos el **punto medio**.
- \(p_i\) se construye con prioridad **especialidad → convencional** (primera columna no nula).
- \(p_i^W\) aplica **winsorización global 1\%–99\%** para estabilizar colas sin borrar observaciones.
            """
        )
