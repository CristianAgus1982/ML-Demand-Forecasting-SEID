"""
SEID Lab — Demand Forecasting Dashboard
========================================
Día 5: Dashboard interactivo con Streamlit

Cómo ejecutar:
    streamlit run dashboard_seid.py

Requisitos:
    pip install streamlit plotly prophet xgboost scikit-learn pandas numpy
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle, warnings, os
warnings.filterwarnings("ignore")

import xgboost as xgb
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

# ── Configuración de página ───────────────────────────────────────────────────
st.set_page_config(
    page_title   = "Seid Lab · Demand Forecasting",
    page_icon    = "💊",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

# ── Paleta de marca Seid Lab ──────────────────────────────────────────────────
ROSA  = "#C8436A"
VERDE = "#1B4D3E"
WARM  = "#F9F6F4"
AMBER = "#B07D11"

# ── CSS personalizado con colores de marca ────────────────────────────────────
st.markdown(f"""
<style>
    /* Fondo principal */
    .stApp {{ background-color: {WARM}; }}

    /* Header principal */
    .main-header {{
        background: {VERDE};
        padding: 24px 32px;
        border-radius: 12px;
        margin-bottom: 24px;
    }}
    .main-header h1 {{
        color: white;
        font-size: 26px;
        font-weight: 700;
        margin: 0 0 4px 0;
    }}
    .main-header p {{
        color: #a8c8bf;
        font-size: 14px;
        margin: 0;
    }}

    /* Tarjetas de métricas */
    .metric-card {{
        background: white;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 4px solid {ROSA};
        margin-bottom: 12px;
    }}
    .metric-label {{
        font-size: 11px;
        color: #6B6B6B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 0 0 4px 0;
    }}
    .metric-value {{
        font-size: 28px;
        font-weight: 700;
        color: {VERDE};
        margin: 0;
    }}
    .metric-sub {{
        font-size: 12px;
        color: #6B6B6B;
        margin: 4px 0 0 0;
    }}

    /* Insight box */
    .insight-box {{
        background: #EEF2FF;
        border-left: 4px solid #4338CA;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin: 12px 0;
    }}
    .insight-box p {{
        color: #2C2C2C;
        font-size: 13px;
        margin: 0;
        line-height: 1.6;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: white !important;
        border-right: 1px solid #E8E0DC;
    }}
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {{
        color: #2C2C2C !important;
    }}

    /* Botón primario */
    .stButton > button {{
        background-color: {ROSA};
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def cargar_datos():
    """Carga el dataset principal. @st.cache_data evita recargarlo en cada interacción."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "data", "sales_seid.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def build_features(s):
    """Construye las lag features para XGBoost."""
    feat = pd.DataFrame({"y": s})
    feat["month"]     = feat.index.month
    feat["quarter"]   = feat.index.quarter
    feat["year"]      = feat.index.year
    feat["lag_1"]     = feat["y"].shift(1)
    feat["lag_3"]     = feat["y"].shift(3)
    feat["lag_12"]    = feat["y"].shift(12)
    feat["rolling_3"] = feat["y"].shift(1).rolling(3).mean()
    return feat.dropna()


@st.cache_resource
def entrenar_modelos(serie, cutoff):
    """
    Entrena los tres modelos para un producto dado.
    @st.cache_resource guarda los modelos en memoria para no reentrenar
    cada vez que el usuario cambia un parámetro del sidebar.
    """
    train = serie[serie.index <= cutoff]

    # ── Naive ────────────────────────────────────────────────
    monthly_means = train.groupby(train.index.month).mean()

    # ── Prophet ──────────────────────────────────────────────
    train_prophet = train.reset_index().rename(
        columns={"date": "ds", "units": "y"}
    )
    model_p = Prophet(
        yearly_seasonality      = True,
        weekly_seasonality      = False,
        daily_seasonality       = False,
        seasonality_mode        = "multiplicative",
        changepoint_prior_scale = 0.05,
    )
    model_p.add_country_holidays(country_name="ES")
    model_p.fit(train_prophet)

    # ── XGBoost ──────────────────────────────────────────────
    all_feat = build_features(serie)
    X_train  = all_feat[all_feat.index <= cutoff].drop(columns="y")
    y_train  = all_feat[all_feat.index <= cutoff]["y"]
    model_x  = xgb.XGBRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=4, subsample=0.8,
        random_state=42, verbosity=0
    )
    model_x.fit(X_train, y_train)

    return monthly_means, model_p, model_x


def predecir(serie, cutoff, monthly_means, model_p, model_x):
    """Genera las predicciones de los tres modelos para el periodo test."""
    test = serie[serie.index > cutoff]

    # Naive
    naive = pd.Series(
        {d: monthly_means[d.month] for d in test.index},
        dtype=float
    )

    # Prophet
    future   = model_p.make_future_dataframe(periods=12, freq="MS")
    forecast = model_p.predict(future)
    fc_test   = forecast[forecast["ds"] > cutoff].copy().reset_index(drop=True)
    fc_test   = fc_test.iloc[:len(test)]
    prophet       = pd.Series(fc_test["yhat"].clip(lower=0).values, index=test.index)
    prophet_lower = pd.Series(fc_test["yhat_lower"].clip(lower=0).values, index=test.index)
    prophet_upper = pd.Series(fc_test["yhat_upper"].values, index=test.index)

    # XGBoost
    all_feat = build_features(serie)
    X_test   = all_feat[all_feat.index > cutoff].drop(columns="y")
    xgb_p    = pd.Series(
        model_x.predict(X_test).clip(0),
        index=X_test.index
    )

    return test, naive, prophet, prophet_lower, prophet_upper, xgb_p


def calcular_metricas(real, pred, nombre):
    """Calcula MAPE, RMSE y Bias para un modelo."""
    mape = mean_absolute_percentage_error(real, pred) * 100
    rmse = np.sqrt(mean_squared_error(real, pred))
    bias = (pred - real).mean()
    return {"Modelo": nombre, "MAPE %": round(mape,1),
            "RMSE uds": int(round(rmse)), "Bias uds": int(round(bias))}


def calcular_coste_economico(real, pred, precio, c_stockout, c_overstock):
    """Calcula el coste económico anual de los errores de forecast."""
    err = pred - real
    coste_stockout  = err.clip(upper=0).abs() * precio * c_stockout
    coste_overstock = err.clip(lower=0)       * precio * c_overstock
    return (coste_stockout.sum() + coste_overstock.sum())


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Controles del usuario
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(f"""
    <div style="background:{VERDE};border-radius:10px;padding:16px 18px;margin-bottom:20px">
        <p style="color:{ROSA};font-size:10px;font-weight:700;text-transform:uppercase;
                  letter-spacing:0.1em;margin:0 0 4px">Seid Lab</p>
        <p style="color:white;font-size:16px;font-weight:700;margin:0">Demand Forecasting</p>
        <p style="color:#a8c8bf;font-size:12px;margin:4px 0 0">Dashboard interactivo</p>
    </div>
    """, unsafe_allow_html=True)

    df_raw   = cargar_datos()
    productos = df_raw["product"].unique().tolist()

    st.subheader("Configuración")

    producto = st.selectbox(
        "Producto",
        productos,
        help="Selecciona el SKU que quieres analizar"
    )

    cutoff = st.select_slider(
        "Fin del entrenamiento",
        options=["2022-12-01", "2023-06-01", "2023-12-01"],
        value="2023-12-01",
        help="Los datos anteriores se usan para entrenar; los posteriores para evaluar."
    )

    st.subheader("Parámetros económicos")

    precio_override = st.number_input(
        "Precio unitario (€)",
        min_value=5.0, max_value=100.0,
        value=float(df_raw[df_raw["product"]==producto]["price_eur"].iloc[0]),
        step=0.5,
        help="Precio de venta al canal farmacia"
    )

    c_stockout = st.slider(
        "Coste stockout (× precio)",
        min_value=1.0, max_value=3.0, value=1.5, step=0.1,
        help="Multiplicador por unidad no servida"
    )

    c_overstock = st.slider(
        "Coste overstock (× precio)",
        min_value=0.1, max_value=1.0, value=0.3, step=0.1,
        help="Multiplicador por unidad sobrecomprada"
    )

    st.caption("Proyecto técnico para la posición de Demand Planner en Seid Lab.")

# ══════════════════════════════════════════════════════════════════════════════
# CONTENIDO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

# Header
st.markdown(f"""
<div class="main-header">
    <h1>💊 Seid Lab — Demand Forecasting Intelligence</h1>
    <p>Forecasting de demanda para el canal farmacia español · Modelos: Naive · Prophet · XGBoost</p>
</div>
""", unsafe_allow_html=True)

# Preparar serie del producto seleccionado
serie = (
    df_raw[df_raw["product"] == producto]
    .set_index("date")["units"]
    .sort_index()
    .rename("units")
)

# Entrenar y predecir (con cache)
with st.spinner(f"Entrenando modelos para {producto}..."):
    monthly_means, model_p, model_x = entrenar_modelos(serie, cutoff)
    test, naive, prophet, p_lower, p_upper, xgb_p = predecir(
        serie, cutoff, monthly_means, model_p, model_x
    )

# ── Métricas KPI ──────────────────────────────────────────────────────────────
m_naive   = calcular_metricas(test, naive,   "Naive")
m_prophet = calcular_metricas(test, prophet, "Prophet")
m_xgb     = calcular_metricas(test, xgb_p,  "XGBoost")

coste_naive   = calcular_coste_economico(test, naive,   precio_override, c_stockout, c_overstock)
coste_prophet = calcular_coste_economico(test, prophet, precio_override, c_stockout, c_overstock)
coste_xgb     = calcular_coste_economico(test, xgb_p,  precio_override, c_stockout, c_overstock)
ahorro        = coste_naive - coste_prophet

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <p class="metric-label">Prophet MAPE</p>
        <p class="metric-value">{m_prophet['MAPE %']}%</p>
        <p class="metric-sub">Error medio de predicción</p>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card" style="border-left-color:{VERDE}">
        <p class="metric-label">Prophet RMSE</p>
        <p class="metric-value">{m_prophet['RMSE uds']:,}</p>
        <p class="metric-sub">Unidades de error típico/mes</p>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card" style="border-left-color:{AMBER}">
        <p class="metric-label">Coste Prophet/año</p>
        <p class="metric-value">{coste_prophet:,.0f}€</p>
        <p class="metric-sub">Stockout + overstock estimado</p>
    </div>""", unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card" style="border-left-color:#4338CA">
        <p class="metric-label">Ahorro vs manual</p>
        <p class="metric-value">{ahorro:,.0f}€</p>
        <p class="metric-sub">Prophet vs baseline naive</p>
    </div>""", unsafe_allow_html=True)

# ── Gráfico principal: forecast ───────────────────────────────────────────────
st.markdown(f"### Forecast 2024 — {producto}")

train_serie = serie[serie.index <= cutoff]

fig = go.Figure()

# Historia (train)
fig.add_trace(go.Scatter(
    x=train_serie.index, y=train_serie.values,
    name="Historia (train)", mode="lines",
    line=dict(color="#CCCCCC", width=1.5),
    opacity=0.7
))

# Real test
fig.add_trace(go.Scatter(
    x=test.index, y=test.values,
    name="Real 2024", mode="lines+markers",
    line=dict(color="#2C2C2C", width=2.5),
    marker=dict(size=6, color="#2C2C2C"),
))

# Naive
fig.add_trace(go.Scatter(
    x=test.index, y=naive.values,
    name=f"Naive (MAPE {m_naive['MAPE %']}%)",
    mode="lines+markers",
    line=dict(color=AMBER, width=1.5, dash="dash"),
    marker=dict(size=4, symbol="square"),
))

# Prophet + intervalo de confianza
x_ci = list(test.index.astype(str)) + list(test.index.astype(str)[::-1])
y_ci = list(p_upper.values.astype(float)) + list(p_lower.values.astype(float)[::-1])
fig.add_trace(go.Scatter(
    x=x_ci, y=y_ci,
    fill="toself", fillcolor="rgba(200,67,106,0.08)",
    line=dict(color="rgba(255,255,255,0)"),
    showlegend=False, name="IC Prophet"
))
fig.add_trace(go.Scatter(
    x=test.index, y=prophet.values,
    name=f"Prophet (MAPE {m_prophet['MAPE %']}%)",
    mode="lines+markers",
    line=dict(color=ROSA, width=2),
    marker=dict(size=5, symbol="triangle-up"),
))

# XGBoost
fig.add_trace(go.Scatter(
    x=test.index, y=xgb_p.values,
    name=f"XGBoost (MAPE {m_xgb['MAPE %']}%)",
    mode="lines+markers",
    line=dict(color=VERDE, width=2),
    marker=dict(size=5, symbol="diamond"),
))

fig.update_layout(
    plot_bgcolor="white",
    paper_bgcolor=WARM,
    font=dict(family="sans-serif", size=11, color="#2C2C2C"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    hovermode="x unified",
    margin=dict(l=0, r=0, t=40, b=0),
    yaxis=dict(tickformat=",", title="Unidades / mes"),
    xaxis=dict(title=""),
    height=420,
)

# Línea de corte train/test
fig.add_shape(
    type="line",
    x0=cutoff, x1=cutoff,
    y0=0, y1=1,
    xref="x", yref="paper",
    line=dict(color="#888", width=1, dash="dot"),
)
fig.add_annotation(
    x=cutoff, y=1,
    xref="x", yref="paper",
    text="Inicio test",
    showarrow=False,
    yanchor="bottom",
    font=dict(size=10, color="#888"),
)

st.plotly_chart(fig, use_container_width=True)

# ── Tabla de métricas ─────────────────────────────────────────────────────────
st.markdown("### Comparativa de métricas")

col_left, col_right = st.columns([1, 1])

with col_left:
    df_metrics = pd.DataFrame([m_naive, m_prophet, m_xgb])
    df_metrics["Coste €/año"] = [
        f"{coste_naive:,.0f}",
        f"{coste_prophet:,.0f}",
        f"{coste_xgb:,.0f}",
    ]

    def highlight_best(row):
        colors = [""] * len(row)
        return colors

    st.dataframe(
        df_metrics.style
            .highlight_min(subset=["MAPE %", "RMSE uds"], color="#E8F2EF")
            .format({"MAPE %": "{:.1f}%", "RMSE uds": "{:,}", "Bias uds": "{:+,}"}),
        use_container_width=True,
        hide_index=True,
    )

with col_right:
    # Gráfico de barras de MAPE
    fig_bar = go.Figure(go.Bar(
        x=["Naive", "Prophet", "XGBoost"],
        y=[m_naive["MAPE %"], m_prophet["MAPE %"], m_xgb["MAPE %"]],
        marker_color=[AMBER, ROSA, VERDE],
        text=[f"{v}%" for v in [m_naive["MAPE %"], m_prophet["MAPE %"], m_xgb["MAPE %"]]],
        textposition="outside",
    ))
    fig_bar.update_layout(
        plot_bgcolor="white", paper_bgcolor=WARM,
        yaxis=dict(title="MAPE %", range=[0, max(m_naive["MAPE %"], m_prophet["MAPE %"], m_xgb["MAPE %"])*1.3]),
        height=280, margin=dict(l=0,r=0,t=10,b=0),
        showlegend=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Impacto económico ─────────────────────────────────────────────────────────
st.markdown("### Impacto económico anual estimado")

err_prophet = prophet - test
coste_stockout_p  = err_prophet.clip(upper=0).abs() * precio_override * c_stockout
coste_overstock_p = err_prophet.clip(lower=0)       * precio_override * c_overstock

fig_eco = go.Figure()
meses = [d.strftime("%b") for d in test.index]

fig_eco.add_trace(go.Bar(
    name="Stockout", x=meses, y=coste_stockout_p.values,
    marker_color=ROSA, opacity=0.85
))
fig_eco.add_trace(go.Bar(
    name="Overstock", x=meses, y=coste_overstock_p.values,
    marker_color=VERDE, opacity=0.85
))

fig_eco.update_layout(
    barmode="group",
    plot_bgcolor="white", paper_bgcolor=WARM,
    yaxis=dict(title="Coste (€)", tickformat=","),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    height=300, margin=dict(l=0,r=0,t=30,b=0),
)
st.plotly_chart(fig_eco, use_container_width=True)

st.markdown(f"""
<div class="insight-box">
    <p>
    <strong>Interpretación:</strong> El modelo Prophet genera un coste total estimado de
    <strong>{coste_prophet:,.0f}€</strong> anuales en {producto}
    ({coste_stockout_p.sum():,.0f}€ en stockout + {coste_overstock_p.sum():,.0f}€ en overstock).
    Comparado con el baseline naive ({coste_naive:,.0f}€), esto supone un
    <strong>ahorro de {ahorro:,.0f}€/año</strong> solo en este SKU.
    Escalado al portfolio completo de ~30 productos, el impacto potencial es significativo.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<p style="text-align:center;color:#6B6B6B;font-size:12px">
    Proyecto técnico desarrollado para la posición de <strong>Demand Planner</strong> en Seid Lab ·
    Stack: Python · Prophet · XGBoost · Streamlit ·
    Datos sintéticos generados para demostración
</p>
""", unsafe_allow_html=True)
