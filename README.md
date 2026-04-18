# Seid Lab — Demand Forecasting System

Proyecto de forecasting de demanda desarrollado como demo técnica para la posición de
**Demand Planner** en [Seid Lab](https://lab-seid.com/), empresa farmacéutica española
especializada en salud femenina con más de 60 años de trayectoria.

## El problema

El canal farmacia tiene lead times de 4-8 semanas. Un Demand Planner necesita predecir
la demanda mensual por SKU con suficiente antelación para lanzar órdenes de compra.
Un error de forecasting se traduce directamente en:

- **Stockout** → ventas perdidas, daño a la relación con la farmacia
- **Overstock** → capital inmovilizado, riesgo de caducidad

## La solución

Sistema de forecasting que compara tres modelos sobre 6 productos reales de Seid Lab:

| Modelo | MAPE | Descripción |
|--------|------|-------------|
| Naive baseline | ~27% | Media histórica del mismo mes — el listón mínimo |
| **Prophet** ⭐ | **~7%** | Tendencia + estacionalidad + holidays españoles |
| XGBoost | ~13% | Gradient boosting con lag features |

**Prophet reduce el coste económico estimado en +600.000€/año** respecto al forecasting
manual (baseline naive) escalado al portfolio completo de ~30 SKUs.

## Dashboard interactivo

Lanzar el dashboard:

```bash
pip install -r requirements.txt
streamlit run dashboard_seid.py
```

El dashboard permite:
- Seleccionar cualquiera de los 6 productos del portfolio
- Ajustar el punto de corte train/test
- Modificar los parámetros de coste (stockout/overstock) en tiempo real
- Ver el impacto económico actualizado al momento

## Estructura del proyecto

```
ML_for_Demand_Forecasting_SEID/
├── dashboard_seid.py
├── requirements.txt
├── data/
│   ├── sales_seid.csv
│   └── predicciones_2024.csv
├── notebooks/
│   ├── Dia_01_Dataset_BRANDED.ipynb
│   ├── Dia_02_EDA.ipynb
│   ├── Dia_03_Modelos.ipynb
│   ├── Dia_04_Evaluacion.ipynb
│   └── Dia_05_Dashboard.ipynb
├── models/
│   ├── prophet_inofolic.pkl
│   └── xgboost_inofolic.json
└── outputs/
```

## Notebooks — el proyecto paso a paso

| Día | Contenido |
|-----|-----------|
| 1 | Dataset sintético con estacionalidad biológica real |
| 2 | EDA: heatmaps, descomposición STL, correlaciones |
| 3 | Entrenamiento Naive · Prophet · XGBoost |
| 4 | Evaluación formal e impacto económico en € |
| 5 | Dashboard Streamlit interactivo |

## Stack tecnológico

`Python` · `pandas` · `Prophet` · `XGBoost` · `scikit-learn` · `Streamlit` · `Plotly` · `seaborn` · `statsmodels`

---
*Datos sintéticos generados para demostración. Los patrones de estacionalidad
están calibrados a partir de conocimiento público del sector farma OTC español.*
