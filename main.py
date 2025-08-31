# ==============================
# FarmWise - Smart Farming App Advanced
# ==============================

from __future__ import annotations
import os
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="FarmWise — Smart Farming Assistant",
    page_icon="🌾",
    layout="wide",
)

# ----------------------------
# Helper dataclasses
# ----------------------------
@dataclass
class EnergyInputs:
    current_soil_moisture: float
    crop_stage: str
    evapotranspiration_mm: float
    expected_rain_mm: float
    pump_flow_m3_per_h: float
    electricity_price_per_kwh: float
    pump_kw: float
    area_hectares: float
    target_moisture: float

# ----------------------------
# Sidebar - Upload avec clarification
# ----------------------------
st.sidebar.header("⚙️ Charger vos datasets")
st.sidebar.markdown("""
**Instructions pour l'upload :** - **Yield Dataset (CSV)** : doit contenir `Area`, `Country`, `Item`, `Year`, `hg/ha_yield`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`. 
- **Sensor Dataset (CSV)** : `date`, `air_temp_c`, `soil_moisture_%`, `evapotranspiration_mm`, `rain_mm`, `energy_kwh`. 
- **Market Dataset (CSV)** : `date`, `market_price_per_kg`.
""")

yield_file = st.sidebar.file_uploader("Upload Yield Dataset", type=["csv"])
sensor_file = st.sidebar.file_uploader("Upload Sensor Dataset", type=["csv"])
market_file = st.sidebar.file_uploader("Upload Market Dataset", type=["csv"])

def load_csv(file, required_cols: List[str], default_df=None):
    if file is not None:
        df = pd.read_csv(file)
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.sidebar.error(f"⚠️ Colonnes manquantes: {missing}")
        return df
    else:
        return default_df

# Default datasets
dates = pd.date_range(end=datetime.today(), periods=30)
sensor_df_default = pd.DataFrame({
    "date": dates,
    "air_temp_c": np.random.uniform(15,25,30),
    "soil_moisture_%": np.random.uniform(40,70,30),
    "evapotranspiration_mm": np.random.uniform(2,5,30),
    "rain_mm": np.random.uniform(0,10,30),
    "energy_kwh": np.random.uniform(40,80,30)
})
market_df_default = pd.DataFrame({"date": dates, "market_price_per_kg": np.random.uniform(1.5,3.0,30)})
yield_df_default = pd.read_csv("Yield_df.csv") if "Yield_df.csv" in os.listdir() else pd.DataFrame()

sensor_df = load_csv(sensor_file, ["date","air_temp_c","soil_moisture_%","evapotranspiration_mm","rain_mm","energy_kwh"], sensor_df_default)
market_df = load_csv(market_file, ["date","market_price_per_kg"], market_df_default)
df_yield = load_csv(yield_file, ["Area","Country","Item","Year","hg/ha_yield","average_rain_fall_mm_per_year","pesticides_tonnes","avg_temp"], yield_df_default)

# Parse dates
for df in [sensor_df, market_df]:
    if not df.empty and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors='coerce')

# ----------------------------
# Energy Optimization logic
# ----------------------------
CROP_STAGE_COEFF = {"seedling":0.7,"vegetative":1.0,"flowering":1.2,"fruiting":1.1}

def irrigation_need_mm(evapotranspiration_mm: float, crop_stage: str) -> float:
    k = CROP_STAGE_COEFF.get(crop_stage,1.0)
    return max(evapotranspiration_mm * k,0)

def irrigation_recommendation(inputs: EnergyInputs) -> Tuple[float,float,float]:
    gap_mm = max((inputs.target_moisture - inputs.current_soil_moisture)*0.5,0)
    base_need = irrigation_need_mm(inputs.evapotranspiration_mm, inputs.crop_stage)
    net_need_mm = max(base_need + gap_mm - inputs.expected_rain_mm,0)
    volume_m3 = net_need_mm * inputs.area_hectares * 10
    hours = volume_m3 / max(inputs.pump_flow_m3_per_h, 0.0001)
    energy_kwh = inputs.pump_kw * hours
    cost = energy_kwh * inputs.electricity_price_per_kwh
    return net_need_mm,hours,cost

# ----------------------------
# Yield forecasting logic
# ----------------------------
TARGET = "hg/ha_yield"
FEATURES = ["average_rain_fall_mm_per_year","pesticides_tonnes","avg_temp"]

def train_yield_model_new(df):
    df_clean = df.dropna(subset=FEATURES+[TARGET])
    X = df_clean[FEATURES].values
    y = df_clean[TARGET].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LinearRegression()
    model.fit(X_scaled, y)
    preds = model.predict(X_scaled)
    metrics = {"r2": r2_score(y,preds),"mae": mean_absolute_error(y,preds)}
    return model, metrics, scaler

def predict_yield_new(model, df, scaler):
    X = df[FEATURES].fillna(method="ffill").fillna(method="bfill").values
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)

def suggest_sell_window(market_df, horizon_days=14):
    if market_df.empty or len(market_df) < 14:
        return None, None, None
    df = market_df.sort_values("date").copy()
    df["ma7"] = df["market_price_per_kg"].rolling(7,min_periods=1).mean()
    df["ma14"] = df["market_price_per_kg"].rolling(14,min_periods=1).mean()
    future = df.tail(horizon_days)
    best_idx = future["market_price_per_kg"].idxmax()
    best_date = pd.to_datetime(df.loc[best_idx,"date"])
    start = (best_date - pd.Timedelta(days=2)).to_pydatetime()
    end = (best_date + pd.Timedelta(days=2)).to_pydatetime()
    best_price = float(df.loc[best_idx,"market_price_per_kg"])
    return pd.Timestamp(start), pd.Timestamp(end), best_price

# ----------------------------
# Header
# ----------------------------
st.title("🌾 FarmWise — Smart Farming Assistant (Advanced)")
st.markdown("""
**Objectifs Business** :
1. Réduction coûts énergétiques via irrigation intelligente. 
2. Prévision rendement & conseil vente selon prix marché.
""")
st.divider()

# ----------------------------
# Tabs
# ----------------------------
tab_dash, tab_energy, tab_yield, tab_other = st.tabs([
    "📊 Dashboard",
    "⚡ Energy Optimization",
    "📈 Yield & Market",
    "🧰 Extras"
])

# ----------------------------
# Dashboard Tab
# ----------------------------
with tab_dash:
    st.subheader("Aperçu capteurs & marché")
    if not sensor_df.empty:
        latest = sensor_df.sort_values("date").iloc[-1]
        k1,k2,k3,k4 = st.columns(4)
        k1.metric("🌡 Température", f"{latest['air_temp_c']:.1f} °C")
        k2.metric("💧 Humidité sol", f"{latest['soil_moisture_%']:.1f} %")
        k3.metric("☔ Pluie", f"{latest['rain_mm']:.1f} mm")
        k4.metric("⚡ Énergie", f"{latest['energy_kwh']:.1f} kWh")
        fig = px.line(sensor_df, x="date", y=["air_temp_c","soil_moisture_%","evapotranspiration_mm","rain_mm"], 
                      labels={"value":"Valeur","variable":"Mesure"}, title="Historique capteurs")
        st.plotly_chart(fig,use_container_width=True)
    if not market_df.empty:
        figp = px.line(market_df, x="date", y="market_price_per_kg", title="Prix marché ($/kg)")
        st.plotly_chart(figp,use_container_width=True)

# ----------------------------
# Energy Optimization Tab
# ----------------------------
with tab_energy:
    st.subheader("Recommandation irrigation / coût énergétique")
    if sensor_df.empty:
        st.warning("Dataset capteurs requis")
    else:
        last = sensor_df.sort_values("date").iloc[-1]
        c1,c2,c3 = st.columns(3)
        with c1:
            current_soil = st.slider("Humidité sol actuelle (%)",0.0,100.0,float(last["soil_moisture_%"]))
            evap = st.number_input("Évapotranspiration (mm/jour)",value=float(last["evapotranspiration_mm"]),step=0.1)
            expected_rain = st.number_input("Pluie attendue (mm/24h)",value=float(last["rain_mm"]),step=0.1)
        with c2:
            crop_stage = st.selectbox("Stade culture", list(CROP_STAGE_COEFF.keys()), index=1)
            target_moist = st.slider("Cible humidité sol (%)",10.0,90.0,60.0)
            area_ha = st.number_input("Surface (hectares)",value=1.0,step=0.1)
        with c3:
            pump_flow = st.number_input("Débit pompe (m³/h)",value=20.0,step=1.0)
            pump_kw = st.number_input("Puissance pompe (kW)",value=5.0,step=0.5)
            elec_price = st.number_input("Prix électricité ($/kWh)",value=0.15,step=0.01)

        inputs = EnergyInputs(
            current_soil_moisture=current_soil,
            crop_stage=crop_stage,
            evapotranspiration_mm=evap,
            expected_rain_mm=expected_rain,
            pump_flow_m3_per_h=pump_flow,
            electricity_price_per_kwh=elec_price,
            pump_kw=pump_kw,
            area_hectares=area_ha,
            target_moisture=target_moist
        )
        need_mm,hours,cost = irrigation_recommendation(inputs)
        k1,k2,k3 = st.columns(3)
        k1.metric("Eau à appliquer (mm)", f"{need_mm:.1f}")
        k2.metric("Durée pompe (h)", f"{hours:.2f}")
        k3.metric("Coût estimé ($)", f"{cost:.2f}")

# ----------------------------
# Yield & Market Tab (Corrected and Completed)
# ----------------------------
with tab_yield:
    st.subheader("Prévision rendement & comparaison multi-cultures")
    if df_yield.empty:
        st.warning("Dataset Yield requis pour cette section.")
    else:
        crops_selected = st.multiselect("Choisir cultures à comparer", df_yield['Item'].unique(), default=["Maize", "Wheat"])
        if crops_selected:
            fig_yield = go.Figure()
            for crop in crops_selected:
                df_crop = df_yield[df_yield['Item']==crop]
                fig_yield.add_trace(go.Scatter(
                    x=df_crop['Year'],
                    y=df_crop['hg/ha_yield'],
                    mode='markers',
                    name=crop
                ))
            fig_yield.update_layout(
                title="Rendement annuel par culture (hg/ha)",
                xaxis_title="Année",
                yaxis_title="Rendement (hg/ha)"
            )
            st.plotly_chart(fig_yield, use_container_width=True)

    st.subheader("Prévision de rendement basée sur les conditions")
    if df_yield.empty:
        st.warning("Dataset Yield requis pour la prévision.")
    else:
        st.markdown("Entrez les conditions pour la prévision de rendement :")
        c1, c2, c3 = st.columns(3)
        with c1:
            avg_rain = st.number_input("Pluie moyenne annuelle (mm)", value=df_yield['average_rain_fall_mm_per_year'].mean())
        with c2:
            pesticides = st.number_input("Pesticides (tonnes)", value=df_yield['pesticides_tonnes'].mean())
        with c3:
            avg_temp = st.number_input("Température moyenne (°C)", value=df_yield['avg_temp'].mean())
        
        # Train and predict
        model, _, scaler = train_yield_model_new(df_yield)
        input_df = pd.DataFrame([[avg_rain, pesticides, avg_temp]], columns=FEATURES)
        predicted_yield = predict_yield_new(model, input_df, scaler)[0]
        
        st.info(f"Rendement prévu: **{predicted_yield:.2f} hg/ha**")

    st.subheader("Suggestion de fenêtre de vente")
    if market_df.empty:
        st.warning("Dataset marché requis pour cette section.")
    else:
        start, end, price = suggest_sell_window(market_df)
        if start and end and price:
            st.success(f"""
            La meilleure fenêtre de vente basée sur les prix des 14 derniers jours est **entre le {start.strftime('%d %b')} et le {end.strftime('%d %b')}.**
            Le prix le plus élevé prévu dans cette période est de **{price:.2f} $/kg.**
            """)
        else:
            st.info("Pas assez de données pour suggérer une fenêtre de vente.")

# ----------------------------
# Extras Tab (Corrected and Completed)
# ----------------------------
with tab_other:
    st.subheader("Performances du Modèle & Informations")
    st.markdown("### Modèle de Prévision de Rendement")
    
    if df_yield.empty:
        st.warning("Le dataset Yield est manquant.")
    else:
        # Train model to get metrics
        try:
            _, metrics, _ = train_yield_model_new(df_yield)
            st.info(f"""
            Le modèle de régression linéaire a été entraîné pour prédire le rendement. 
            Ses performances sur les données d'entraînement sont :
            - **Coefficient de détermination (R²)** : {metrics['r2']:.4f}
            - **Erreur absolue moyenne (MAE)** : {metrics['mae']:.2f} hg/ha
            """)
        except Exception as e:
            st.error(f"Erreur lors de l'entraînement du modèle : {e}")

    st.markdown("### À propos de l'application")
    st.write("""
    Cette application est conçue pour aider les agriculteurs à prendre des décisions éclairées. 
    Elle fournit des outils pour :
    - **Optimiser l'irrigation** : Calculer la quantité d'eau et le coût énergétique requis en fonction des conditions du sol et des prévisions météorologiques.
    - **Prévoir le rendement** : Utiliser un modèle de machine learning pour estimer le rendement des cultures en fonction de facteurs comme la pluie, les pesticides et la température.
    - **Analyser le marché** : Identifier la meilleure période pour vendre les récoltes en analysant l'historique des prix du marché.
    """)
    st.markdown("---")
    st.write("Développé avec Streamlit, Plotly, et Scikit-learn.")
