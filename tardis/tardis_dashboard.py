import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from pathlib import Path

HERE = Path(__file__).parent

st.set_page_config(
    page_title="TARDIS — Retards SNCF",
    layout="wide",
)

@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data/cleaned_dataset.csv", parse_dates=["date"])


@st.cache_resource
def load_model():
    return joblib.load(HERE / "notebooks/model.joblib")


df = load_data()
model_bundle = load_model()
model = model_bundle["model"]
encoders = model_bundle["encoders"]
FEATURES = model_bundle["features"]
CAT_COLS = model_bundle["cat_cols"]

st.sidebar.title("Filtres")

all_stations = sorted(df["departure_station"].dropna().unique())
selected_stations = st.sidebar.multiselect(
    "Gares de départ",
    all_stations,
    default=all_stations[:10],
)
year_range = st.sidebar.slider(
    "Période",
    int(df["year"].min()),
    int(df["year"].max()),
    (int(df["year"].min()), int(df["year"].max())),
)
service_filter = st.sidebar.multiselect(
    "Type de service",
    df["service"].unique().tolist(),
    default=df["service"].unique().tolist(),
)

mask = (
    df["departure_station"].isin(selected_stations)
    & df["year"].between(*year_range)
    & df["service"].isin(service_filter)
)
dff = df[mask]

st.title("TARDIS — Prédire les retards SNCF")
st.markdown(
    "Explorez les tendances des retards et prédisez le délai de votre prochain trajet."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Retard moyen",
    f"{dff['avg_delay_all_arrivals'].mean():.1f} min",
)
k2.metric(
    "Total circulations",
    f"{int(dff['planned_trains'].sum()):,}",
)
k3.metric(
    "Taux de ponctualité",
    f"{dff['punctuality_rate'].mean() * 100:.1f}%",
)
k4.metric(
    "Taux d'annulation",
    f"{dff['cancellation_rate'].mean() * 100:.2f}%",
)

st.divider()

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Distribution des retards à l'arrivée")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(
        dff["avg_delay_all_arrivals"].dropna(),
        bins=50,
        color="#2563EB",
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_xlabel("Retard moyen (minutes)")
    ax.set_ylabel("Observations")
    ax.set_title("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_b:
    st.subheader("Évolution mensuelle du retard moyen")
    monthly = dff.groupby("date")["avg_delay_all_arrivals"].mean().reset_index().sort_values("date")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(monthly["date"], monthly["avg_delay_all_arrivals"], color="#2563EB", linewidth=1.5)
    ax.fill_between(monthly["date"], monthly["avg_delay_all_arrivals"], alpha=0.15, color="#2563EB")
    ax.set_xlabel("")
    ax.set_ylabel("Retard moyen (min)")
    plt.xticks(rotation=30, fontsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

col_c, col_d = st.columns(2)

with col_c:
    st.subheader("Top 10 gares les plus retardées")
    top10 = (
        dff.groupby("departure_station")["avg_delay_all_arrivals"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(top10.index[::-1], top10.values[::-1], color="#140E6E", edgecolor="white")
    ax.set_xlabel("Retard moyen (min)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_d:
    st.subheader("Causes de retard (moyenne)")
    cause_cols = [
        "pct_external", "pct_infrastructure", "pct_traffic",
        "pct_rolling_stock", "pct_station_management", "pct_passenger_handling",
    ]
    cause_labels = [
        "Causes ext.", "Infrastructure", "Trafic",
        "Matériel roulant", "Gestion gare", "Voyageurs",
    ]
    cause_means = dff[cause_cols].mean().values
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(
        cause_labels,
        cause_means,
        color=sns.color_palette("Set2", len(cause_labels)),
        edgecolor="white",
    )
    for bar, val in zip(bars, cause_means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.2,
            f"{val:.1f}%",
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("% contribution")
    plt.xticks(rotation=20, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.divider()

st.subheader("Prédire le retard d'un trajet")
st.markdown(
    "Renseignez les paramètres du trajet pour obtenir une estimation du retard à l'arrivée."
)

all_departures = sorted(df["departure_station"].dropna().unique())
all_arrivals = sorted(df["arrival_station"].dropna().unique())
all_services = sorted(df["service"].dropna().unique())

p1, p2, p3 = st.columns(3)
dep = p1.selectbox("Gare de départ", all_departures, index=0)
arr = p2.selectbox("Gare d'arrivée", all_arrivals, index=1)
svc = p3.selectbox("Service", all_services, index=0)

p4, p5, p6 = st.columns(3)
month = p4.slider("Mois", 1, 12, 6)
year = p5.slider("Année", 2018, 2026, 2024)
duration = p6.number_input("Durée moyenne du trajet (min)", min_value=10, max_value=600, value=120)

p7, p8 = st.columns(2)
planned = p7.number_input("Trains planifiés", min_value=1, max_value=2000, value=300)
cancelled = p8.number_input("Trains annulés", min_value=0, max_value=500, value=5)


def get_season(m):
    if m in [12, 1, 2]:
        return "Winter"
    elif m in [3, 4, 5]:
        return "Spring"
    elif m in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


if st.button("Prédire le retard", type="primary"):
    input_data = {
        "service": svc,
        "departure_station": dep,
        "arrival_station": arr,
        "avg_travel_duration": duration,
        "planned_trains": planned,
        "cancelled_trains": cancelled,
        "month": month,
        "quarter": (month - 1) // 3 + 1,
        "year": year,
        "season": get_season(month),
        "cancellation_rate": cancelled / max(planned, 1),
        "pct_external": df["pct_external"].median(),
        "pct_infrastructure": df["pct_infrastructure"].median(),
        "pct_traffic": df["pct_traffic"].median(),
        "pct_rolling_stock": df["pct_rolling_stock"].median(),
        "pct_station_management": df["pct_station_management"].median(),
        "pct_passenger_handling": df["pct_passenger_handling"].median(),
    }

    row = pd.DataFrame([input_data])

    for col in CAT_COLS:
        le = encoders[col]
        val = row[col].astype(str).iloc[0]
        if val in le.classes_:
            row[col] = le.transform([val])[0]
        else:
            row[col] = 0

    prediction = model.predict(row[FEATURES])[0]
    prediction = max(0, prediction)

    if prediction < 5:
        color = "green"
        emoji = "✅"
        label = "Excellent — train très probablement à l'heure"
    elif prediction < 10:
        color = "orange"
        emoji = "⚠️"
        label = "Acceptable — léger retard possible"
    else:
        color = "red"
        emoji = "🔴"
        label = "Attention — retard significatif prévisible"

    st.markdown(
        f"""
        <div style='background:#F0F4FF;border-radius:12px;padding:24px;text-align:center;margin-top:16px'>
            <h2 style='color:{color};font-size:2.5rem;margin:0'>{emoji} {prediction:.1f} minutes</h2>
            <p style='font-size:1.1rem;color:#374151;margin-top:8px'>{label}</p>
            <p style='font-size:0.85rem;color:#6B7280;margin-top:4px'>
                Trajet : <b>{dep}</b> → <b>{arr}</b> | {svc} | {month:02d}/{year}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = model_bundle.get("metrics", {})
    if metrics:
        st.caption(
            f"Modèle : {model_bundle.get('model_name','?')} — "
            f"RMSE={metrics['rmse']:.2f} min | MAE={metrics['mae']:.2f} min | R²={metrics['r2']:.3f}"
        )

st.divider()
st.caption("TARDIS — SNCF Data Analysis Service · Projet Epitech · Données SNCF Open Data")
