

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix
)

st.set_page_config(
    page_title="MA-Fusion PV Monitor",
    page_icon="☀️",
    layout="wide"
)

FAULTS = [
    "Healthy", "Soiling", "Partial shading",
    "String open-circuit", "Degradation"
]
SENSORS = [
    "voltage_v", "current_a",
    "irradiance_wm2", "temperature_c"
]

@st.cache_resource
def train_model():
    rng = np.random.default_rng(42)
    n = 5000
    y = rng.choice(FAULTS, n)
    irr = rng.uniform(300, 1000, n)
    temp = rng.uniform(20, 55, n)

    factors = {
        "Healthy": 1.0,
        "Soiling": 0.78,
        "Partial shading": 0.60,
        "String open-circuit": 0.12,
        "Degradation": 0.85
    }
    factor = np.array([factors[v] for v in y])

    voltage = 36 - 0.045 * (temp - 25)
    voltage += rng.normal(0, 1, n)
    voltage -= np.select(
        [y == "Partial shading",
         y == "String open-circuit",
         y == "Degradation"],
        [2, 12, 2.5], default=0
    )

    current = irr / 1000 * 9 * factor
    current += rng.normal(0, 0.25, n)
    current = np.maximum(current, 0.01)

    df = pd.DataFrame({
        "voltage_v": voltage,
        "current_a": current,
        "irradiance_wm2": irr,
        "temperature_c": temp,
        "fault": y
    })

    train, test = train_test_split(
        df, test_size=0.25, random_state=42,
        stratify=df["fault"]
    )

    medians = train[SENSORS].median()

    def features(frame):
        x = frame[SENSORS].copy()
        masks = x.notna().astype(int)
        masks.columns = [c + "_available" for c in SENSORS]
        x = x.fillna(medians)
        x["power_w"] = x["voltage_v"] * x["current_a"]
        x["expected_current_a"] = (
            x["irradiance_wm2"] / 1000 * 9
        )
        x["current_ratio"] = (
            x["current_a"] / (x["expected_current_a"] + 0.1)
        )
        return pd.concat([x, masks], axis=1)

    augmented = [train]
    for rate, mechanism in [
        (0.15, "MCAR"), (0.30, "MAR"), (0.30, "MNAR")
    ]:
        copy = train.copy()
        r = np.random.default_rng(
            int(rate * 1000) + len(mechanism)
        )
        for col in SENSORS:
            if mechanism == "MCAR":
                prob = np.full(len(copy), rate)
            elif mechanism == "MAR":
                prob = np.where(
                    copy["irradiance_wm2"] > 750,
                    min(rate * 1.5, 0.95), rate * 0.7
                )
            else:
                z = (
                    (copy[col] - copy[col].min()) /
                    (copy[col].max() - copy[col].min() + 1e-9)
                )
                prob = np.clip(rate * (0.3 + 1.4 * z), 0, 0.95)
            copy.loc[r.random(len(copy)) < prob, col] = np.nan
        augmented.append(copy)

    combined = pd.concat(augmented, ignore_index=True)
    model = RandomForestClassifier(
        n_estimators=150, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    model.fit(features(combined), combined["fault"])

    # Evaluate on unseen synthetic readings with 30% MCAR.
    test_missing = test.copy()
    r = np.random.default_rng(2026)
    for col in SENSORS:
        test_missing.loc[
            r.random(len(test_missing)) < 0.30, col
        ] = np.nan

    pred = model.predict(features(test_missing))
    score = f1_score(
        test["fault"], pred, average="macro"
    )
    report = classification_report(
        test["fault"], pred, labels=FAULTS,
        output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(
        test["fault"], pred, labels=FAULTS
    )
    return model, medians, score, report, matrix

def make_features(row, medians):
    x = row[SENSORS].copy()
    masks = x.notna().astype(int)
    masks.columns = [c + "_available" for c in SENSORS]
    x = x.fillna(medians)
    x["power_w"] = x["voltage_v"] * x["current_a"]
    x["expected_current_a"] = (
        x["irradiance_wm2"] / 1000 * 9
    )
    x["current_ratio"] = (
        x["current_a"] / (x["expected_current_a"] + 0.1)
    )
    return pd.concat([x, masks], axis=1)

def simulate_missing(row, mechanism, rate, seed=123):
    row = row.copy()
    rng = np.random.default_rng(seed)
    for col in SENSORS:
        if mechanism == "MCAR":
            prob = rate
        elif mechanism == "MAR":
            prob = rate * (
                1.5 if row["irradiance_wm2"] > 750 else 0.7
            )
        else:
            prob = rate * (
                0.3 + 1.4 * (
                    row[col] / max(abs(row[col]), 1) / 1
                )
            )
        if rng.random() < np.clip(prob, 0, 0.95):
            row[col] = np.nan
    return row

st.title("☀️ MA-Fusion: PV Fault Detection")
st.caption(
    "Missingness-aware AI research prototype | Synthetic data only"
)

with st.sidebar:
    st.header("Sensor readings")
    voltage = st.slider("Voltage (V)", 0.0, 50.0, 34.0)
    current = st.slider("Current (A)", 0.0, 15.0, 5.2)
    irradiance = st.slider("Irradiance (W/m²)", 0.0, 1200.0, 800.0)
    temperature = st.slider("Temperature (°C)", -10.0, 80.0, 38.0)

    st.subheader("Missing sensor readings")
    missing_v = st.checkbox("Voltage unavailable")
    missing_i = st.checkbox("Current unavailable")
    missing_g = st.checkbox("Irradiance unavailable")
    missing_t = st.checkbox("Temperature unavailable")

    mechanism = st.selectbox(
        "Additional missingness mechanism", ["MCAR", "MAR", "MNAR"]
    )
    rate = st.slider("Additional missingness rate", 0.0, 0.6, 0.0, 0.05)
    diagnose = st.button("Diagnose PV condition", type="primary")

model, medians, macro_f1, report, matrix = train_model()

tab1, tab2, tab3 = st.tabs([
    "Fault diagnosis", "Model evaluation", "About"
])

with tab1:
    st.subheader("Sensor status")
    row = pd.Series({
        "voltage_v": np.nan if missing_v else voltage,
        "current_a": np.nan if missing_i else current,
        "irradiance_wm2": np.nan if missing_g else irradiance,
        "temperature_c": np.nan if missing_t else temperature
    })

    sample = row.copy()
    if rate > 0:
        sample = simulate_missing(sample, mechanism, rate)

    status = pd.DataFrame({
        "Sensor": SENSORS,
        "Reading": [sample[c] for c in SENSORS],
        "Status": [
            "Missing" if pd.isna(sample[c]) else "Available"
            for c in SENSORS
        ]
    })
    st.dataframe(status, use_container_width=True)

    if diagnose:
        row_df = pd.DataFrame([sample])
        x = make_features(row_df, medians)
        prediction = model.predict(x)[0]
        probabilities = model.predict_proba(x)[0]
        scores = pd.DataFrame({
            "Fault": model.classes_,
            "Model probability": probabilities
        }).sort_values("Model probability", ascending=False)

        st.subheader("Diagnosis result")
        st.metric("Predicted condition", prediction)
        st.warning(
            "Research simulation only. Predictions are not validated "
            "for real solar installations."
        )
        st.bar_chart(scores.set_index("Fault"))
        st.dataframe(scores, use_container_width=True)

        csv = status.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download sensor readings CSV",
            csv, "pv_sensor_readings.csv", "text/csv"
        )
    else:
        st.info("Adjust the inputs and click Diagnose PV condition.")

with tab2:
    st.subheader("Synthetic test-set evaluation")
    st.metric("Macro-F1 (30% MCAR test)", f"{macro_f1:.3f}")
    st.caption(
        "This score is generated by this app's synthetic-data experiment; "
        "it is not a field-validated performance result."
    )
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.round(3), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix)
    ax.set_xticks(range(len(FAULTS)), FAULTS, rotation=45, ha="right")
    ax.set_yticks(range(len(FAULTS)), FAULTS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)

with tab3:
    st.markdown("""
    ### Research objectives
    - Detect five simulated PV operating conditions.
    - Represent missing sensor values using availability masks.
    - Test robustness under MCAR, MAR and MNAR missingness.
    - Compare predictions using macro-F1 and class-level metrics.

    ### Limitations
    - Data and fault effects are synthetic and simplified.
    - This implementation is a prototype, not a complete validated
      implementation of the proposed MA-Fusion research architecture.
    - Real PV data, calibrated physics models and external validation
      are required before practical use.
    """)
