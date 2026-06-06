# advanced_crop_predictor_ga.py
# Advanced Unified Crop Disease Predictor (Streamlit + RF + GA)

import streamlit as st
import requests
import pandas as pd
import numpy as np
import random
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pathlib import Path



# ----------------------------
# PAGE CONFIG (Light Theme)
# ----------------------------
st.set_page_config(
    page_title="Advanced Crop Disease Predictor (RF + GA)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# CUSTOM STYLE FIXES
# ----------------------------
st.markdown(
    """
    <style>
    /* Sidebar background */
    section[data-testid="stSidebar"] {
        background-color: #f9f9f9 !important;
        color: black !important;
    }

    /* Fix text color inside selectbox and input */
    div[data-baseweb="select"] div {
        background-color: white !important;
        color: black !important;
    }
    div[data-baseweb="input"] input {
        background-color: white !important;
        color: black !important;
    }

    /* Button styling */
    div.stButton > button {
        background-color: #28a745 !important; /* Green */
        color: white !important;
        font-weight: bold;
        border-radius: 8px;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #218838 !important;
        color: white !important;
    }

    /* Expander header styling */
    summary {
        font-weight: bold;
        color: #007bff !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# CONFIG
# ----------------------------
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API_KEY")

 # replace with your API key
st.sidebar.write("API Key Loaded:", API_KEY is not None)

MODEL_PATH = Path("rf_disease_model.joblib")
COLS_PATH = Path("model_columns.joblib")

# ----------------------------
# Utility: Fetch weather
# ----------------------------
def get_weather(city_name):
    if not API_KEY or "YOUR" in API_KEY:
        return {"Error": "No API key set. Replace API_KEY in script."}
    base = "http://api.openweathermap.org/data/2.5/weather"
    params = {"q": city_name, "appid": API_KEY, "units": "metric"}
    try:
        r = requests.get(base, params=params, timeout=10)
        data = r.json()
    except Exception as e:
        return {"Error": f"Request failed: {e}"}
    if data.get("cod") != 200:
        return {"Error": data.get("message", "City not found")}
    main = data.get("main", {})
    wind = data.get("wind", {})
    weather = data.get("weather", [{}])[0]
    return {
        "Temperature": main.get("temp"),
        "Humidity": main.get("humidity"),
        "Wind": wind.get("speed", 0.0),
        "Condition": weather.get("main", "Unknown"),
        "Description": weather.get("description", "")
    }

# ----------------------------
# Crops list
# ----------------------------
CROPS = [
    "Wheat", "Rice", "Maize", "Sugarcane", "Cotton", "Banana", "Chilli",
    "Soyabean", "Groundnut", "Potato", "Tomato", "Corn", "Sunflower",
    "Grapes", "Cucumber", "Chickpea", "Garlic", "Watermelon", "Pineapple",
    "Mango", "Onion", "Mustard", "Pea", "Barley", "Jowar", "Ragi",
    "Turmeric", "Cardamom", "Coffee", "Tea", "Rubber", "Jute", "Sesame",
    "Millet", "Lentil", "Kidney Bean", "Black Gram", "Green Gram", "Orange", "Apple"
]

# ----------------------------
# Synthetic dataset generator
# ----------------------------
def generate_synthetic_dataset(n_samples=50000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    seasons = ["Winter","Summer","Monsoon","Spring","Autumn"]
    conditions = ["Clear","Clouds","Rain"]
    times = ["Morning","Afternoon","Evening","Night"]
    growth_stages = ["Seedling","Vegetative","Flowering","Fruiting","Maturity"]

    rows = []
    for _ in range(n_samples):
        crop = random.choice(CROPS)
        season = random.choice(seasons)
        condition = random.choice(conditions)
        time_of_day = random.choice(times)
        stage = random.choice(growth_stages)
        temp = random.randint(12, 40)
        humidity = random.randint(25, 95)
        wind = round(random.uniform(0.3, 8.0), 1)

        if (humidity > 75 and 18 <= temp <= 32 and condition in ["Rain","Clouds"]) or (stage in ["Flowering","Fruiting"] and humidity>80):
            risk = "High"
        elif humidity > 55 or (temp>32 and humidity>45):
            risk = "Medium"
        else:
            risk = "Low"

        rows.append([crop, season, condition, time_of_day, stage, temp, humidity, wind, risk])

    df = pd.DataFrame(rows, columns=["Crop","Season","Condition","Time","GrowthStage","Temperature","Humidity","Wind","Risk"])
    return df

# ----------------------------
# Preprocess dataset
# ----------------------------
def preprocess_df(df):
    cat_cols = ["Crop","Season","Condition","Time","GrowthStage"]
    num_cols = ["Temperature","Humidity","Wind"]
    df_dum = pd.get_dummies(df[cat_cols].astype(str))
    X = pd.concat([df_dum.reset_index(drop=True), df[num_cols].reset_index(drop=True)], axis=1)
    return X

# ----------------------------
# Train RF model
# ----------------------------
def train_and_save_model(df, n_estimators=150, max_depth=12, random_state=42):
    X = preprocess_df(df)
    y = df["Risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=random_state, stratify=y)
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    joblib.dump(rf, MODEL_PATH)
    joblib.dump(list(X.columns), COLS_PATH)
    return rf, acc, X.columns

# ----------------------------
# GA Optimizer for RF
# ----------------------------
def optimize_rf_with_ga(df, generations=5, population_size=6, random_state=42, st_container=None):
    random.seed(random_state)
    np.random.seed(random_state)

    X = preprocess_df(df)
    y = df["Risk"]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)

    param_space = {
        "n_estimators": [50, 100, 150, 200, 300],
        "max_depth": [5, 8, 12, 15, 20],
        "min_samples_split": [2, 4, 6, 8]
    }

    def create_individual():
        return {
            "n_estimators": random.choice(param_space["n_estimators"]),
            "max_depth": random.choice(param_space["max_depth"]),
            "min_samples_split": random.choice(param_space["min_samples_split"])
        }

    def fitness(individual):
        rf = RandomForestClassifier(
            n_estimators=individual["n_estimators"],
            max_depth=individual["max_depth"],
            min_samples_split=individual["min_samples_split"],
            random_state=random_state,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        preds = rf.predict(X_val)
        return accuracy_score(y_val, preds)

    population = [create_individual() for _ in range(population_size)]
    progress = st_container.progress(0) if st_container else None

    for gen in range(generations):
        scored = [(fitness(ind), ind) for ind in population]
        scored.sort(reverse=True, key=lambda x: x[0])
        best_acc, best_params = scored[0]

        if st_container:
            st_container.text(f"Gen {gen+1}: Best Acc {best_acc:.3f} with {best_params}")
            progress.progress((gen+1)/generations)

        parents = [ind for _, ind in scored[:population_size//2]]
        children = []
        while len(children) < population_size - len(parents):
            p1, p2 = random.sample(parents, 2)
            child = {
                "n_estimators": random.choice([p1["n_estimators"], p2["n_estimators"]]),
                "max_depth": random.choice([p1["max_depth"], p2["max_depth"]]),
                "min_samples_split": random.choice([p1["min_samples_split"], p2["min_samples_split"]])
            }
            if random.random() < 0.2:
                child["n_estimators"] = random.choice(param_space["n_estimators"])
            children.append(child)
        population = parents + children

    best_acc, best_params = max([(fitness(ind), ind) for ind in population], key=lambda x: x[0])
    final_model = RandomForestClassifier(**best_params, random_state=random_state, n_jobs=-1)
    final_model.fit(X, y)

    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(list(X.columns), COLS_PATH)

    print(f"DEBUG: GA optimization completed. Best params: {best_params}, Acc: {best_acc}")
    st.sidebar.write("Dataset size used for training:", len(df))

    return final_model, best_params, best_acc

# ----------------------------
# Load or train model
# ----------------------------
@st.cache_data(show_spinner=False)
def load_or_train(n_samples=50000):
    if MODEL_PATH.exists() and COLS_PATH.exists():
        rf = joblib.load(MODEL_PATH)
        cols = joblib.load(COLS_PATH)
        print("DEBUG: Loaded existing model from disk.")
        return rf, cols, None
    else:
        df = generate_synthetic_dataset(n_samples)
        rf, acc, cols = train_and_save_model(df)
        print(f"DEBUG: Trained new model with dataset of size {len(df)}")
        st.sidebar.write("Dataset size used for training:", len(df))
        return rf, list(cols), acc

# ----------------------------
# Smart Recommendations
# ----------------------------
def dynamic_recommendation_advanced(crop, risk, season, time_of_day, condition, growth_stage, temp, humidity):
    tips = []

    # Crop-specific advice
    crop_tips = {
        "Wheat": "🌾 Watch for rust and smut; avoid excess irrigation.",
        "Rice": "🌱 Ensure good drainage in monsoon; watch for blast and sheath blight.",
        "Maize": "🌽 Rotate crops; monitor for stem borer and ear rot.",
        "Sugarcane": "🍬 Prevent waterlogging; monitor red rot and smut.",
        "Cotton": "🧵 Scout for bollworms; manage spacing to reduce humidity.",
        "Banana": "🍌 Prevent Panama wilt; use clean suckers.",
        "Chilli": "🌶 Monitor for leaf curl virus; avoid thrips & mites.",
        "Potato": "🥔 Late blight risk in humidity; avoid overhead irrigation.",
        "Tomato": "🍅 Maintain airflow; remove infected leaves; watch for early/late blight.",
        "Onion": "🧅 Neck rot common in humidity; avoid water stagnation.",
        "Mango": "🥭 Powdery mildew & anthracnose risk; prune infected parts.",
        "Apple": "🍎 Apple scab risk in cool/wet; prune & spray fungicides.",
        "Tea": "🍵 Watch for blister blight; ensure canopy aeration.",
        "Coffee": "☕ Monitor for coffee rust; prune for airflow.",
        "Groundnut": "🥜 Aflatoxin risk if pods wet; ensure drainage.",
        "Soyabean": "🌱 Watch for rust; rotate with cereals."
    }
    if crop in crop_tips:
        tips.append(crop_tips[crop])
    else:
        tips.append("✅ Maintain hygiene, use resistant varieties, and rotate crops.")

    # Risk-based urgency
    if risk == "High":
        tips.append("⚠ HIGH RISK — Immediate fungicide or pesticide action required. Monitor daily.")
    elif risk == "Medium":
        tips.append("⚠ MEDIUM RISK — Take preventive sprays and scout 2–3 times/week.")
    else:
        tips.append("✅ LOW RISK — Good practices sufficient; monitor weekly.")

    # Season advice
    if season == "Monsoon":
        tips.append("🌧 Monsoon — drainage crucial, avoid waterlogging, fungal diseases peak now.")
    elif season == "Summer":
        tips.append("☀ Summer — irrigate early morning/evening; mulch for soil moisture.")
    elif season == "Winter":
        tips.append("❄ Winter — protect seedlings from frost; avoid night irrigation.")
    elif season == "Spring":
        tips.append("🌼 Spring — pests thrive; intensify scouting.")
    elif season == "Autumn":
        tips.append("🍂 Autumn — watch for late fungal diseases, prepare for harvest.")

    # Weather condition
    if "Rain" in condition:
        tips.append("🌧 Rainy — high fungal risk, spray only post-rain.")
    elif "Cloud" in condition:
        tips.append("☁ Cloudy — humidity persists; inspect leaves closely.")
    elif "Clear" in condition:
        tips.append("☀ Clear — favorable for spraying & irrigation.")

    # Time of day
    if time_of_day == "Morning":
        tips.append("🌅 Morning — best time for irrigation & spraying.")
    elif time_of_day == "Afternoon":
        tips.append("🌞 Afternoon — avoid sprays; evaporation losses high.")
    elif time_of_day == "Evening":
        tips.append("🌇 Evening — irrigate if dry; avoid late spraying.")
    elif time_of_day == "Night":
        tips.append("🌙 Night — avoid irrigation; leaf wetness invites fungi.")

    # Growth stage
    if growth_stage == "Seedling":
        tips.append("🌱 Seedling — seed treatment critical; nursery hygiene needed.")
    elif growth_stage == "Vegetative":
        tips.append("🌿 Vegetative — apply balanced nutrition; watch early pests.")
    elif growth_stage == "Flowering":
        tips.append("🌸 Flowering — critical stage; protect blooms from fungal infection.")
    elif growth_stage == "Fruiting":
        tips.append("🍏 Fruiting — protect fruits from rot; avoid overhead irrigation.")
    elif growth_stage == "Maturity":
        tips.append("🌾 Maturity — reduce irrigation; prepare for harvest.")

    # Temp/humidity alerts
    if humidity and humidity > 80:
        tips.append("💧 Very high humidity — fungal outbreak likely. Preventive sprays recommended.")
    if temp and temp > 34:
        tips.append("🔥 High temperature — watch for heat stress & pests like mites.")
    if temp and temp < 15:
        tips.append("❄ Low temperature — frost damage possible. Use covers/protection.")

    tips.append("📞 Consult local agri-extension officers for tailored advice.")
    return tips

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🌾 Advanced Crop Disease Predictor (RF + GA)")
st.markdown("*Random Forest + Genetic Algorithm Optimization | Weather + Smart Recommendations*")

with st.sidebar:
    st.header("Inputs")
    city = st.text_input("City for weather", value="Bhopal")
    crop = st.selectbox("Crop", CROPS)
    season = st.selectbox("Season", ["Winter","Summer","Monsoon","Spring","Autumn"])
    time_of_day = st.selectbox("Time of day", ["Morning","Afternoon","Evening","Night"])
    growth_stage = st.selectbox("Growth stage", ["Seedling","Vegetative","Flowering","Fruiting","Maturity"])
    run = st.button("Predict Risk")

with st.spinner("Loading or training model..."):
    rf_model, model_cols, trained_acc = load_or_train(n_samples=50000)
if trained_acc:
    st.sidebar.success(f"Model trained (Acc: {trained_acc:.2f})")
else:
    st.sidebar.info("Loaded existing model.")

# ----------------------------
# Run Prediction
# ----------------------------
if run:
    st.header("1) Weather Data")
    weather = get_weather(city.strip())
    if "Error" in weather:
        st.error(f"Weather API error: {weather['Error']}")
        st.stop()

    col1, col2, col3 = st.columns(3)
    col1.metric("Temperature (°C)", weather["Temperature"])
    col2.metric("Humidity (%)", weather["Humidity"])
    col3.metric("Wind (m/s)", weather["Wind"])

    st.header("2) Model Prediction")
    input_df = pd.DataFrame([{
        "Crop": crop, "Season": season, "Condition": weather["Condition"], "Time": time_of_day,
        "GrowthStage": growth_stage, "Temperature": weather["Temperature"], "Humidity": weather["Humidity"],
        "Wind": weather["Wind"]
    }])

    input_dummies = pd.get_dummies(input_df[["Crop","Season","Condition","Time","GrowthStage"]].astype(str))
    X_input = pd.concat([input_dummies.reset_index(drop=True), input_df[["Temperature","Humidity","Wind"]].reset_index(drop=True)], axis=1)
    X_input = X_input.reindex(columns=model_cols, fill_value=0)

    proba = rf_model.predict_proba(X_input)[0]
    classes = rf_model.classes_
    prob_df = pd.DataFrame({"Risk": classes, "Probability": proba}).sort_values("Probability", ascending=False)

    # FIXED: show prediction % in text
    st.subheader("Prediction Probabilities")
    for _, row in prob_df.iterrows():
        st.write(f"- {row['Risk']} : {row['Probability']*100:.2f}%")

    # Contrast Bar Chart
    fig, ax = plt.subplots()
    ax.bar(prob_df["Risk"], prob_df["Probability"], color=["#28a745" if r=="Low" else "#ffc107" if r=="Medium" else "#dc3545" for r in prob_df["Risk"]])
    ax.set_ylabel("Probability")
    ax.set_xlabel("Risk Level")
    ax.set_title("Prediction Probabilities (Contrast Theme)")
    ax.set_ylim(0,1)
    for i, v in enumerate(prob_df["Probability"]):
        ax.text(i, v + 0.02, f"{v*100:.1f}%", ha="center", fontweight="bold")
    st.pyplot(fig)

    final_risk = classes[np.argmax(proba)]
    st.subheader(f"Predicted Risk: {final_risk} ({np.max(proba)*100:.2f}%)")

    st.header("3) Smart Recommendations")
    recs = dynamic_recommendation_advanced(crop, final_risk, season, time_of_day, weather["Condition"], growth_stage, weather["Temperature"], weather["Humidity"])
    for r in recs:
        st.write("- " + r)

# ----------------------------
# GA Optimization Section
# ----------------------------
with st.expander("🔄 Retrain with GA Optimization"):
    st.write("Run Genetic Algorithm to optimize Random Forest hyperparameters.")
    if st.button("Run GA Optimization"):
        with st.spinner("Optimizing with GA..."):
            df_new = generate_synthetic_dataset(50000)
            placeholder = st.empty()
            model_new, best_params, best_acc = optimize_rf_with_ga(df_new, generations=5, population_size=6, st_container=placeholder)
            st.success(f"GA Optimization Complete ✅ Best Accuracy {best_acc:.3f} with {best_params}")

