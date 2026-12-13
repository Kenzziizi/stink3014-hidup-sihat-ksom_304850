import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="HidupSihat KSOM Recommender", page_icon="🌿", layout="centered")

# --- 1. KSOM Model Class ---
class KohonenSOM:
    def __init__(self, m=4, n=4, dim=8, lr=0.5, sigma=2.0, epochs=150, seed=42):
        self.m, self.n, self.dim = m, n, dim
        self.lr, self.sigma, self.epochs = lr, sigma, epochs
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 1, size=(m, n, dim))
        self.grid = np.array([(i, j) for i in range(m) for j in range(n)])

    def _bmu(self, x):
        diffs = self.weights.reshape(-1, self.dim) - x
        idx = np.argmin(np.sum(diffs ** 2, axis=1))
        return divmod(idx, self.n)

    def fit(self, X):
        total_steps = self.epochs * len(X)
        step = 0
        rng = np.random.default_rng(42)
        for _ in range(self.epochs):
            for idx in rng.permutation(len(X)):
                x = X[idx]
                bmu_r, bmu_c = self._bmu(x)
                decay = np.exp(-step / (total_steps / 2))
                lr_t = max(self.lr * decay, 0.01)
                sig_t = max(self.sigma * decay, 0.5)
                dist_sq = (self.grid[:, 0] - bmu_r) ** 2 + (self.grid[:, 1] - bmu_c) ** 2
                h = np.exp(-dist_sq / (2 * (sig_t ** 2))).reshape(self.m, self.n, 1)
                self.weights += lr_t * h * (x - self.weights)
                step += 1
        return self

    def predict_bmu(self, x):
        return self._bmu(x)

# --- 2. Load Data & Train Model (Cached) ---
@st.cache_resource
def load_and_train():
    features = [
        "Age", "BMI", "Workout_Freq", "Avg_Steps",
        "Monthly_Spend", "Stress_Level", "Sleep_Hours", "Diet_Quality"
    ]
    df = pd.read_csv("data/STINK3014_Assignment02_Customer_Lifestyle.csv")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    som = KohonenSOM(m=4, n=4, dim=len(features), epochs=150, seed=42).fit(X_scaled)
    # Cluster the 16 trained neuron weight vectors into 4 customer segments
    neuron_weights = som.weights.reshape(-1, len(features))
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10).fit(neuron_weights)
    neuron_clusters = kmeans.labels_.reshape(4, 4)

    return scaler, som, neuron_clusters

scaler, som, neuron_clusters = load_and_train()

# --- 3. Recommendation Logic ---
def get_recommendations(age, bmi, workout, steps, spend, stress, sleep, diet):
    recs = []
    if bmi >= 25.0 or workout < 3:
        recs.append("Weight Management & Guided Exercise Programme")
    if stress >= 7 or sleep < 6.5:
        recs.append("Stress Recovery & Sleep Hygiene Coaching")
    if diet <= 5:
        recs.append("Balanced Nutrition & Meal Planning Workshop")
    if steps >= 8000 and workout >= 4 and bmi < 25.0:
        recs.append("Endurance Performance & Active Lifestyle Tier")
    if not recs:
        recs.append("General Wellness Maintenance Plan")
    return recs

# --- 4. Web UI ---
st.title("HidupSihat Malaysia")
st.subheader("KSOM Customer Group & Programme Recommender")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=90, value=35)
    bmi = st.number_input("BMI", min_value=12.0, max_value=50.0, value=26.0, step=0.1)
    workout = st.slider("Workout Frequency (days/week)", 0, 7, 3)
    steps = st.number_input("Average Daily Steps", min_value=500, max_value=30000, value=7500, step=500)

with col2:
    spend = st.number_input("Monthly Wellness Spend (RM)", min_value=0, max_value=2000, value=150, step=10)
    stress = st.slider("Stress Level (1–10)", 1, 10, 5)
    sleep = st.number_input("Sleep Hours / Night", min_value=3.0, max_value=12.0, value=7.0, step=0.5)
    diet = st.slider("Diet Quality (1–10)", 1, 10, 5)

if st.button("Predict Group & Recommend", type="primary", use_container_width=True):
    user_vec = np.array([[age, bmi, workout, steps, spend, stress, sleep, diet]])
    user_scaled = scaler.transform(user_vec)[0]
    bmu_r, bmu_c = som.predict_bmu(user_scaled)
    cluster_id = int(neuron_clusters[bmu_r, bmu_c])
    programmes = get_recommendations(age, bmi, workout, steps, spend, stress, sleep, diet)

    st.success(f"**Predicted Group:** KSOM Cluster {cluster_id} *(BMU Grid Cell: `({bmu_r}, {bmu_c})`)*")
    st.markdown("**Recommended Programme(s):**")
    for p in programmes:
        st.markdown(f"- {p}")