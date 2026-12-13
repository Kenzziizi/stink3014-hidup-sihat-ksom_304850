import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from minisom import MiniSom

# 1. Setup output folder & load dataset
os.makedirs("outputs/figures", exist_ok=True)
df = pd.read_csv("data/STINK3014_Assignment02_Customer_Lifestyle.csv")

features = [
    "Age",
    "BMI",
    "Workout_Freq",
    "Avg_Steps",
    "Monthly_Spend",
    "Stress_Level",
    "Sleep_Hours",
    "Diet_Quality",
]

print("Shape:", df.shape)
print("Missing values:\n", df[features].isnull().sum())
print("\nSummary statistics:\n", df[features].describe().T)

# 2. Task 1b: Correlation Heatmap
plt.figure(figsize=(10, 8))
corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation Heatmap of HidupSihat Member Lifestyle Features")
plt.tight_layout()
plt.savefig("outputs/figures/correlation_heatmap.png", dpi=300)
plt.close()

# 3. Standardise features for distance-based clustering & SOM
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# 4. Task 2a-2b: Elbow Method & Silhouette Score for K-Means
inertias = []
sil_scores = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(k_range), inertias, marker="o")
axes[0].set_title("Elbow Method (Inertia vs. K)")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia (WCSS)")

axes[1].plot(list(k_range), sil_scores, marker="s")
axes[1].set_title("Silhouette Score vs. K")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()
plt.savefig("outputs/figures/kmeans_elbow_silhouette.png", dpi=300)
plt.close()

# 5. Task 2c-2d: Fit K-Means (adjust BEST_K after inspecting the elbow/silhouette plot)
BEST_K = 4
kmeans = KMeans(n_clusters=BEST_K, random_state=42, n_init=20)
df["KMeans_Cluster"] = kmeans.fit_predict(X_scaled)

centroids_original = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=features,
)
centroids_original.index.name = "Cluster"
print(f"\nK-Means (K={BEST_K}) Cluster Centroids (Original Scale):\n")
print(centroids_original.round(2))
print("\nCluster Counts:\n", df["KMeans_Cluster"].value_counts().sort_index())


# 6. Task 3: KSOM Helper (Quantisation Error & Topographic Error)
def quantization_error(som, data):
    return float(np.mean([np.linalg.norm(x - som.get_weights()[som.winner(x)]) for x in data]))


def topographic_error(som, data):
    weights = som.get_weights()
    m, n, _ = weights.shape
    non_adjacent = 0

    for x in data:
        dists = np.linalg.norm(weights - x, axis=2)
        flat_indices = np.argsort(dists.ravel())
        r1, c1 = np.unravel_index(flat_indices[0], (m, n))
        r2, c2 = np.unravel_index(flat_indices[1], (m, n))
        if abs(r1 - r2) + abs(c1 - c2) > 1:
            non_adjacent += 1

    return float(non_adjacent / len(data))


som = MiniSom(x=2, y=2, input_len=X_scaled.shape[1], sigma=1.0, learning_rate=0.5, random_seed=42)
som.random_weights_init(X_scaled)
som.train_random(X_scaled, num_iteration=500)

print(f"\nSample SOM -> QE: {quantization_error(som, X_scaled):.4f}, TE: {topographic_error(som, X_scaled):.4f}")

# 7. Task 3a-3b: Experiment with learning rate (eta) and epochs on KSOM
# Note: Adjust grid dimensions (x, y) to match your chosen K or map size (e.g., 3x3 for up to 9 neurons,
# or map neuron weights into BEST_K clusters via KMeans).
try:
    from minisom import MiniSom as _MiniSom
    _HAS_MINISOM = True
except ImportError:
    _HAS_MINISOM = False


class _FallbackSOM:
    """Fallback SOM if MiniSom is not installed in the environment."""

    def __init__(self, x, y, input_len, sigma=1.0, learning_rate=0.5, random_seed=42):
        self.x, self.y, self.input_len = x, y, input_len
        self.sigma0, self.lr0 = sigma, learning_rate
        self.rng = np.random.default_rng(random_seed)
        self.weights = self.rng.normal(0.0, 0.5, size=(x, y, input_len))
        self.gr, self.gc = np.meshgrid(np.arange(x), np.arange(y), indexing="ij")

    def get_weights(self):
        return self.weights

    def winner(self, vec):
        dists = np.linalg.norm(self.weights - vec, axis=2)
        r, c = np.unravel_index(np.argmin(dists), (self.x, self.y))
        return int(r), int(c)

    def train_random(self, data, num_iteration):
        n_data = len(data)
        tau = max(1.0, num_iteration / np.log(max(self.sigma0, 1.001)))
        for t in range(num_iteration):
            vec = data[self.rng.integers(0, n_data)]
            lr_t = self.lr0 * np.exp(-t / max(1, num_iteration))
            sig_t = max(0.5, self.sigma0 * np.exp(-t / tau))
            wr, wc = self.winner(vec)
            d2 = (self.gr - wr) ** 2 + (self.gc - wc) ** 2
            h = np.exp(-d2 / (2.0 * (sig_t ** 2)))[..., None]
            self.weights += lr_t * h * (vec - self.weights)


def build_and_train_som(data, x_dim, y_dim, lr, epochs, sigma=1.5, seed=42):
    SOMCls = MiniSom if ("MiniSom" in globals() and _HAS_MINISOM) else _FallbackSOM
    model = SOMCls(x=x_dim, y=y_dim, input_len=data.shape[1], sigma=sigma, learning_rate=lr, random_seed=seed)
    if hasattr(model, "random_weights_init"):
        model.random_weights_init(data)
    total_iters = epochs * len(data)
    model.train_random(data, num_iteration=total_iters)
    return model


# Experiment across >= 5 combinations of learning rate (0 < eta <= 1) and epochs
lr_epoch_experiments = [
    (0.10, 100),  # prompt default reference
    (0.25, 100),
    (0.50, 150),
    (0.75, 200),
    (0.90, 250),
    (0.05, 50),
]

print("\n--- Task 3b: KSOM Learning Rate & Epochs Experiments (3x3 Grid) ---")
results_3b = []
for lr_val, ep_val in lr_epoch_experiments:
    som_exp = build_and_train_som(X_scaled, x_dim=3, y_dim=3, lr=lr_val, epochs=ep_val, sigma=1.5, seed=42)
    qe = quantization_error(som_exp, X_scaled)
    te = topographic_error(som_exp, X_scaled)
    results_3b.append({"lr": lr_val, "epochs": ep_val, "QE": qe, "TE": te})
    print(f"lr={lr_val:.2f}, epochs={ep_val:3d} -> QE={qe:.4f}, TE={te:.4f}")

# 8. Task 3a & 3c: Best KSOM model & clustering neuron weight vectors into BEST_K clusters
best_lr, best_epochs = 0.50, 150
best_som = build_and_train_som(X_scaled, x_dim=3, y_dim=3, lr=best_lr, epochs=best_epochs, sigma=1.5, seed=42)

neuron_weights = best_som.get_weights().reshape(-1, X_scaled.shape[1])
neuron_clusterer = KMeans(n_clusters=BEST_K, random_state=42, n_init=20)
neuron_labels_2d = neuron_clusterer.fit_predict(neuron_weights).reshape(3, 3)

df["KSOM_Cluster"] = [int(neuron_labels_2d[best_som.winner(x)]) for x in X_scaled]
ksom_profiles = df.groupby("KSOM_Cluster")[features].mean()
ksom_profiles["Member_Count"] = df["KSOM_Cluster"].value_counts().sort_index().values

print(f"\n--- Task 3c: Best KSOM (3x3 -> K={BEST_K}) Cluster Profiles (Original Scale) ---")
print(ksom_profiles.round(2))


def recommend_programmes(sample_dict: dict, cluster_id: int) -> list[str]:
    """Rule-assisted programme recommendations grounded in cluster & member lifestyle traits."""
    cluster_map = {
        0: "Weight Management & Guided Exercise Programme",
        1: "Beginner Fitness & Step-Building Programme",
        2: "Sleep Improvement & Recovery Optimisation Programme",
        3: "Stress Management & Mind-Body Wellness Programme",
    }
    recs = [cluster_map.get(cluster_id, "Balanced Lifestyle and Wellness Programme")]
    if sample_dict["Workout_Freq"] < 2 or sample_dict["Avg_Steps"] < 5000:
        recs.append("Beginner Fitness and Physical Activity Programme")
    if sample_dict["BMI"] >= 27.5:
        recs.append("Weight Management and Guided Exercise Programme")
    if sample_dict["Stress_Level"] >= 7 or sample_dict["Sleep_Hours"] < 6.5:
        recs.append("Stress Management and Sleep Improvement Programme")
    if sample_dict["Diet_Quality"] <= 4:
        recs.append("Nutrition and Healthy Eating Programme")
    if sample_dict["Monthly_Spend"] >= 180 and sample_dict["Workout_Freq"] >= 4:
        recs.append("Premium Personal Training Programme")
    return list(dict.fromkeys(recs))


# 9. Task 3d: Assign new datasets {A, B, C, D} using the fitted scaler & best KSOM model
new_datasets = pd.DataFrame([
    {"Dataset": "A", "Age": 50, "BMI": 28.0, "Workout_Freq": 6, "Avg_Steps": 6638, "Monthly_Spend": 60,  "Stress_Level": 3, "Sleep_Hours": 7.9, "Diet_Quality": 5},
    {"Dataset": "B", "Age": 28, "BMI": 34.1, "Workout_Freq": 7, "Avg_Steps": 2000, "Monthly_Spend": 87,  "Stress_Level": 3, "Sleep_Hours": 7.0, "Diet_Quality": 6},
    {"Dataset": "C", "Age": 44, "BMI": 23.0, "Workout_Freq": 5, "Avg_Steps": 8000, "Monthly_Spend": 300, "Stress_Level": 5, "Sleep_Hours": 8.0, "Diet_Quality": 3},
    {"Dataset": "D", "Age": 25, "BMI": 21.0, "Workout_Freq": 8, "Avg_Steps": 10000,"Monthly_Spend": 200, "Stress_Level": 7, "Sleep_Hours": 6.0, "Diet_Quality": 4},
])

X_new_scaled = scaler.transform(new_datasets[features])
print("\n--- Task 3d: Assignment of New Datasets {A, B, C, D} ---")
for i, row in new_datasets.iterrows():
    bmu = best_som.winner(X_new_scaled[i])
    c_id = int(neuron_labels_2d[bmu])
    recs = recommend_programmes(row.to_dict(), c_id)
    print(f"Dataset {row['Dataset']} -> BMU={bmu}, KSOM_Cluster={c_id} | Recommended: {recs}")

# 10. Task 4a: Direct cross-tabulation comparison between K-Means and KSOM
print("\n--- Task 4a: K-Means vs. KSOM Cross-Tabulation ---")
print(pd.crosstab(df["KMeans_Cluster"], df["KSOM_Cluster"], rownames=["KMeans"], colnames=["KSOM"]))

# 11. Task 5a-5b: Optional Tkinter Desktop GUI (run directly if needed)
def launch_tkinter_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox

    root = tk.Tk()
    root.title("HidupSihat Malaysia — KSOM Member Cluster & Programme GUI")

    entries = {}
    defaults = {
        "Age": "35",
        "BMI": "26.0",
        "Workout_Freq": "3",
        "Avg_Steps": "7500",
        "Monthly_Spend": "150",
        "Stress_Level": "5",
        "Sleep_Hours": "7.0",
        "Diet_Quality": "5",
    }

    for idx, feat in enumerate(features):
        ttk.Label(root, text=feat).grid(row=idx, column=0, padx=10, pady=4, sticky="w")
        ent = ttk.Entry(root, width=15)
        ent.insert(0, defaults[feat])
        ent.grid(row=idx, column=1, padx=10, pady=4)
        entries[feat] = ent

    result_var = tk.StringVar(value="Enter lifestyle values and click Predict.")
    ttk.Label(root, textvariable=result_var, wraplength=380, justify="left").grid(
        row=len(features) + 1, column=0, columnspan=2, padx=10, pady=10, sticky="w"
    )

    def on_predict():
        try:
            vals = {feat: float(entries[feat].get()) for feat in features}
            x_in = scaler.transform(pd.DataFrame([vals])[features])[0]
            bmu = best_som.winner(x_in)
            c_id = int(neuron_labels_2d[bmu])
            recs = recommend_programmes(vals, c_id)
            result_var.set(
                f"Predicted KSOM Cluster: {c_id} (BMU: {bmu})\n"
                f"Recommended Programmes:\n- " + "\n- ".join(recs)
            )
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numeric values for all fields.")

    ttk.Button(root, text="Predict Group & Programmes", command=on_predict).grid(
        row=len(features), column=0, columnspan=2, pady=8
    )
    root.mainloop()

# Uncomment the line below to open the local Tkinter GUI window:
# launch_tkinter_gui()
        
