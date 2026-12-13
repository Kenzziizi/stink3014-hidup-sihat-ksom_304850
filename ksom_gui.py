import tkinter as tk
from tkinter import messagebox, ttk
import numpy as np
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Age",
    "BMI",
    "Workout_Freq",
    "Avg_Steps",
    "Monthly_Spend",
    "Stress_Level",
    "Sleep_Hours",
    "Diet_Quality",
]

DEFAULTS = {
    "Age": "35",
    "BMI": "26.0",
    "Workout_Freq": "3",
    "Avg_Steps": "7500",
    "Monthly_Spend": "150",
    "Stress_Level": "5",
    "Sleep_Hours": "7.0",
    "Diet_Quality": "5",
}


class KohonenSOM:
    def __init__(self, m: int, n: int, input_dim: int, lr: float = 0.5, sigma: float = 1.5, seed: int = 42):
        self.m, self.n, self.input_dim = m, n, input_dim
        self.lr0, self.sigma0 = lr, sigma
        self.rng = np.random.default_rng(seed)
        self.weights = self.rng.normal(0.0, 0.5, size=(m, n, input_dim)).astype(np.float32)
        self.gr, self.gc = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
        self.neuron_to_cluster = None

    def winner(self, x: np.ndarray) -> tuple[int, int]:
        dists = np.linalg.norm(self.weights - x, axis=2)
        r, c = np.unravel_index(int(np.argmin(dists)), (self.m, self.n))
        return int(r), int(c)

    def train(self, data: np.ndarray, epochs: int = 150):
        n_samples = len(data)
        total_iters = max(1, epochs * n_samples)
        tau = max(1.0, total_iters / np.log(max(self.sigma0, 1.001)))
        step = 0
        for _ in range(epochs):
            perm = self.rng.permutation(n_samples)
            for idx in perm:
                x = data[idx]
                lr_t = self.lr0 * np.exp(-step / total_iters)
                sig_t = max(0.5, self.sigma0 * np.exp(-step / tau))
                wr, wc = self.winner(x)
                d2 = (self.gr - wr) ** 2 + (self.gc - wc) ** 2
                h = np.exp(-d2 / (2.0 * (sig_t ** 2)))[..., None].astype(np.float32)
                self.weights += np.float32(lr_t) * h * (x - self.weights)
                step += 1

    def fit_clusters(self, k: int = 4, random_state: int = 42):
        flat_w = self.weights.reshape(-1, self.input_dim)
        labels = KMeans(n_clusters=k, random_state=random_state, n_init=20).fit_predict(flat_w)
        self.neuron_to_cluster = labels.reshape(self.m, self.n)


def recommend_programmes(sample: dict, cluster_id: int) -> list[str]:
    cluster_defaults = {
        0: "Weight Management & Guided Exercise Programme",
        1: "Beginner Fitness & Step-Building Programme",
        2: "Sleep Improvement & Recovery Optimisation Programme",
        3: "Stress Management & Mind-Body Wellness Programme",
    }
    recs = [cluster_defaults.get(cluster_id, "Balanced Lifestyle and Wellness Programme")]
    if sample["Workout_Freq"] < 2 or sample["Avg_Steps"] < 5000:
        recs.append("Beginner Fitness and Physical Activity Programme")
    if sample["BMI"] >= 27.5:
        recs.append("Weight Management and Guided Exercise Programme")
    if sample["Stress_Level"] >= 7 or sample["Sleep_Hours"] < 6.5:
        recs.append("Stress Management and Sleep Improvement Programme")
    if sample["Diet_Quality"] <= 4:
        recs.append("Nutrition and Healthy Eating Programme")
    if sample["Monthly_Spend"] >= 180 and sample["Workout_Freq"] >= 4:
        recs.append("Premium Personal Training Programme")
    return list(dict.fromkeys(recs))


def load_model(csv_path: str = None):
    if csv_path is None:
        candidates = [
            os.path.join("data", "STINK3014_Assignment02_Customer_Lifestyle.csv"),
            "STINK3014_Assignment02_Customer_Lifestyle.csv",
        ]
        for path in candidates:
            if os.path.exists(path):
                csv_path = path
                break
        else:
            raise FileNotFoundError("Could not find STINK3014_Assignment02_Customer_Lifestyle.csv in data/ or root.")

    df = pd.read_csv(csv_path).dropna(subset=FEATURES).reset_index(drop=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES]).astype(np.float32)
    som = KohonenSOM(m=4, n=4, input_dim=X_scaled.shape[1], lr=0.50, sigma=1.5, seed=42)
    som.train(X_scaled, epochs=150)
    som.fit_clusters(k=4, random_state=42)
    return scaler, som


def main():
    scaler, som = load_model()

    root = tk.Tk()
    root.title("HidupSihat Malaysia — KSOM Customer & Programme GUI")
    root.geometry("460x520")

    main_frame = ttk.Frame(root, padding=16)
    main_frame.pack(fill="both", expand=True)

    ttk.Label(
        main_frame,
        text="HidupSihat KSOM Group & Programme Recommender",
        font=("Segoe UI", 12, "bold"),
    ).grid(row=0, column=0, columnspan=2, pady=(0, 12), sticky="w")

    entries = {}
    for idx, feat in enumerate(FEATURES, start=1):
        ttk.Label(main_frame, text=f"{feat}:").grid(row=idx, column=0, padx=(0, 10), pady=5, sticky="w")
        ent = ttk.Entry(main_frame, width=20)
        ent.insert(0, DEFAULTS[feat])
        ent.grid(row=idx, column=1, pady=5, sticky="ew")
        entries[feat] = ent

    result_box = tk.Text(main_frame, height=8, width=50, wrap="word", state="disabled")
    result_box.grid(row=len(FEATURES) + 2, column=0, columnspan=2, pady=(12, 0), sticky="nsew")

    def set_result(text: str):
        result_box.config(state="normal")
        result_box.delete("1.0", tk.END)
        result_box.insert(tk.END, text)
        result_box.config(state="disabled")

    def on_predict():
        try:
            sample = {feat: float(entries[feat].get()) for feat in FEATURES}
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numbers in all 8 fields.")
            return

        x_scaled = scaler.transform(pd.DataFrame([sample])[FEATURES]).astype(np.float32)[0]
        bmu = som.winner(x_scaled)
        cluster_id = int(som.neuron_to_cluster[bmu])
        recs = recommend_programmes(sample, cluster_id)

        output = (
                f"Predicted Group: KSOM Cluster {cluster_id} (BMU Grid Cell: {bmu})\n\n"
                f"Recommended Programme(s):\n" + "\n".join(f"• {r}" for r in recs)
        )
        set_result(output)

    ttk.Button(main_frame, text="Predict Group & Recommend", command=on_predict).grid(
        row=len(FEATURES) + 1, column=0, columnspan=2, pady=(12, 0)
    )

    set_result("Adjust the lifestyle values above and click 'Predict Group & Recommend'.")
    root.mainloop()


if __name__ == "__main__":
    main()