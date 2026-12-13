HidupSihat Malaysia — Customer Lifestyle Segmentation & Programme Recommender

Course: STINK3014 — Neural Networks (Semester A261, 2026/2027)

Institution: Universiti Utara Malaysia (UUM)

Student: Chan Ken Ji (Matric No.: 304850)

📌 Project Overview

This repository contains the implementation for STINK3014 Assignment #2, which applies unsupervised machine learning (K-Means Clustering and a Kohonen Self-Organizing Map (KSOM)) to segment 500 HidupSihat Malaysia members based on eight quantitative lifestyle and expenditure metrics (Age, BMI, Workout_Freq, Avg_Steps, Monthly_Spend, Stress_Level, Sleep_Hours, and Diet_Quality).

The repository includes:

Exploratory Data Analysis & Model Benchmarking (01_eda_kmeans_ksom.py): Performs data validation, StandardScaler preprocessing, K-Means ($K=4$) clustering, KSOM hyperparameter grid experiments (lr and epochs), new customer dataset assignments (A, B, C, D), and K-Means vs. KSOM cross-tabulation.

Every Figure and Graph had upload in figures file

Interactive Web Recommender (app.py): A browser-based Streamlit prototype that predicts a new customer's KSOM cluster and Best Matching Unit (BMU) grid cell in real time and recommends tailored HidupSihat Malaysia wellness programmes.

Desktop GUI Prototype (ksom_gui.py): A local Tkinter desktop interface mirroring the recommendation pipeline.

🌐 Live Web Application

Streamlit Community Cloud: [https://stink3014-hidup-sihat-ksom304850-6vdpkzabc3olf3ub85ms3x.streamlit.app/]

📂 Repository Structure

stink3014-hidup-sihat-ksom_304850/
├── data/
│   └── STINK3014_Assignment02_Customer_Lifestyle.csv   # 500 member records (8 features)
├── figures/
|   └── correlation_heatmap.png                         ## Generated EDA & clustering plots (Graph & Figures)
|   ├── kmeans_clusters_profile.png
|   ├── kmeans_elbow_silhouette.png
|   ├── kmeans_vs_ksom_crosstab.png
|   ├── ksom_grid_qe_te.png
|   ├── ksom_map_and_hits.png
|   ├── ksom_neuron_clustering_k.png
├── 01_eda_kmeans_ksom.py                             # Main EDA, K-Means & KSOM training script
├── app.py                                            # Streamlit web GUI application
├── ksom_gui.py                                       # Local Tkinter desktop GUI application
├── requirements.txt                                  # Python dependencies
├── .gitignore                                        # Excludes .venv/, .idea/, __pycache__/
└── README.md                                         # Project documentation


🚀 Quickstart & Local Execution

1. Clone the Repository

git clone https://github.com/Kenzziizi/stink3014-hidup-sihat-ksom_304850.git
cd stink3014-hidup-sihat-ksom_304850


2. Set Up Virtual Environment & Install Dependencies

python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt


3. Run the Analysis & Clustering Script

python 01_eda_kmeans_ksom.py


4. Run the Interactive Recommender App

Web Interface (Streamlit):

streamlit run app.py


Desktop Interface (Tkinter):

python ksom_gui.py


🛠️ Tech Stack

Language: Python 3.10+

Data & ML: NumPy, Pandas, Scikit-Learn (StandardScaler, KMeans)
