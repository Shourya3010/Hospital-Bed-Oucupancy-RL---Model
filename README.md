# Hospital Admission & Discharge Clustering + RL (Template Project)

This project performs **unsupervised clustering** on a healthcare dataset and
provides a simple **reinforcement learning-style environment** to experiment
with hospital bed management policies.

## Contents

- `data/healthcare_dataset.csv` — your original dataset
- `data/healthcare_with_clusters.csv` — same data with an added `cluster` column
- `models/kmeans_healthcare.pkl` — trained KMeans-like model (NumPy implementation)
- `src/data_loader.py` — utilities to load data & model
- `src/clustering_inference.py` — assign clusters to new data
- `src/hospital_env.py` — simple hospital simulation environment
- `src/train_clustering.py` — retrain the clustering model
- `src/train_rl.py` — demo of interacting with the environment using a random policy

## Quickstart

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the random policy demo in the hospital environment:

   ```bash
   python -m src.train_rl
   ```

4. Re-train the clustering model (if you modify preprocessing):

   ```bash
   python -m src.train_clustering
   ```

The current clustering model is already trained on the numeric columns of
`healthcare_dataset.csv` using a simple NumPy-based KMeans.
