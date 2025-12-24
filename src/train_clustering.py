"""
Train a simple KMeans-like clustering model on the healthcare dataset.
This script is optional because a pre-trained model is already included,
but you can re-run it after modifying preprocessing or k.
"""

import os
import numpy as np
import pandas as pd
import pickle

from .data_loader import load_raw_data, preprocess_for_clustering

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "kmeans_healthcare.pkl")

def kmeans_numpy(X, k=5, max_iters=100, random_state=42):
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    indices = rng.choice(n_samples, size=k, replace=False)
    centroids = X[indices]

    for _ in range(max_iters):
        distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)

        new_centroids = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
                                  for j in range(k)])

        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    return centroids, labels

def main(k=5):
    df = load_raw_data()
    X_std, numeric_cols, mean_vec, std_vec = preprocess_for_clustering(df)
    if X_std.shape[0] < k:
        k = max(1, X_std.shape[0])
    centroids, labels = kmeans_numpy(X_std, k=k)

    model = {
        "type": "kmeans_numpy",
        "n_clusters": int(k),
        "centroids": centroids,
        "feature_names": numeric_cols,
        "mean_vec": mean_vec,
        "std_vec": std_vec,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Trained on {X_std.shape[0]} samples with {k} clusters.")

if __name__ == "__main__":
    main()
