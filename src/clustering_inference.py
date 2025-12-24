import numpy as np
import pandas as pd
from .data_loader import load_kmeans_model, preprocess_for_clustering

def assign_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Load trained KMeans-like model and assign a cluster to each row
    that has complete numeric data.
    """
    model = load_kmeans_model()
    X_std, numeric_cols, _, _ = preprocess_for_clustering(df, model)

    centroids = np.array(model["centroids"])
    distances = np.linalg.norm(X_std[:, None, :] - centroids[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1)

    df_out = df.copy()
    non_nan_mask = df[numeric_cols].notna().all(axis=1)
    df_out.loc[non_nan_mask, "cluster"] = labels
    return df_out
