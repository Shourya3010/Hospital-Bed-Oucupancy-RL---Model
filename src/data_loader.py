import pandas as pd
from pathlib import Path

def load_clustered_data():
    df_path = Path(__file__).parent.parent / "data" / "healthcare_with_clusters.csv"
    df = pd.read_csv(df_path)
    return df

if __name__ == "__main__":
    df = load_clustered_data()
    print("===== DATA LOADED =====")
    print(df.head())               # first rows
    print("Rows:", len(df))        # total samples
    print("Columns:", list(df.columns))
    print(df['cluster'].value_counts())
