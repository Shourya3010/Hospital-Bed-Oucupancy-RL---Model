import pandas as pd
from pathlib import Path

def get_cluster_stats():
    """
    Returns:
        stats: dict of avg LOS and count by cluster
        df: full dataframe (in case environment needs it)
    """
    df_path = Path(__file__).parent.parent / "data" / "healthcare_with_clusters.csv"
    df = pd.read_csv(df_path)

    # calculate LOS = days between admission and discharge
    df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])
    df['Discharge Date'] = pd.to_datetime(df['Discharge Date'])
    df['LOS'] = (df['Discharge Date'] - df['Date of Admission']).dt.days.clip(lower=1)

    # group by cluster
    group = df.groupby('cluster')['LOS'].agg(['mean', 'count'])
    stats = {
        'mean': group['mean'].to_dict(),
        'count': group['count'].to_dict()
    }

    return stats, df


if __name__ == "__main__":
    stats, _ = get_cluster_stats()
    print("\n===== CLUSTER STATS =====")
    for c, avg in stats['mean'].items():
        print(f"Cluster {c}: avg_LOS={avg:.2f}, count={stats['count'][c]}")
