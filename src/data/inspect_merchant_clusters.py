"""Print the 15 largest merchant clusters of data/processed/train.csv with up to 8
example descriptions each, to check by eye that the clustering groups the same merchant.

Run from the project root after split_dataset.py:
    uv run python src/data/inspect_merchant_clusters.py
"""

import pandas as pd

df = pd.read_csv('data/processed/train.csv')
for cluster_id in df['merchant_cluster'].value_counts().head(15).index:
    sample = df[df['merchant_cluster'] == cluster_id]['transaction_description'].unique()[
        :8]
    print(
        f'\n=== Cluster {cluster_id} ({len(df[df['merchant_cluster'] == cluster_id])} rows) ===')
    for s in sample:
        print(' ', s)
