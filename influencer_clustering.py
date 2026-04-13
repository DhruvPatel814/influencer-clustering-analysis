import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_csv("influencers.csv")

print("Dataset Loaded Successfully!\n")
print(df.head())

# -------------------------------
# 2. DATA CLEANING
# -------------------------------

def convert_to_number(x):
    if isinstance(x, str):
        x = x.lower().replace(',', '')
        if 'k' in x:
            return float(x.replace('k', '')) * 1e3
        elif 'm' in x:
            return float(x.replace('m', '')) * 1e6
        elif 'b' in x:
            return float(x.replace('b', '')) * 1e9
        elif '%' in x:
            return float(x.replace('%', ''))
        else:
            return float(x)
    return x

columns_to_convert = ['posts', 'followers', 'avg_likes', '60_day_eng_rate', 'new_post_avg_like', 'total_likes']

for col in columns_to_convert:
    df[col] = df[col].apply(convert_to_number)

df = df.dropna()

print("\nAfter Cleaning:\n", df.head())

# -------------------------------
# 3. FEATURE SELECTION
# -------------------------------
features = df[['followers', 'avg_likes', '60_day_eng_rate', 'new_post_avg_like']]

# -------------------------------
# 4. NORMALIZATION
# -------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(features)

# -------------------------------
# 5. HIERARCHICAL CLUSTERING
# -------------------------------
model = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = model.fit_predict(X)

df['cluster'] = labels

print("\nClustering Done!\n")
print(df[['channel_info', 'followers', 'cluster']].head())

# -------------------------------
# 6. CLUSTER VISUALIZATION
# -------------------------------
plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=labels)
plt.title("Influencer Clusters")
plt.xlabel("Followers (scaled)")
plt.ylabel("Avg Likes (scaled)")
plt.show()# -------------------------------
# 6. IMPROVED CLUSTER VISUALIZATION
# -------------------------------
plt.figure(figsize=(10,7))

scatter = plt.scatter(
    X[:,0], X[:,1],
    c=labels,
    s=100,
    cmap='viridis',
    alpha=0.7
)

# Highlight TOP influencers (label them)
top_influencers = df.sort_values(by='followers', ascending=False).head(10)

for i, row in top_influencers.iterrows():
    idx = df.index.get_loc(i)
    plt.text(
        X[idx,0], X[idx,1],
        row['channel_info'],
        fontsize=8
    )

plt.title("Influencer Clustering (Followers vs Engagement)", fontsize=14)
plt.xlabel("Followers (scaled)")
plt.ylabel("Avg Likes (scaled)")

# Legend
legend1 = plt.legend(*scatter.legend_elements(), title="Clusters")
plt.gca().add_artist(legend1)

plt.grid(True)
plt.show()

# -------------------------------
# 7. IMPROVED DENDROGRAM
# -------------------------------
plt.figure(figsize=(16,8))

linked = linkage(X, method='ward')

dendrogram(
    linked,
    labels=df['channel_info'].values,
    leaf_rotation=90,
    leaf_font_size=6,
    truncate_mode='lastp',
    p=30
)

plt.title("Improved Dendrogram (Readable)")
plt.xlabel("Top Influencers / Clusters")
plt.ylabel("Distance")
plt.tight_layout()
plt.show()

# -------------------------------
# 8. CLUSTER ANALYSIS
# -------------------------------
print("\nCluster Counts:")
print(df['cluster'].value_counts())

for i in range(3):
    print(f"\nCluster {i} Sample:")
    print(df[df['cluster'] == i][['channel_info', 'followers']].head())

# -------------------------------
# 9. CLUSTER INSIGHTS
# -------------------------------
print("\n===== CLUSTER INSIGHTS =====")

for i in range(3):
    print(f"\n🔹 Cluster {i} Analysis:")

    cluster_df = df[df['cluster'] == i]

    # Top influencers
    top = cluster_df.sort_values(by='followers', ascending=False).head(5)

    print("\nTop Influencers:")
    print(top[['channel_info', 'followers', 'avg_likes']])

    print("\nAverage Stats:")
    print(cluster_df[['followers', 'avg_likes', '60_day_eng_rate']].mean())

print("\nCluster Meaning:")
print("Cluster 2 = Mega Influencers")
print("Cluster 1 = Mid-tier Influencers")
print("Cluster 0 = General Influencers")

# -------------------------------
# 10. MEANINGFUL NETWORK GRAPH
# -------------------------------
import networkx as nx
from sklearn.metrics.pairwise import euclidean_distances

G = nx.Graph()

# Add nodes
for i, row in df.iterrows():
    G.add_node(row['channel_info'], cluster=row['cluster'])

# Compute similarity (distance matrix)
dist_matrix = euclidean_distances(X)

# Connect ONLY similar influencers (threshold based)
threshold = 1.5   # smaller = stricter similarity

for i in range(len(df)):
    for j in range(i+1, len(df)):
        if dist_matrix[i][j] < threshold:
            G.add_edge(df.iloc[i]['channel_info'], df.iloc[j]['channel_info'])

plt.figure(figsize=(12,10))

pos = nx.spring_layout(G, k=0.5)

clusters = df.set_index('channel_info')['cluster']
colors = [clusters[node] for node in G.nodes()]

nx.draw(
    G, pos,
    node_color=colors,
    node_size=80,
    cmap=plt.cm.viridis,
    with_labels=False,
    alpha=0.8
)

# Label ONLY top influencers
top_nodes = df.sort_values(by='followers', ascending=False).head(8)['channel_info']
labels = {node: node for node in G.nodes() if node in top_nodes.values}

nx.draw_networkx_labels(G, pos, labels=labels, font_size=8)

plt.title("Influencer Similarity Network (Edges = Similar Behavior)")
plt.show()

# -------------------------------
# 11. SAVE OUTPUT
# -------------------------------
df.to_csv("clustered_influencers.csv", index=False)

print("\n✅ FINAL PROJECT COMPLETED SUCCESSFULLY!")
print("Output saved as 'clustered_influencers.csv'")