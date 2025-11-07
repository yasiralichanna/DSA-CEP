# === Task 4: K-Means Clustering ===
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("StudentsPerformance.csv")
df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

X = df[["math_score","reading_score","writing_score"]].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4c) Elbow Method
inertias = []
for k in range(1,11):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.plot(range(1,11), inertias, marker='o')
plt.xlabel("k"); plt.ylabel("Inertia"); plt.title("Elbow Method for KMeans")
plt.show()

# Choose k = 3 (example)
k = 3
kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df["cluster"] = clusters

# 4b) Plot clusters (PCA 2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap="tab10", alpha=0.7)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"K-Means Clusters (k={k})")
plt.show()

# 4d) Cluster centers
centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=["math_score","reading_score","writing_score"])
print("Cluster centers:\n", centers_df)
print("\nCluster counts:\n", df["cluster"].value_counts())
