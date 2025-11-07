centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=["math_score","reading_score","writing_score"])
print("Cluster centers:\n", centers_df)
print("\nCluster counts:\n", df["cluster"].value_counts())