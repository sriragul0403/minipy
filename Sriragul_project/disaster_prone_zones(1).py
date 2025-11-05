# ============================================================
# 🌍 Disaster-Prone Zone Visualization and Clustering
# Author: Gurumoorthi A
# Run this file directly in PyCharm or any IDE
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from mpl_toolkits.basemap import Basemap
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# 1️⃣ Load the Dataset
# ============================================================

print("Downloading Earthquake dataset from USGS...")
url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/significant_month.csv"

try:
    df = pd.read_csv(url)
    print("✅ Dataset Loaded Successfully!")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

print("\nDataset preview:")
print(df.head())

# ============================================================
# 2️⃣ Data Cleaning
# ============================================================

df = df.dropna(subset=['latitude', 'longitude', 'mag'])
df = df[df['mag'] > 0]
df.reset_index(drop=True, inplace=True)

print("\nAfter Cleaning — Total Records:", len(df))

# ============================================================
# 3️⃣ Visualization: Global Basemap of Earthquakes
# ============================================================

print("\nGenerating global earthquake visualization...")

plt.figure(figsize=(14, 8))
m = Basemap(projection='mill', llcrnrlat=-60, urcrnrlat=80,
            llcrnrlon=-180, urcrnrlon=180, resolution='c')

# Draw map boundaries and features
m.drawcoastlines()
m.drawcountries()
m.drawmapboundary(fill_color='aqua')
m.fillcontinents(color='lightgreen', lake_color='aqua')

# Convert lat/lon to map coordinates
x, y = m(df['longitude'].values, df['latitude'].values)
m.scatter(x, y, s=df['mag'] ** 3, color='red', alpha=0.6, marker='o')

plt.title("🌋 Global Earthquake Visualization — Disaster-Prone Zones", fontsize=15)
plt.tight_layout()
plt.show()

# ============================================================
# 4️⃣ Machine Learning: Clustering Hotspots (KMeans)
# ============================================================

print("\nApplying KMeans Clustering to find disaster hotspots...")

coords = df[['latitude', 'longitude']]
kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(coords)
centers = kmeans.cluster_centers_

# ============================================================
# 5️⃣ Cluster Visualization
# ============================================================

plt.figure(figsize=(14, 8))
m = Basemap(projection='mill', llcrnrlat=-60, urcrnrlat=80,
            llcrnrlon=-180, urcrnrlon=180, resolution='c')

m.drawcoastlines()
m.drawcountries()
m.drawmapboundary(fill_color='lightblue')
m.fillcontinents(color='beige', lake_color='lightblue')

colors = ['red', 'blue', 'green', 'purple', 'orange']

for i in range(5):
    cluster_data = df[df['cluster'] == i]
    x, y = m(cluster_data['longitude'].values, cluster_data['latitude'].values)
    m.scatter(x, y, color=colors[i], label=f'Cluster {i}', alpha=0.6)

# Cluster centers
cx, cy = m(centers[:, 1], centers[:, 0])
m.scatter(cx, cy, marker='X', color='black', s=200, label='Cluster Centers')

plt.legend()
plt.title("🧭 Clustered Earthquake-Prone Zones (KMeans)", fontsize=15)
plt.tight_layout()
plt.show()

# ============================================================
# 6️⃣ Insights: Magnitude Distribution and Top Locations
# ============================================================

plt.figure(figsize=(8, 5))
plt.hist(df['mag'], bins=10, color='tomato', alpha=0.7)
plt.title("Distribution of Earthquake Magnitudes", fontsize=13)
plt.xlabel("Magnitude")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Top 10 most frequent locations
plt.figure(figsize=(8, 5))
df['place'].value_counts().head(10).plot(kind='barh', color='steelblue')
plt.title("Top 10 Earthquake-Prone Locations (Past Month)", fontsize=13)
plt.xlabel("Number of Events")
plt.tight_layout()
plt.show()

# ============================================================
# 7️⃣ Save Outputs
# ============================================================

output_file = "earthquake_analysis_output.csv"
df.to_csv(output_file, index=False)
print(f"\n✅ Output saved as: {output_file}")

print("\n🎯 Analysis Completed Successfully!")
print("You can open the CSV file for clustered results and visualization data.")
