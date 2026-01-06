import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Data: [Food Spending, Clothing Spending]
data = np.array([
    [20, 30],
    [30, 20],
    [40, 60],
    [50, 70],
    [10, 10],
    [60, 50],
    [30, 60]
])

# Apply K-Means
model = KMeans(n_clusters=3, random_state=0)
model.fit(data)

# Scatter plot
plt.scatter(data[:, 0], data[:, 1], c=model.labels_)
plt.xlabel("Food Spending")
plt.ylabel("Clothing Spending")
plt.title("Simple K-Means Clustering")
plt.show()
