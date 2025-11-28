import matplotlib.pyplot as plt
methods = ["mice", "mean", "knn"]
brier_score = [0.073725, 0.081142, 0.074621]

plt.figure(figsize=(8, 6))
plt.bar(methods, brier_score)

plt.title("Brier Score (Zoomed)")
plt.ylabel("Brier Score")

# 🔍 Zoom in around the values
plt.ylim(0.07, 0.083)

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
