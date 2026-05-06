import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import os

os.makedirs("models", exist_ok=True)

# 🔥 SIMULATION dataset (à remplacer plus tard par vrais features visage)
X = np.random.rand(200, 50)   # 50 features visage
y = np.random.randint(0, 7, 200)  # 7 emotions

# 🎯 KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)
joblib.dump(knn, "models/knn_model.pkl")

# 🎯 SVM
svm = SVC(probability=True)
svm.fit(X, y)
joblib.dump(svm, "models/svm_model.pkl")

print("✅ Models trained and saved!")