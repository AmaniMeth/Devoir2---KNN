import cv2
import numpy as np
import os
import joblib
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

print(" Loading dataset...")

X = []
y = []

classes = sorted(os.listdir("dataset/train"))

for label, emotion in enumerate(classes):
    folder = os.path.join("dataset/train", emotion)

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        img = cv2.imread(path, 0)
        if img is None:
            continue

        img = cv2.resize(img, (48, 48))
        img = img.astype("float32") / 255.0
        img = img.flatten()

        X.append(img)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Dataset size:", X.shape)

#  SVM (meilleur)
svm = SVC(kernel='linear', probability=True)
svm.fit(X, y)
joblib.dump(svm, "models/svm_model.pkl")

#  KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X, y)
joblib.dump(knn, "models/knn_model.pkl")

print("ML MODELS CREATED")