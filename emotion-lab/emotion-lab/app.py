import cv2
import numpy as np
import joblib
from utils.face_utils import detect_faces

#  load models
knn = joblib.load("models/knn_model.pkl")
svm = joblib.load("models/svm_model.pkl")

emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

cap = cv2.VideoCapture(0)

print(" Webcam started... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces, gray = detect_faces(frame)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (50, 1)).flatten().reshape(1, -1)

        #  prediction (KNN here)
        pred = knn.predict(face)[0]

        label = emotions[pred % len(emotions)]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()