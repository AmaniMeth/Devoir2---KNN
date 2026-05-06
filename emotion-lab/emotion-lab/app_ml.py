import cv2
import numpy as np
import joblib

# load models
svm = joblib.load("models/svm_model.pkl")
knn = joblib.load("models/knn_model.pkl")

emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

print(" ML Emotion Detection started (SVM)... press Q")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 3)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        #  IMPORTANT preprocessing EXACT match training
        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = face.flatten().reshape(1, -1)

        #  prediction (SVM better than KNN)
        pred = svm.predict(face)[0]
        emotion = emotions[pred]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 0, 0), 2)

    cv2.imshow("Emotion ML (SVM)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()