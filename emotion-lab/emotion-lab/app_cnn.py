import cv2
import numpy as np
import tensorflow as tf

#  charger le modèle CNN entraîné
model = tf.keras.models.load_model("models/cnn_model.h5")

#  classes FER2013
emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

#  détecteur de visage OpenCV
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

#  webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Webcam non détectée")
    exit()

print(" Emotion detection started... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Frame error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 3)

    for (x, y, w, h) in faces:
        #  extraction visage
        face = gray[y:y+h, x:x+w]

        #  preprocessing EXACT CNN training
        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)
        face = np.expand_dims(face, axis=-1)

        # 🔮 prediction
        pred = model.predict(face, verbose=0)
        emotion = emotions[np.argmax(pred)]

        #  affichage
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2)

    cv2.imshow("Emotion Detection CNN", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()