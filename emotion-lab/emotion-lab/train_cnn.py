import tensorflow as tf
from tensorflow.keras import layers, models
import os

img_size = 48
batch_size = 64

train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=(img_size, img_size),
    color_mode="grayscale",
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(img_size, img_size),
    color_mode="grayscale",
    batch_size=batch_size
)

train_ds = train_ds.map(lambda x, y: (x/255.0, y))
val_ds = val_ds.map(lambda x, y: (x/255.0, y))

model = models.Sequential([
    layers.Conv2D(32, 3, activation='relu', input_shape=(48,48,1)),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(7, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_ds, validation_data=val_ds, epochs=20)

os.makedirs("models", exist_ok=True)
model.save("models/cnn_model.h5")

print(" CNN TRAINING DONE")