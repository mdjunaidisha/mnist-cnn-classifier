import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()


x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0


x_train = np.expand_dims(x_train, -1)
x_test  = np.expand_dims(x_test, -1)


def build_model():
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, (3, 3), activation="relu")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_cnn")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

model = build_model()
model.summary()


history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)


test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")


os.makedirs("saved_model", exist_ok=True)
model.save("saved_model/mnist_cnn.keras")  


os.makedirs("demo_images", exist_ok=True)
preds = model.predict(x_test[:12])
pred_labels = np.argmax(preds, axis=1)

for i in range(12):
    img = (x_test[i].squeeze() * 255).astype("uint8")
    plt.figure(figsize=(2, 2))
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.title(f"pred: {pred_labels[i]} | true: {y_test[i]}")
    plt.savefig(f"demo_images/sample_{i}.png", bbox_inches="tight", pad_inches=0)
    plt.close()

print("✅ Training complete!")
print("✅ Model saved to: saved_model/mnist_cnn.keras")
print("✅ Demo images saved to: demo_images/")
