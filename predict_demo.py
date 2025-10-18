import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import os


model_path = "saved_model/mnist_cnn.keras"
model = keras.models.load_model(model_path)
print(f"✅ Loaded model from: {model_path}")


img_path = "demo_images/sample_0.png"


img = image.load_img(img_path, color_mode='grayscale', target_size=(28, 28))
img_array = image.img_to_array(img)
img_array = img_array.astype("float32") / 255.0
img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

# 3. Predict
pred = model.predict(img_array)
pred_label = np.argmax(pred, axis=1)[0]

print(f"🧠 Predicted digit: {pred_label}")

# 4. Display the image
plt.imshow(img_array.squeeze(), cmap='gray')
plt.title(f"Predicted: {pred_label}")
plt.axis('off')
plt.show()
