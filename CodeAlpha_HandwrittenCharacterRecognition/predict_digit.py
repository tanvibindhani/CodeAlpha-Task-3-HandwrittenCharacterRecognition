import tensorflow as tf
import cv2
import numpy as np

# Load trained model
model = tf.keras.models.load_model(
    "handwritten_model.h5"
)

# Load image
image = cv2.imread(
    "images/test_digit.png",
    cv2.IMREAD_GRAYSCALE
)

# Resize to MNIST format
image = cv2.resize(image, (28, 28))

# Invert colors if needed
image = 255 - image

# Normalize
image = image / 255.0

# Reshape
image = image.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(image)

digit = np.argmax(prediction)

print(f"Predicted Digit: {digit}")