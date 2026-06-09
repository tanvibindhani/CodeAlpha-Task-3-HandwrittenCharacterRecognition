# Handwritten Character Recognition using CNN

## Overview

This project was developed as part of the CodeAlpha Machine Learning Internship.

The objective is to recognize handwritten digits using Deep Learning and Computer Vision techniques.

A Convolutional Neural Network (CNN) is trained on the MNIST dataset and achieves high classification accuracy.

---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- OpenCV
- Scikit-learn

---

## Dataset

MNIST Handwritten Digits Dataset

- 60,000 training images
- 10,000 testing images
- 10 digit classes (0–9)

---

## Model Architecture

1. Convolution Layer (32 filters)
2. Max Pooling Layer
3. Convolution Layer (64 filters)
4. Max Pooling Layer
5. Flatten Layer
6. Dense Layer (128 neurons)
7. Output Layer (10 classes)

---

## Results

The model achieves approximately 98–99% test accuracy on the MNIST dataset.

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train model:

```bash
python train_model.py
```

Predict custom digit:

```bash
python predict_digit.py
```

---

## Future Enhancements

- EMNIST alphabet recognition
- Full word recognition
- CRNN-based sequence modeling
- Real-time handwriting detection
