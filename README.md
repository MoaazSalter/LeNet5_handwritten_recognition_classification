# LeNet-5 MNIST Classification

A Keras implementation of the LeNet-5 convolutional neural network for handwritten digit recognition, trained on the MNIST dataset.

## Results

| Metric | Value |
|--------|-------|
| Training Accuracy | 99.37% |
| Validation Accuracy | 98.63% |
| Epochs | 50 |
| Optimizer | SGD (lr=0.01) |

## Architecture

LeNet-5 is one of the earliest CNNs. This implementation follows the original architecture with ReLU activations instead of tanh.

```
Input (28×28×1)
→ Conv2D (6 filters, 5×5, same padding, ReLU)
→ MaxPooling2D (2×2)
→ Conv2D (16 filters, 5×5, ReLU)
→ MaxPooling2D (2×2)
→ Flatten
→ Dense (120, ReLU)
→ Dense (84, ReLU)
→ Dense (10, Softmax)
```

## Dataset

MNIST — 70,000 grayscale images of handwritten digits (0–9), 28×28 pixels.

- Training samples: 60,000
- Test samples: 10,000

## Requirements

```
tensorflow
keras
numpy
matplotlib
scikit-learn
seaborn
```

Install with:

```bash
pip install tensorflow numpy matplotlib scikit-learn seaborn
```

## Usage

Open and run `lenet5_mnist.ipynb` sequentially. All data is downloaded automatically via `keras.datasets.mnist`.

## Notebook Structure

1. Data loading and exploration
2. Preprocessing — reshape, normalize, one-hot encode
3. Model architecture
4. Training
5. Accuracy and loss curves
6. Evaluation — test accuracy and confusion matrix

## Author

**Moaaz Ahmed**
- GitHub: [@Moaaz Ahmed](https://github.com/MoaazSalter)