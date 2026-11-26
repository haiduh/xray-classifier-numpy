# xray-classifier-numpy

A binary chest X-ray classifier (pneumonia vs normal) built from scratch using only NumPy - no PyTorch, no TensorFlow, no ML frameworks.

## Why

Most ML education skips the fundamentals and jumps straight to `model.fit()`. This project exists to understand what actually happens under the hood - forward propagation, backpropagation, and gradient descent implemented from first principles.

## Architecture

- **Input:** 64×64 greyscale chest X-ray, flattened to a 4096-length vector
- **Hidden layer:** 64 neurons, ReLU activation, He initialisation
- **Output layer:** 1 neuron, sigmoid activation
- **Loss:** Binary cross-entropy
- **Optimiser:** Vanilla gradient descent

## Results

| Metric | Train | Test |
|---|---|---|
| Accuracy | 83.3% | 66.5% |
| Precision | 0.821 | 0.652 |
| Recall | 0.993 | 0.997 |
| F1 Score | 0.899 | 0.788 |
| All-pneumonia baseline | 74.3% | 62.5% |

The model achieves near-perfect recall (0.997) on the test set, missing only 1 pneumonia case out of 390, but at the cost of precision, flagging 208 normal patients as positive. This reflects the class imbalance in the training data (74% pneumonia in train) biasing the network toward positive predictions. Accuracy alone is misleading here; the gap between precision and recall tells the real story.

The train/test accuracy gap (83% vs 67%) indicates overfitting, compounded by a known distribution mismatch in the Kaggle dataset's train/test split. These are the documented limitations of fully-connected networks on raw pixel data - the motivation for extending this to a CNN.

## Next Step

Extending this to a CNN to leverage spatial structure via convolutional filters - the standard approach for medical image classification.

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) - Kaggle, Paul Mooney.