# xray-classifier-numpy

A binary chest X-ray classifier (pneumonia vs normal) built from scratch using only NumPy — no PyTorch, no TensorFlow, no ML frameworks.

## Why

Most ML education skips the fundamentals and jumps straight to `model.fit()`. This project exists to understand what actually happens under the hood — forward propagation, backpropagation, and gradient descent implemented from first principles.

## Architecture

- **Input:** 64×64 greyscale chest X-ray, flattened to a 4096-length vector
- **Hidden layer:** 64 neurons, ReLU activation, He initialisation
- **Output layer:** 1 neuron, sigmoid activation
- **Loss:** Binary cross-entropy
- **Optimiser:** Vanilla gradient descent

## Results

| Metric | Train | Validation | Test | All-pneumonia baseline (Test) |
|---|---|---|---|---|
| Accuracy | 94.8% | 93.5% | 76.6% | 62.5% |
| Precision | 0.957 | 0.940 | 0.733 | 0.625 |
| Recall | 0.973 | 0.977 | 0.985 | 1.000 |
| Specificity | 0.876 | 0.799 | 0.402 | 0.000 |
| F1 Score | 0.965 | 0.958 | 0.840 | 0.769 |

Training and validation accuracy track closely (94.8% vs 93.5%), suggesting the model is not simply memorising training samples (subject to the patient-leakage caveat below). The drop to test (76.6%) likely reflects the known distribution mismatch in the Kaggle train/test split, though this has not been isolated experimentally. Test F1 (0.840) is meaningfully above the all-pneumonia baseline (0.769).

Hyperparameters: lr=0.005, 1000 epochs, seed=42, 80/20 train/val split.

**Note on tuning:** Learning rate and epoch count were initially chosen while observing test-set performance, so the test figures are not a fully untouched estimate. The current pipeline evaluates the test set once, after training. Future work: tune hyperparameters on the validation set only.

**Note on validation split:** Images are split randomly at file level; patient-level splitting was not applied and validation accuracy may be optimistic if the same patient appears in both sets.

**Planned improvements:** ROC-AUC, class weighting, multi-seed evaluation, patient-level validation split.

## Next Step

Extending this to a CNN to leverage spatial structure via convolutional filters - the standard approach for medical image classification.

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Kaggle, Paul Mooney.