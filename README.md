# CIFAR-10 Image Classification using CNN

## About the project

This project uses a Convolutional Neural Network (CNN), built with PyTorch, to classify images into 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

Image classification is useful in real-world applications such as self-driving cars, facial recognition and object detection. I did this project to understand how deep learning models can recognize and classify images automatically.

## Dataset

CIFAR-10 has 60,000 colour images of size 32x32. They are split as follows:

- Training: 45,000
- Validation: 5,000
- Testing: 10,000

The dataset (about 170 MB) downloads automatically the first time the project runs.

## Model

- 4 convolution blocks (convolution, batch norm, ReLU, max pooling)
- 2 fully connected layers with dropout

Convolution helps the model identify important features in images, such as edges, shapes and patterns. ReLU adds non-linearity, allowing the model to learn complex patterns. Max pooling reduces the image feature size while keeping the most important information.

## Training

- Augmentation: random flip, rotation, shift and zoom (training images only)
- Optimizer: AdamW
- Early stopping: stops after 6 epochs without improvement in validation loss
- Training stopped at epoch 36, and the best model was from epoch 30

Data augmentation creates different variations of training images, helping the model generalize better and reducing overfitting. Early stopping prevents unnecessary training by stopping when the model's performance stops improving.

## Results

Test accuracy: **86.3%**

| | Class | F1-score |
|---|---|---|
| Best | automobile | 0.94 |
| Weakest | cat | 0.73 |

![Training curves](results/training_curves.png)

![Confusion matrix](results/confusion_matrix.png)

Cats and dogs can sometimes be confused because they share similar features, such as body shapes, fur and facial structures. Their small 32x32 image size also makes it difficult for the model to identify fine details.

## How to run

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py --evaluate-only
```

To train again, run `main.py` without `--evaluate-only`.

## What I learned

- Learned how Convolutional Neural Networks (CNNs) work for image classification.
- Gained practical experience with PyTorch, image preprocessing and data augmentation.
- Understood model training, validation, testing and performance evaluation.

## Acknowledgement

I used Claude (an AI assistant) to help with understanding concepts, code guidance and project development. I reviewed and worked with the generated code to understand the implementation.
