"""Fast unit tests that need neither the dataset nor a GPU."""

import numpy as np
import pytest
import torch
from torch import nn

from cnn_classifier.data import build_transforms
from cnn_classifier.evaluation import compute_metrics
from cnn_classifier.model import ImageCNN
from cnn_classifier.training import EarlyStopping


def test_model_returns_one_logit_per_class():
    assert ImageCNN(num_classes=10)(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_every_convolution_is_followed_by_activation_and_pooling():
    blocks = list(ImageCNN().features)
    assert len(blocks) >= 3
    for block in blocks:
        kinds = [type(layer) for layer in block]
        assert kinds == [nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d]


def test_model_rejects_too_many_pooling_layers():
    with pytest.raises(ValueError):
        ImageCNN(image_size=8)


def test_only_training_transform_is_random():
    image = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    clean, augmented = build_transforms(False), build_transforms(True)
    assert clean(image).shape == augmented(image).shape == (3, 32, 32)
    assert torch.equal(clean(image), clean(image))
    assert not torch.equal(augmented(image), augmented(image))


def test_early_stopping_respects_patience_and_keeps_best_weights():
    model = nn.Linear(1, 1, bias=False)
    stopper = EarlyStopping(patience=2)
    decisions = []
    for epoch, loss in enumerate([1.0, 0.5, 0.6, 0.7], start=1):
        nn.init.constant_(model.weight, epoch)
        decisions.append(stopper.should_stop(epoch, loss, model))
    assert decisions == [False, False, False, True]
    assert stopper.best_epoch == 2
    assert stopper.best_state["weight"].item() == 2


def test_early_stopping_waits_for_min_epochs():
    stopper = EarlyStopping(patience=1, min_epochs=3)
    model = nn.Linear(1, 1)
    decisions = [stopper.should_stop(e, float(e), model) for e in (1, 2, 3)]
    assert decisions == [False, False, True]


def test_metrics_match_hand_computed_values():
    _, report, matrix = compute_metrics(
        np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ["a", "b"]
    )
    assert matrix.tolist() == [[1, 1], [0, 2]]
    assert report["a"]["precision"] == 1.0
    assert report["a"]["recall"] == 0.5
    assert report["b"]["precision"] == pytest.approx(2 / 3)
    assert report["accuracy"] == 0.75
