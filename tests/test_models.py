import torch

from src.frozen_sequential import (
    FrozenSequentialPipeline,
    SequentialImageClassifier,
    build_segmenter,
)
from src.models import ALL_MODELS, MODEL_ENCODERS, make_model


def test_registry_contains_only_the_four_formal_models():
    assert set(ALL_MODELS) == {
        "deeplabv3plus_fusion",
        "unetplusplus_fusion",
        "deeplabv3plus_sequential",
        "unetplusplus_sequential",
    }
    assert MODEL_ENCODERS["deeplabv3plus_fusion"] == "efficientnet-b3"
    assert MODEL_ENCODERS["unetplusplus_fusion"] == "resnet50"


def test_joint_model_output_shapes():
    for name in ("deeplabv3plus_fusion", "unetplusplus_fusion"):
        model = make_model(name, encoder_weights="none", dropout=0.0).eval()
        with torch.no_grad():
            segmentation, classification = model(torch.zeros(2, 1, 64, 64))
        assert segmentation.shape == (2, 1, 64, 64)
        assert classification.shape == (2, 1)


def test_sequential_model_output_shapes():
    for name in ("deeplabv3plus_sequential", "unetplusplus_sequential"):
        segmenter = build_segmenter(name, "none")
        classifier = SequentialImageClassifier(input_channels=2, dropout=0.0)
        model = FrozenSequentialPipeline(classifier, segmenter).eval()
        with torch.no_grad():
            segmentation, classification = model(torch.zeros(2, 1, 64, 64))
        assert segmentation.shape == (2, 1, 64, 64)
        assert classification.shape == (2, 1)
