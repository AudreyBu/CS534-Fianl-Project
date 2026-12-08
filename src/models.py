"""Registry for the four formal model variants in this repository."""


MODEL_ENCODERS = {
    "deeplabv3plus_fusion": "efficientnet-b3",
    "unetplusplus_fusion": "resnet50",
    "deeplabv3plus_sequential": "efficientnet-b3",
    "unetplusplus_sequential": "resnet50",
}

JOINT_MODELS = ("deeplabv3plus_fusion", "unetplusplus_fusion")
SEQUENTIAL_MODELS = (
    "deeplabv3plus_sequential",
    "unetplusplus_sequential",
)
ALL_MODELS = JOINT_MODELS + SEQUENTIAL_MODELS


def get_model_encoder(model_name):
    """Return the fixed encoder assigned to a formal model."""
    if model_name not in MODEL_ENCODERS:
        raise ValueError(f"Unknown model: {model_name}")
    return MODEL_ENCODERS[model_name]


def make_model(model_name, encoder_weights="imagenet", dropout=0.2):
    """Build one of the two jointly trained feature-fusion models."""
    if model_name == "deeplabv3plus_fusion":
        from src.deeplabv3plus_fusion import (
            DeepLabV3PlusEfficientNetB3Fusion,
        )
        return DeepLabV3PlusEfficientNetB3Fusion(
            encoder_weights=encoder_weights, dropout=dropout
        )
    if model_name == "unetplusplus_fusion":
        from src.unetplusplus_fusion import UNetPlusPlusResNet50Fusion
        return UNetPlusPlusResNet50Fusion(
            encoder_weights=encoder_weights, dropout=dropout
        )
    if model_name in SEQUENTIAL_MODELS:
        raise ValueError(
            "Sequential models use scripts/run_sequential_experiment.py."
        )
    raise ValueError(f"Unknown model: {model_name}")
