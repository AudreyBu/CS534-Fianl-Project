"""Frozen segmenter followed by an efficient two-input classifier."""

import torch
from torch import nn


SEQUENTIAL_MODELS = (
    "unetplusplus_sequential",
    "deeplabv3plus_sequential",
)
CLASSIFIER_CHANNELS = (32, 64, 128, 256)


class ConvStage(nn.Sequential):
    """Downsample once, then refine at a fixed channel width."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=2,
                padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels, kernel_size=3, stride=1,
                padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class SequentialImageClassifier(nn.Module):
    """One compact encoder for an image or an image/ROI pair."""

    def __init__(self, input_channels, dropout=0.2):
        super().__init__()
        if input_channels not in (1, 2):
            raise ValueError("The classifier accepts one or two input channels.")
        stages = []
        current_channels = input_channels
        for output_channels in CLASSIFIER_CHANNELS:
            stages.append(ConvStage(current_channels, output_channels))
            current_channels = output_channels
        self.encoder = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CLASSIFIER_CHANNELS[-1], 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self._initialize_head()

    def _initialize_head(self):
        for layer in self.head:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, classifier_input):
        features = self.encoder(classifier_input)
        return self.head(self.pool(features).flatten(1))


def build_segmenter(model_name, encoder_weights="imagenet"):
    """Build the first-stage segmenter assigned to an experiment."""
    if model_name == "unetplusplus_sequential":
        from src.unetplusplus_sequential import build_unetplusplus_segmenter
        return build_unetplusplus_segmenter(encoder_weights)
    if model_name == "deeplabv3plus_sequential":
        from src.deeplabv3plus_sequential import (
            build_deeplabv3plus_segmenter,
        )
        return build_deeplabv3plus_segmenter(encoder_weights)
    raise ValueError(f"Unknown frozen sequential model: {model_name}")


def make_classifier_input(images, mask_probabilities=None):
    """Create the image-only baseline or full-image/ROI two-channel input."""
    if mask_probabilities is None:
        return images
    if mask_probabilities.shape != images.shape:
        raise ValueError("Images and predicted masks must have matching shapes.")
    masked_images = images * mask_probabilities
    return torch.cat((images, masked_images), dim=1)


class FrozenSequentialPipeline(nn.Module):
    """Run a frozen segmenter and then a separately trained classifier."""

    def __init__(self, classifier, segmenter=None):
        super().__init__()
        self.segmenter = segmenter
        self.classifier = classifier
        if self.segmenter is not None:
            self.freeze_segmenter()

    def freeze_segmenter(self):
        self.segmenter.eval()
        self.segmenter.requires_grad_(False)
        for parameter in self.segmenter.parameters():
            parameter.grad = None

    def train(self, mode=True):
        super().train(mode)
        if self.segmenter is not None:
            self.segmenter.eval()
        return self

    def forward(self, images):
        if self.segmenter is None:
            segmentation_logits = torch.zeros_like(images)
            classifier_input = make_classifier_input(images)
        else:
            with torch.no_grad():
                segmentation_logits = self.segmenter(images)
                mask_probabilities = torch.sigmoid(segmentation_logits)
            classifier_input = make_classifier_input(
                images, mask_probabilities
            )
        classification_logits = self.classifier(classifier_input)
        return segmentation_logits, classification_logits
