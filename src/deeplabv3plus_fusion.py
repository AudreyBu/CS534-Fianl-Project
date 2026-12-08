"""DeepLabV3+ with EfficientNet-B3 encoder/decoder feature fusion."""

import torch
from torch import nn


ENCODER_CHANNELS = (1, 40, 32, 48, 136, 384)
DECODER_CHANNELS = 256
FUSION_CHANNELS = 136 + 384 + DECODER_CHANNELS


class DeepLabV3PlusEfficientNetB3Fusion(nn.Module):
    """Predict segmentation and diagnosis from shared DeepLabV3+ features.

    The diagnosis head pools the last two encoder features and the final
    decoder feature. The predicted mask itself is not a classifier input.
    """

    def __init__(self, encoder_weights="imagenet", dropout=0.2):
        super().__init__()
        import segmentation_models_pytorch as smp

        if encoder_weights == "none":
            encoder_weights = None

        base_model = smp.DeepLabV3Plus(
            encoder_name="efficientnet-b3",
            encoder_weights=encoder_weights,
            in_channels=1,
            classes=1,
            activation=None,
            aux_params=None
        )
        self.encoder = base_model.encoder
        self.decoder = base_model.decoder
        self.segmentation_head = base_model.segmentation_head
        self.feature_pool = nn.AdaptiveAvgPool2d(1)
        self.classification_head = nn.Sequential(
            nn.Linear(FUSION_CHANNELS, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        self._initialize_classification_head()
        self._check_layout()

    def _initialize_classification_head(self):
        """Match the initialization used by the U-Net++ fusion head."""
        for layer in self.classification_head:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def _check_layout(self):
        """Fail clearly if a library update changes expected dimensions."""
        if tuple(self.encoder.out_channels) != ENCODER_CHANNELS:
            raise RuntimeError(
                "Unexpected EfficientNet-B3 encoder channels: "
                f"{tuple(self.encoder.out_channels)}"
            )
        first_layer = self.segmentation_head[0]
        if getattr(first_layer, "in_channels", None) != DECODER_CHANNELS:
            raise RuntimeError("Unexpected DeepLabV3+ decoder channels.")

    def fuse_features(self, encoder_e4, encoder_e5, decoder_feature):
        """Pool and concatenate two encoder levels and one decoder level."""
        features = (encoder_e4, encoder_e5, decoder_feature)
        expected_channels = (136, 384, DECODER_CHANNELS)
        for feature, channels in zip(features, expected_channels):
            if feature.ndim != 4 or feature.shape[1] != channels:
                raise ValueError(
                    f"Expected a 4D {channels}-channel fusion feature, "
                    f"received shape {tuple(feature.shape)}"
                )
        pooled = [self.feature_pool(feature).flatten(1) for feature in features]
        return self.classification_head(torch.cat(pooled, dim=1))

    def forward(self, images):
        """Return segmentation logits followed by classification logits."""
        encoder_features = self.encoder(images)
        decoder_feature = self.decoder(encoder_features)
        segmentation_logits = self.segmentation_head(decoder_feature)
        classification_logits = self.fuse_features(
            encoder_features[-2], encoder_features[-1], decoder_feature
        )
        return segmentation_logits, classification_logits
