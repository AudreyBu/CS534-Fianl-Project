"""U-Net++ with ResNet50 encoder and decoder features for diagnosis."""

from importlib.metadata import version

import segmentation_models_pytorch as smp
import torch
from packaging.version import Version
from torch import nn


SUPPORTED_SMP_MINOR_VERSIONS = {(0, 5), (0, 6)}
DECODER_CHANNELS = (256, 128, 64, 32, 16)


class UNetPlusPlusResNet50Fusion(nn.Module):
    """Predict a lesion mask and diagnosis from shared U-Net++ features.

    The diagnosis head pools the last two encoder features and the first
    deepest decoder feature. This follows the feature-fusion idea in
    Aumente-Maestro et al. (2025).
    """

    def __init__(self, encoder_weights="imagenet", dropout=0.2):
        super().__init__()
        installed_version = Version(version("segmentation-models-pytorch"))
        if (installed_version.major,
                installed_version.minor) not in SUPPORTED_SMP_MINOR_VERSIONS:
            raise RuntimeError(
                "The fusion model requires segmentation-models-pytorch "
                f"0.5.x or 0.6.x; found {installed_version}."
            )

        if encoder_weights == "none":
            encoder_weights = None
        base_model = smp.UnetPlusPlus(
            encoder_name="resnet50",
            encoder_depth=5,
            encoder_weights=encoder_weights,
            decoder_channels=DECODER_CHANNELS,
            decoder_use_norm="batchnorm",
            decoder_attention_type=None,
            decoder_interpolation="nearest",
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
            nn.Linear(3328, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        for layer in self.classification_head:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        self._check_layout()

    def _check_layout(self):
        expected_blocks = {
            f"x_{row}_{column}"
            for column in range(4)
            for row in range(column + 1)
        }
        expected_blocks.add("x_0_4")
        if tuple(self.encoder.out_channels) != (1, 64, 256, 512, 1024, 2048):
            raise RuntimeError("Unexpected ResNet50 encoder channels.")
        if (self.decoder.depth != 4 or
                tuple(self.decoder.out_channels) != DECODER_CHANNELS or
                set(self.decoder.blocks) != expected_blocks):
            raise RuntimeError("Unexpected U-Net++ decoder layout.")

    def encode(self, images):
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("Images must have shape [batch, 1, height, width].")
        height, width = images.shape[-2:]
        if height < 32 or width < 32 or height % 32 or width % 32:
            raise ValueError("Image height and width must be multiples of 32.")
        return self.encoder(images)

    def decode_features(self, encoder_features):
        """
        The traversal uses the installed SMP blocks once each. Its layout is
        verified against SMP 0.5.0 and 0.6.0. The original decoder source is:
        https://github.com/qubvel-org/segmentation_models.pytorch/blob/
        v0.5.0/segmentation_models_pytorch/decoders/unetplusplus/decoder.py
        """
        if len(encoder_features) != 6:
            raise ValueError("The fusion decoder requires six encoder features.")

        levels = list(reversed(encoder_features[1:]))
        blocks = self.decoder.blocks
        depth = self.decoder.depth
        dense_features = {}

        for index in range(depth):
            block_name = f"x_{index}_{index}"
            dense_features[block_name] = blocks[block_name](
                levels[index], levels[index + 1]
            )

        for distance in range(1, depth):
            for start in range(depth - distance):
                end = start + distance
                skip_features = [
                    dense_features[f"x_{row}_{end}"]
                    for row in range(start + 1, end + 1)
                ]
                skip_features.append(levels[end + 1])
                block_name = f"x_{start}_{end}"
                dense_features[block_name] = blocks[block_name](
                    dense_features[f"x_{start}_{end - 1}"],
                    torch.cat(skip_features, dim=1)
                )

        final_feature = blocks[f"x_0_{depth}"](
            dense_features[f"x_0_{depth - 1}"]
        )
        return final_feature, dense_features["x_0_0"]

    def fuse_features(self, encoder_e4, encoder_e5, decoder_feature):
        features = (encoder_e4, encoder_e5, decoder_feature)
        for feature, channels in zip(features, (1024, 2048, 256)):
            if feature.ndim != 4 or feature.shape[1] != channels:
                raise ValueError("Unexpected feature shape for the fusion head.")
        pooled_features = [self.feature_pool(feature).flatten(1)
                           for feature in features]
        fused_features = torch.cat(pooled_features, dim=1)
        return self.classification_head(fused_features)

    def forward(self, images):
        encoder_features = self.encode(images)
        final_feature, decoder_feature = self.decode_features(encoder_features)
        segmentation_logits = self.segmentation_head(final_feature)
        classification_logits = self.fuse_features(
            encoder_features[-2], encoder_features[-1], decoder_feature
        )
        return segmentation_logits, classification_logits
