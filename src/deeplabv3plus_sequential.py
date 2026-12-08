"""DeepLabV3+/EfficientNet-B3 segmenter for the frozen pipeline."""


ENCODER_CHANNELS = (1, 40, 32, 48, 136, 384)
DECODER_CHANNELS = 256


def build_deeplabv3plus_segmenter(encoder_weights="imagenet"):
    """Build the segmentation-only first stage."""
    import segmentation_models_pytorch as smp

    if encoder_weights == "none":
        encoder_weights = None
    model = smp.DeepLabV3Plus(
        encoder_name="efficientnet-b3",
        encoder_weights=encoder_weights,
        in_channels=1,
        classes=1,
        activation=None,
        aux_params=None
    )
    if tuple(model.encoder.out_channels) != ENCODER_CHANNELS:
        raise RuntimeError("Unexpected EfficientNet-B3 encoder channels.")
    first_layer = model.segmentation_head[0]
    if getattr(first_layer, "in_channels", None) != DECODER_CHANNELS:
        raise RuntimeError("Unexpected DeepLabV3+ decoder channels.")
    return model
