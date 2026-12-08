"""U-Net++/ResNet50 segmenter for the frozen pipeline."""


DECODER_CHANNELS = (256, 128, 64, 32, 16)


def build_unetplusplus_segmenter(encoder_weights="imagenet"):
    """Build the segmentation-only first stage using Alina's dimensions."""
    import segmentation_models_pytorch as smp

    if encoder_weights == "none":
        encoder_weights = None
    model = smp.UnetPlusPlus(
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
    expected_encoder = (1, 64, 256, 512, 1024, 2048)
    if tuple(model.encoder.out_channels) != expected_encoder:
        raise RuntimeError("Unexpected ResNet50 encoder channels.")
    if tuple(model.decoder.out_channels) != DECODER_CHANNELS:
        raise RuntimeError("Unexpected U-Net++ decoder channels.")
    return model
