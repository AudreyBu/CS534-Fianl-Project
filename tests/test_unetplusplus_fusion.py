import torch

from src.unetplusplus_fusion import UNetPlusPlusResNet50Fusion


def test_unetplusplus_fusion_uses_attached_feature_dimensions():
    model = UNetPlusPlusResNet50Fusion("none", dropout=0.0).eval()
    assert model.classification_head[0].in_features == 3328
    assert model.classification_head[0].out_features == 256
    with torch.no_grad():
        segmentation, classification = model(torch.zeros(2, 1, 64, 64))
    assert segmentation.shape == (2, 1, 64, 64)
    assert classification.shape == (2, 1)


def test_classification_gradient_reaches_deep_decoder_feature():
    model = UNetPlusPlusResNet50Fusion("none", dropout=0.0).train()
    _, classification = model(torch.zeros(2, 1, 64, 64))
    classification.sum().backward()
    assert any(parameter.grad is not None for parameter in model.decoder.parameters())
    assert not any(
        parameter.grad is not None
        for parameter in model.segmentation_head.parameters()
    )
