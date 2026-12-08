import torch
from torch.utils.data import TensorDataset

from scripts.run_joint_experiment import make_loader
from src.training import calculate_loss


def test_zero_mask_condition_has_no_segmentation_loss():
    class_logits = torch.zeros((2, 1), requires_grad=True)
    labels = torch.tensor([0.0, 1.0])
    seg_logits = torch.zeros((2, 1, 8, 8), requires_grad=True)
    masks = torch.zeros((2, 1, 8, 8))
    has_mask = torch.tensor([False, False])

    total, classification, segmentation = calculate_loss(
        class_logits, labels, seg_logits, masks, has_mask
    )
    assert segmentation.item() == 0.0
    assert total.item() == classification.item()


def test_segmentation_loss_uses_selected_masks():
    class_logits = torch.zeros((2, 1), requires_grad=True)
    labels = torch.tensor([0.0, 1.0])
    seg_logits = torch.zeros((2, 1, 8, 8), requires_grad=True)
    masks = torch.zeros((2, 1, 8, 8))
    masks[0] = 1.0
    has_mask = torch.tensor([True, False])

    total, classification, segmentation = calculate_loss(
        class_logits, labels, seg_logits, masks, has_mask
    )
    assert segmentation.item() > 0.0
    assert total.item() > classification.item()


def test_training_loader_drops_singleton_remainder():
    """Avoid a final one-item batch that cannot update ASPP BatchNorm."""
    dataset = TensorDataset(torch.arange(5))
    loader = make_loader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        seed=123
    )

    assert loader.drop_last
    assert [len(batch[0]) for batch in loader] == [4]
