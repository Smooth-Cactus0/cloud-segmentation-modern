"""Ensemble inference for multiple models."""

import torch


def load_model(checkpoint_path: str, model_type: str = None, **kwargs) -> torch.nn.Module:
    """Load a trained model from checkpoint."""
    from src.lightning_module import CloudSegModule
    module = CloudSegModule.load_from_checkpoint(checkpoint_path, map_location="cpu")
    module.eval()
    return module.model


def ensemble_predict(
    models: list[torch.nn.Module],
    image: torch.Tensor,
    tta: bool = True,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ensemble inference with optional horizontal flip TTA.

    Args:
        models: list of trained models
        image: (1, 3, H, W) input tensor
        tta: whether to use horizontal flip TTA
        device: device to run on

    Returns:
        seg_probs: (4, H, W) averaged segmentation probabilities
        cls_probs: (4,) averaged classification probabilities
    """
    all_seg = []
    all_cls = []

    image = image.to(device)

    for model in models:
        model = model.to(device)
        model.eval()

        with torch.no_grad():
            seg_logits, cls_logits = model(image)
            seg_prob = torch.sigmoid(seg_logits)
            cls_prob = torch.sigmoid(cls_logits)

            if tta:
                flipped = torch.flip(image, dims=[-1])
                seg_f, cls_f = model(flipped)
                seg_prob_f = torch.sigmoid(seg_f)
                seg_prob_f = torch.flip(seg_prob_f, dims=[-1])
                cls_prob_f = torch.sigmoid(cls_f)

                seg_prob = (seg_prob + seg_prob_f) / 2
                cls_prob = (cls_prob + cls_prob_f) / 2

            all_seg.append(seg_prob)
            all_cls.append(cls_prob)

    avg_seg = torch.stack(all_seg).mean(dim=0).squeeze(0)
    avg_cls = torch.stack(all_cls).mean(dim=0).squeeze(0)

    return avg_seg, avg_cls
