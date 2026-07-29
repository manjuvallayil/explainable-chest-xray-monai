"""Grad-CAM explainability using MONAI's own visualize module.

Using monai.visualize.GradCAM (rather than a third-party library like captum)
keeps the whole pipeline inside one framework end-to-end.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from monai.visualize import GradCAM

from src.model import to_three_channel

# Last conv block of DenseNet121's dense connectivity, before global pooling.
TARGET_LAYER = "features.denseblock4.denselayer16.conv2"


def make_gradcam(model: torch.nn.Module) -> GradCAM:
    return GradCAM(nn_module=model, target_layers=TARGET_LAYER)


def explain_single(
    cam: GradCAM, image: torch.Tensor, device: torch.device, class_idx: int = 1
) -> np.ndarray:
    """image: single-sample CHW tensor (1 channel). Returns an HxW heatmap in [0, 1]."""
    batch = to_three_channel(image.unsqueeze(0)).to(device)
    # Grad-CAM needs gradients to reach the target layer's activations. With a
    # frozen backbone (see model.py), the input must explicitly require grad,
    # otherwise no autograd graph is built and the backward hook never fires.
    batch.requires_grad_(True)
    heatmap = cam(x=batch, class_idx=class_idx)  # shape: (1, 1, H, W)
    return heatmap.squeeze().detach().cpu().numpy()


def plot_overlay(image: torch.Tensor, heatmap: np.ndarray, title: str = "") -> plt.Figure:
    """image: single-channel CHW tensor as loaded (pre-3-channel-repeat)."""
    img_np = image.squeeze().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title("X-ray")
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(img_np, cmap="gray")
    axes[2].imshow(heatmap, cmap="jet", alpha=0.4)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
