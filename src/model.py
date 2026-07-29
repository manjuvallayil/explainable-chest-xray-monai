"""DenseNet121 transfer learning for binary chest X-ray classification.

DenseNet121 is used deliberately, not arbitrarily: it's the architecture MONAI's
own tutorials use for chest X-ray classification, and its dense connectivity
suits the subtle, diffuse texture differences (lung opacity) this task hinges on.
Training happens in two stages:
1. ``build_model(freeze_backbone=True)`` + ``fit(..., epochs=8, lr=1e-4)`` —
   linear probing: only the new classification head trains, backbone frozen.
   Fast, and a reasonable baseline, but Grad-CAM on a fully-generic
   ImageNet-frozen backbone tends to localize diffusely rather than to
   lung-specific regions, since those features were never adapted to X-rays.
2. ``unfreeze_last_block(model)`` + ``fit(..., epochs=5, lr=1e-5)`` — also
   fine-tunes the last dense block (the same block Grad-CAM targets in
   ``explain.py``), so its features become task-adapted. This measurably
   improved both accuracy and Grad-CAM localization quality in testing, at
   the cost of ~10x longer training (still just minutes on M1 MPS, not
   hours). The lower learning rate avoids wrecking pretrained weights.

Grad-CAM works on frozen layers too, as long as the input tensor requires
grad (see ``explain.py``) — freezing weights doesn't block gradients from
flowing back through activations. Stage 2 isn't required for Grad-CAM to
run; it's there because it makes the explanations more meaningful.
"""

import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(freeze_backbone: bool = True) -> nn.Module:
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    # Grayscale chest X-rays are loaded as single-channel; DenseNet121 expects 3.
    # MONAI's ScaleIntensityD output is repeated to 3 channels at train/inference time
    # (see train_one_epoch / predict), so the pretrained first conv is left untouched.
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, 2)
    return model


def unfreeze_last_block(model: nn.Module) -> None:
    """Unfreeze denseblock4 + norm5 (the block explain.py's Grad-CAM targets) for stage-2 fine-tuning."""
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True
    for param in model.features.norm5.parameters():
        param.requires_grad = True


def to_three_channel(images: torch.Tensor) -> torch.Tensor:
    """Repeat a single-channel batch to 3 channels for the ImageNet-pretrained backbone."""
    if images.shape[1] == 1:
        return images.repeat(1, 3, 1, 1)
    return images


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for batch in loader:
        images = to_three_channel(batch["image"]).to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()
    running_loss = 0.0
    for batch in loader:
        images = to_three_channel(batch["image"]).to(device)
        labels = batch["label"].to(device)
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int = 8,
    lr: float = 1e-4,
) -> dict:
    model.to(device)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=lr
    )
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = evaluate_loss(model, val_loader, loss_fn, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"epoch {epoch + 1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
    return history
