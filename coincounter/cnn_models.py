"""CNN architectures for classifying single coin crops into 8 classes.

Two variants are compared:

* ``SmallCNN``  - a small VGG-style network trained from scratch
* ResNet-18     - pre-trained on ImageNet, re-used via transfer learning

Project : coincounter - Digital Image Processing group assignment (WS 2026)
Author  : Simen Cherubin
Date    : 2026-12-11
AI usage: implementation and debugging assisted by Claude (Anthropic);
          design decisions, review and testing by the author.
"""
import torch
from torch import nn
from torchvision import models

from coincounter.constants import CLASS_NAMES

NUM_CLASSES = len(CLASS_NAMES)


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions with batch norm and ReLU, then 2x2 max pooling.

    Two stacked 3x3 kernels see the same 5x5 area as one 5x5 kernel but need
    fewer parameters and add a second non-linearity (lecture book p. 49).
    The convolutions have no bias because the following batch norm has its
    own shift parameter, which would make the bias redundant.

    Parameters
    ----------
    in_channels : int
        Number of input feature maps.
    out_channels : int
        Number of output feature maps.

    Returns
    -------
    torch.nn.Sequential
        The block; it halves height and width.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SmallCNN(nn.Module):
    """Small VGG-style CNN trained from scratch.

    Four conv blocks double the number of feature maps while pooling halves
    the resolution (32 -> 64 -> 128 -> 256 maps; 96 -> 48 -> 24 -> 12 -> 6 px
    for a 96 px input). Global average pooling reduces every map to one value,
    so the classifier head stays tiny, which limits over-fitting on our small
    data set (lecture book p. 48, 56).

    Parameters
    ----------
    num_classes : int, optional
        Number of output classes (default 8).
    width : int, optional
        Feature maps of the first block (default 32).
    dropout : float, optional
        Dropout rate before the last layer (default 0.3).
    """

    def __init__(self, num_classes=NUM_CLASSES, width=32, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, width),
            conv_block(width, 2 * width),
            conv_block(2 * width, 4 * width),
            conv_block(4 * width, 8 * width),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pooling
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(8 * width, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        """He initialisation for conv layers, suited to ReLU (lecture book p. 50)."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")

    def forward(self, x):
        """Return class logits of shape ``(batch, num_classes)``.

        No softmax here: ``nn.CrossEntropyLoss`` expects raw logits and
        applies log-softmax internally (numerically more stable).
        """
        return self.classifier(self.pool(self.features(x)))


def build_resnet18(num_classes=NUM_CLASSES, pretrained=True):
    """ResNet-18 with a new output layer for our classes.

    Parameters
    ----------
    num_classes : int, optional
        Number of output classes (default 8).
    pretrained : bool, optional
        Load ImageNet weights (downloaded once by torchvision). Use False
        for tests without internet access.

    Returns
    -------
    torchvision.models.ResNet
        Model whose final layer ``fc`` maps 512 features to ``num_classes``.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    # Replace the 1000-class ImageNet head by a freshly initialised one
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def set_backbone_trainable(model, trainable_layers=()):
    """Freeze a ResNet except its head and the given residual stages.

    Transfer learning in two phases (lecture book pp. 66-68):
    first train only the new head (``trainable_layers=()``), then also
    unfreeze the top stage(s), e.g. ``("layer4",)``, with a smaller
    learning rate.

    Parameters
    ----------
    model : torchvision.models.ResNet
        Model returned by ``build_resnet18``.
    trainable_layers : tuple of str, optional
        Names of ResNet stages to unfreeze in addition to ``fc``.
    """
    for name, param in model.named_parameters():
        stage = name.split(".")[0]
        param.requires_grad = stage == "fc" or stage in trainable_layers


def build_model(name, pretrained=True):
    """Create a model by name.

    Parameters
    ----------
    name : {"small", "resnet18"}
        Architecture.
    pretrained : bool, optional
        Only for ResNet-18: load ImageNet weights.

    Returns
    -------
    torch.nn.Module
        The model.
    """
    if name == "small":
        return SmallCNN()
    if name == "resnet18":
        return build_resnet18(pretrained=pretrained)
    raise ValueError(f"unknown model: {name}")


def count_parameters(model, trainable_only=False):
    """Return the number of (trainable) parameters of a model."""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


def load_checkpoint(path, device="cpu"):
    """Load a model saved by ``scripts.train_cnn``.

    Parameters
    ----------
    path : str or pathlib.Path
        ``best.pt`` file of a training run.
    device : str, optional
        Device to map the weights to.

    Returns
    -------
    model : torch.nn.Module
        Model in eval mode.
    config : dict
        Training configuration stored with the weights.
    """
    # weights_only: unpickle tensors and plain Python types only, never run code from the file
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["model"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, config
