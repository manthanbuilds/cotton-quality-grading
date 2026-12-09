"""Model shape tests (skipped automatically when torch is not installed)."""
import pytest

torch = pytest.importorskip("torch")

from src import config  # noqa: E402
from src.models import FusionNet, ImageCNN  # noqa: E402
from src.trainer import random_flip  # noqa: E402


def test_image_cnn_output_shape():
    out = ImageCNN(n_classes=4)(torch.randn(5, 3, config.IMG_SIZE, config.IMG_SIZE))
    assert out.shape == (5, 4)


def test_fusion_output_shape():
    model = FusionNet(n_tab=len(config.HVI_COLUMNS), n_classes=4)
    out = model(torch.randn(5, 3, config.IMG_SIZE, config.IMG_SIZE),
                torch.randn(5, len(config.HVI_COLUMNS)))
    assert out.shape == (5, 4)


def test_random_flip_keeps_shape_and_values():
    x = torch.randn(8, 3, 16, 16)
    y = random_flip(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape
    assert torch.allclose(x.sum(), y.sum(), atol=1e-3)  # flips only rearrange pixels
