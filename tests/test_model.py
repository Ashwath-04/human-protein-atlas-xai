import numpy as np
import torch
import torch.nn as nn

from training.gradcam import GradCAM, gradient_x_input, heatmap_rgb, overlay
from training.losses import FocalLoss, build_loss, pos_weights
from training.model import adapt_first_conv, build_model, load_checkpoint


def test_output_shape_is_28_logits():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 4, 224, 224))
    assert out.shape == (2, 28)
    assert model.features[0][0].in_channels == 4


def test_first_conv_preserves_rgb_and_inits_yellow():
    conv = nn.Conv2d(3, 8, 3, bias=False)
    new = adapt_first_conv(conv, 4, "mean_rg")
    assert new.weight.shape == (8, 4, 3, 3)
    torch.testing.assert_close(new.weight[:, :3], conv.weight)
    torch.testing.assert_close(new.weight[:, 3], 0.5 * (conv.weight[:, 0] + conv.weight[:, 1]))
    zero = adapt_first_conv(conv, 4, "zeros")
    x = torch.randn(1, 3, 16, 16)
    x4 = torch.cat([x, torch.randn(1, 1, 16, 16)], 1)
    torch.testing.assert_close(zero(x4), conv(x))  # 'zeros' reproduces the RGB response exactly


def test_checkpoint_roundtrip(tiny_checkpoint):
    model, meta = load_checkpoint(tiny_checkpoint)
    assert meta["num_classes"] == 28 and meta["image_size"] == 64 and len(meta["thresholds"]) == 28
    assert not model.training


def test_losses():
    logits, y = torch.randn(8, 28), (torch.rand(8, 28) > 0.8).float()
    for name in ("bce", "weighted_bce", "focal"):
        loss = build_loss(name, y.numpy())(logits, y)
        assert loss.ndim == 0 and torch.isfinite(loss)
    # focal with gamma=0 equals BCE
    torch.testing.assert_close(FocalLoss(gamma=0)(logits, y), nn.BCEWithLogitsLoss()(logits, y))
    y_rare = np.zeros((1000, 2))
    y_rare[:500, 0] = 1
    y_rare[0, 1] = 1
    w = pos_weights(y_rare, cap=10)
    assert np.isclose(w[0], 1.0) and w[1] == 10  # balanced class -> 1, sqrt(999) capped at 10


def test_gradcam_shape_range_and_class_dependence():
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    cam_engine = GradCAM(model)
    x = torch.randn(1, 4, 128, 128)
    cam0, probs = cam_engine(x, class_index=0)
    cam5, _ = cam_engine(x, class_index=5)
    cam_engine.remove()
    assert cam0.shape == (128, 128) and cam0.dtype == np.float32
    assert 0.0 <= cam0.min() and cam0.max() <= 1.0
    assert probs.shape == (28,)
    assert not np.allclose(cam0, cam5)  # explanation depends on the selected class
    assert len(model.features[-1]._forward_hooks) == 0  # hooks cleaned up


def test_gradient_x_input_map_and_channel_share():
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    x = torch.randn(1, 4, 64, 64)
    heat, share = gradient_x_input(model, x, class_index=3)
    assert heat.shape == (64, 64) and 0 <= heat.min() and heat.max() <= 1
    assert share.shape == (4,) and np.isclose(share.sum(), 1, atol=1e-5) and (share >= 0).all()
    x_blank = x.clone()
    x_blank[:, 1] = 0  # zero input in a channel -> zero gradient x input there
    _, share0 = gradient_x_input(model, x_blank, class_index=3)
    assert share0[1] == 0


def test_heatmap_and_overlay():
    cam = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    h = heatmap_rgb(cam)
    assert h.shape == (64, 64, 3) and h.dtype == np.uint8
    rgb = np.full((128, 128, 3), 100, np.uint8)
    o = overlay(rgb, cam)  # cam resized to image size
    assert o.shape == (128, 128, 3)
    assert (o[0, 0] == 100).all()  # zero activation leaves the image untouched
