import numpy as np

from trail.core import haar_attenuate, median3, patch_labels, patch_rms, token_drift


def test_haar_matches_block_detail_definition():
    image = np.arange(4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
    image /= image.max()
    output = haar_attenuate(image, alpha=0.2, levels=2)
    low = np.broadcast_to(image.mean((0, 1)), image.shape)
    assert np.allclose(output, image - 0.2 * (image - low))


def test_token_drift_identity_and_opposite():
    tokens = np.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    assert np.allclose(token_drift(tokens, tokens), 0.0)
    assert np.allclose(token_drift(tokens, -tokens), 2.0)


def test_median3_removes_isolated_impulse():
    values = np.zeros((5, 5), dtype=np.float32)
    values[2, 2] = 1.0
    assert median3(values)[2, 2] == 0.0


def test_patch_protocol_geometry():
    mask = np.zeros((448, 448), dtype=bool)
    mask[:32, :32] = True
    labels, valid = patch_labels(mask, (28, 28))
    assert int(labels.sum()) == 4
    assert valid.all()
    image = np.zeros((448, 448, 3), dtype=np.float32)
    assert patch_rms(image, image, 16).shape == (28, 28)
