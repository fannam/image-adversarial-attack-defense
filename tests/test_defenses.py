import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from vlm_adversarial import defenses
from vlm_adversarial.defenses import b64


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (40, 60, 3), dtype=np.uint8))


def test_randomization_size_and_determinism(img):
    out = defenses.randomization(img, resize_range=1.1, rng=0)
    assert out.size == (66, 66) and out.mode == "RGB"
    assert np.array_equal(np.asarray(out), np.asarray(defenses.randomization(img, rng=0)))
    gray = defenses.randomization(img.convert("L"), padded_size=80, rng=1)
    assert gray.size == (80, 80) and gray.mode == "L"


def test_gaussian(img):
    pytest.importorskip("scipy")
    out = defenses.gaussian_smoothing(img, sigma=1.0)
    assert out.size == img.size
    assert np.asarray(out).std() < np.asarray(img).std()


@pytest.mark.parametrize(
    "fn,kw", [("jpeg_compression", {"quality": 50}), ("bit_depth_reduction", {"bit_depth": 1}), ("median_smoothing", {"window_size": 3})]
)
def test_art_defenses(img, fn, kw):
    pytest.importorskip("art")
    for im in (img, img.convert("L")):
        out = getattr(defenses, fn)(im, **kw)
        assert out.size == im.size and out.mode == im.mode
    if fn == "bit_depth_reduction":
        assert set(np.unique(np.asarray(out))) <= {0, 255}


def test_chain_and_unknown(img):
    out = defenses.chain(("randomize", {"rng": 0}), lambda im: im.convert("L"))(img)
    assert out.mode == "L"
    with pytest.raises(KeyError):
        defenses.chain("nope")


def _b64(img, fmt="PNG"):
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def test_b64_roundtrip_keeps_format(img):
    out = b64.randomization(_b64(img, "JPEG"), resize_range=1.0)
    decoded = Image.open(BytesIO(base64.b64decode(out)))
    assert decoded.format == "JPEG" and decoded.size == (60, 60)


@pytest.mark.parametrize(
    "payload,msg",
    [("not base64!!", "invalid base64"), (base64.b64encode(b"%PDF-1.4 x").decode(), "unsupported"), (base64.b64encode(b"junk").decode(), "cannot identify")],
)
def test_b64_rejects(payload, msg):
    with pytest.raises(ValueError, match=msg):
        b64.decode_image(payload)
