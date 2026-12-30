"""What keeps a picture healthy while it is fed back into the model again and again."""
import cv2
import numpy as np

RANKS = (1 - np.cos(np.linspace(0, np.pi, 1025))) / 2                                  # fine steps at both ends, where the rare colours are
RANGE = ((0, 100), (-110, 110), (-110, 110))                                           # Lab: lightness, green-red, blue-yellow


def lab(picture):
    return cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def ranks(channel, low, high):
    """The levels of a channel, the share of the picture below each (counted to the middle of a level, so that nothing leans up or down), and which of them occur."""
    count = np.histogram(channel, 2048, (low, high))[0] / channel.size
    return low + (high - low) / 2048 * (np.arange(2048) + 0.5), count.cumsum() - count / 2, count > 0


def palette(picture):
    """The colours of a picture as ranked lists. Two palettes can be averaged: that is the palette halfway between them."""
    pixels = lab(picture)
    channels = (ranks(pixels[..., c], *RANGE[c]) for c in range(3))
    return np.stack([np.interp(RANKS, share[used], level[used]) for level, share, used in channels])


def match(picture, colours, amount=1.0):
    """Give a picture the colours of a palette (Deforum's colour coherence, by histogram).

    Matching a picture to its own palette changes nothing. In a loop that matters: an error of one level per frame is a different film after a minute."""
    pixels = lab(picture)
    out = np.empty_like(pixels)
    for c in range(3):
        level, share, _ = ranks(pixels[..., c], *RANGE[c])
        new = np.interp(share, RANKS, colours[c]).astype(np.float32)
        place = np.clip((pixels[..., c] - level[0]) / (level[1] - level[0]), 0, 2046.999)
        below = place.astype(np.int32)
        out[..., c] = new[below] + (new[below + 1] - new[below]) * (place - below)
    return to_bytes(cv2.cvtColor(pixels + np.float32(amount) * (out - pixels), cv2.COLOR_LAB2RGB) * 255)


def to_bytes(x):
    return np.clip(x, 0, 255).round().astype(np.uint8)


def fit(picture, w, h):
    """The middle of a picture, cut and sized to w x h."""
    have_h, have_w = picture.shape[:2]
    if (have_w, have_h) == (w, h):
        return picture
    scale = max(w / have_w, h / have_h)
    x = cv2.resize(picture, (max(w, round(have_w * scale)), max(h, round(have_h * scale))), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    top, left = (x.shape[0] - h) // 2, (x.shape[1] - w) // 2
    return x[top:top + h, left:left + w]


def sharpen(picture, amount, sigma=1.0):
    x = picture.astype(np.float32)
    return picture if amount <= 0 else to_bytes(x + amount * (x - cv2.GaussianBlur(x, (0, 0), sigma)))


def clouds(h, w, rng, cells=8, octaves=4, persistence=0.5):
    """A soft uneven field between 0 and 1, so that noise comes in patches rather than as an even layer."""
    total, weight, amplitude = np.zeros((h, w), np.float32), 0.0, 1.0
    for octave in range(octaves):
        grid = rng.random((max(2, cells * 2 ** octave * h // w), cells * 2 ** octave), np.float32)
        total += amplitude * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        weight, amplitude = weight + amplitude, amplitude * persistence
    return np.clip(total / weight, 0, 1)


def add_noise(picture, amount, seed, kind="perlin"):
    """Noise mixed into the picture before it is repainted. The model turns it into fresh detail; without it everything slowly goes smooth."""
    if amount <= 0:
        return picture
    rng = np.random.default_rng(seed % 2 ** 32)
    h, w = picture.shape[:2]
    noise = rng.standard_normal((h, w, 3), np.float32)
    if kind == "perlin":
        noise *= clouds(h, w, rng)[..., None]
    return to_bytes(picture * (1 - amount) + np.clip(noise / 2 + 0.5, 0, 1) * 255 * amount)


def cross(a, b, share):
    """Cross over from a to b. Fine detail keeps the strength it has in both, so the frames in between do not go soft."""
    if share >= 1:
        return b
    a, b = a.astype(np.float32), b.astype(np.float32)
    blur = lambda x, sigma: cv2.GaussianBlur(x, (0, 0), sigma)
    strength = lambda x: np.sqrt(blur((x ** 2).mean(2), 10) + 0.5)
    base_a, base_b = blur(a, 2), blur(b, 2)
    fine_a, fine_b = a - base_a, b - base_b
    fine = (1 - share) * fine_a + share * fine_b
    gain = np.clip(((1 - share) * strength(fine_a) + share * strength(fine_b)) / strength(fine), 1, 1.7)
    return to_bytes((1 - share) * base_a + share * base_b + fine * gain[..., None])
