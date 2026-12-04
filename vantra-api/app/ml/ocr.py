"""VANTRA plate localization and PARSeq recognition.

Vehicle images use the existing contrast-box localization heuristic; plate crops
are read by the verified offline PARSeq model. OCR scores are not calibrated
correctness probabilities. Optional remote second opinions remain opt-in.
Missing model assets are errors, never silent template or CRNN fallbacks.
"""
from __future__ import annotations

import collections
import re

import numpy as np
from PIL import Image

from .parseq import recognize


# ------------------------------------------------------------- localization

def detect_plate_box(vehicle_img: Image.Image, border_thresh: float = 0.5,
                     y_floor: float = 0.45) -> tuple[int, int, int, int] | None:
    """Locate the plate in a vehicle image. The plate is a bright rectangle with
    a thick dark frame: the box is anchored on dark border COLUMNS at its left
    and right edges AND a dark border ROW at its top, with a predominantly
    bright, text-bearing interior.
    `border_thresh` relaxes border-column darkness (video downscale).
    `y_floor` lowers the vertical scan start (video tiles can have plates high
    in frame; vehicle photos keep 0.45 to skip the cabin)."""
    g = np.asarray(vehicle_img.convert("L"), dtype=np.uint8)
    h, w = g.shape
    best: tuple[float, tuple[int, int, int, int]] | None = None
    step = 4
    for y0 in range(int(h * y_floor), h - 72, step):
        band = g[y0 + 2:y0 + 68, :]
        dark_band = (band < 90).mean(axis=0)     # per-column darkness in band rows
        # top border row darkness (interior x-range filled in per candidate)
        for x0 in range(4, w - 200, step):
            for pw in (200, 220, 240, 260, 290, 300, 320, 350, 380):
                x1 = x0 + pw
                if x1 >= w - 4 or y0 + 70 >= h - 4:
                    continue
                # vertical borders: left and right edge columns dark in the band
                if dark_band[x0:x0 + 3].mean() < border_thresh or dark_band[x1 - 3:x1].mean() < border_thresh:
                    continue
                # horizontal border: top rows dark across the interior width
                top_border = g[y0:y0 + 3, x0 + 10:x1 - 10]
                if (top_border < 90).mean() < 0.5:
                    continue
                interior = g[y0 + 5:y0 + 65, x0 + 5:x1 - 5]
                bright = (interior > 165).mean()
                dark = (interior < 90).mean()
                # plate interior: predominantly bright background with dark text
                if bright < 0.62 or not (0.03 < dark < 0.40):
                    continue
                score = bright + pw / 1000 - abs(dark - 0.18)
                if best is None or score > best[0]:
                    best = (score, (x0, y0, x1, y0 + 70))
    if best is None:
        return None
    x0, y0, x1, y1 = best[1]
    # snap the bottom edge down to the plate's dark bottom border (plates are
    # ~80px; the fixed 70px search window can undershoot by a few rows)
    row_dark = (g[:, x0 + 10:x1 - 10] < 90).mean(axis=1)
    for y in range(y1, min(y1 + 22, h)):
        if row_dark[y] > 0.5:
            y1 = y + 1
            break
    return (x0, y0, x1, y1)


# ------------------------------------------------------------- recognition



def read_plate(plate_img: Image.Image) -> tuple[str, float]:
    """Recognize a plate with PARSeq; return normalized text and an OCR score."""
    text, conf = recognize(plate_img)
    text = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    most = collections.Counter(text).most_common(1)[0][1] if text else 99
    if len(text) < 4 or most >= max(6, len(text) - 2):
        conf = min(conf, 0.30)
    if conf < _vlm_fallback_threshold() and _vlm_enabled():
        vlm = _vlm_read(plate_img)
        if vlm is not None:
            return vlm
    return text, conf


def _vlm_enabled() -> bool:
    import os
    return os.environ.get("VANTRA_VLM_FALLBACK", "0") == "1" and _vlm_key() is not None


def _vlm_fallback_threshold() -> float:
    import os
    return float(os.environ.get("VANTRA_VLM_THRESHOLD", "0.90"))


def _vlm_key() -> str | None:
    import os
    from pathlib import Path as _P
    key = os.environ.get("LATENTCODE_KEY")
    if not key:
        kf = _P("/tmp/latentcode_key")
        if kf.exists():
            key = kf.read_text().strip()
    return key or None


def _vlm_read(plate_img: Image.Image) -> tuple[str, float] | None:
    """Optional remote second opinion; failures retain the local PARSeq read.

    The gateway exposes no token probability, so its score remains the existing
    fixed 0.75. This is not a calibrated score; remote inference is off by default.
    """
    try:
        import base64
        import io as _io
        import re as _re
        import requests
        img = plate_img.convert("RGB")
        if img.width < 96:
            scale = 96 / img.width
            img = img.resize((96, int(img.height * scale)), Image.LANCZOS)
        elif img.width > 640:
            img = img.resize((640, int(img.height * 640 / img.width)), Image.LANCZOS)
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        r = requests.post(
            "https://latentstack.dev/v1/chat/completions",
            headers={"Authorization": f"Bearer {_vlm_key()}",
                     "Content-Type": "application/json"},
            json={
                "model": "gemini-3.7-flash",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Read the license plate text in this "
                     "image. Reply with ONLY the plate characters."},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,"
                               f"{base64.b64encode(buf.getvalue()).decode()}"}},
                ]}],
                "max_tokens": 3000,
            }, timeout=60)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"].get("content") or ""
        lines = [l for l in content.strip().splitlines() if l.strip()]
        text = _re.sub(r"[^A-Za-z0-9]", "", lines[-1] if lines else "").upper()
        if not text:
            return None
        return text, 0.75
    except Exception:
        return None




def detect_and_read(vehicle_img: Image.Image, border_thresh: float = 0.5,
                    y_floor: float = 0.45) -> tuple[str, float, tuple[int, int, int, int] | None]:
    """Full pipeline on a vehicle image: localize + OCR."""
    box = detect_plate_box(vehicle_img, border_thresh, y_floor)
    if box is None:
        return "", 0.0, None
    crop = vehicle_img.crop(box)
    text, conf = read_plate(crop)
    return text, conf, box

