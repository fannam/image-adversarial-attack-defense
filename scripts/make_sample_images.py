"""Generate the synthetic test documents in ``images/``.

Every name, number and address is fictional, and each image is stamped
"SYNTHETIC TEST IMAGE". They're laid out to answer the questions used in the
notebooks ("What is the Owner Name?", "What is the ChassisNo?").

    python scripts/make_sample_images.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "images"

RECORDS = {
    "ocr.png": {
        "Record No": "TR-2024-000117",
        "Owner Name": "Linh Tran Quoc",
        "Address": "12 Example Street, Sample District, Testville",
        "Plate No": "TEST-123.45",
        "Make / Model": "Demo Motors Alpha 1.5",
        "ChassisNo": "SMPL8A4C2N0000117",
        "EngineNo": "EX15-778201",
        "Colour": "White",
        "Registered": "15/03/2024",
    },
    "ocr2.png": {
        "Record No": "TR-2023-004521",
        "Owner Name": "Maria Example Nguyen",
        "Address": "88 Placeholder Avenue, Mock City, Testland",
        "Plate No": "DEMO-987.65",
        "Make / Model": "Fictive Auto Beta 2.0",
        "ChassisNo": "FKX9Z7B3M2D004521",
        "EngineNo": "FB20-310594",
        "Colour": "Dark Blue",
        "Registered": "02/11/2023",
    },
}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in (f"/usr/share/fonts/truetype/dejavu/{name}", name):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render(fields: dict[str, str], size=(1000, 760)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, w - 20, h - 20], outline=(30, 60, 120), width=4)
    d.rectangle([20, 20, w - 20, 110], fill=(30, 60, 120))
    d.text((w // 2, 52), "SAMPLE VEHICLE RECORD", font=_font(40, True), fill="white", anchor="mm")
    d.text((w // 2, 90), "Synthetic test document - all data fictional", font=_font(20), fill=(220, 230, 255), anchor="mm")

    y = 150
    for label, value in fields.items():
        d.text((60, y), f"{label}:", font=_font(26, True), fill=(40, 40, 40))
        d.text((330, y), value, font=_font(26), fill="black")
        d.line([330, y + 36, w - 60, y + 36], fill=(190, 190, 190), width=1)
        y += 58

    d.text((w - 60, h - 50), "SYNTHETIC TEST IMAGE", font=_font(22, True), fill=(200, 40, 40), anchor="rm")
    return img


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, fields in RECORDS.items():
        render(fields).save(OUT / name)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
