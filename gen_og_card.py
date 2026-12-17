#!/usr/bin/env python3
"""Generate the 1200x630 social preview card (og:image / twitter:image)."""
from PIL import Image, ImageDraw, ImageFont
import os

W, H = 1200, 630
BG = (250, 248, 245)        # near-white beige
PANEL = (244, 238, 251)
NAV = (59, 42, 94)          # deep purple
ACCENT = (139, 92, 246)     # violet
ACCENT_DARK = (109, 39, 217)
INK = (47, 37, 55)
SOFT = (103, 90, 125)

def font(size, bold=True):
    cands = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
    ]
    for c in cands:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

# left panel
d.rectangle([0, 0, 720, H], fill=PANEL)

# purple top band with brand
d.rectangle([0, 0, W, 86], fill=NAV)
d.text((48, 24), "🎞 IS THIS VIDEO FAKE?", font=font(34), fill=(246, 240, 252))

# verdict banner
d.rounded_rectangle([48, 130, 660, 214], radius=16, fill=NAV)
d.rounded_rectangle([72, 156, 208, 192], radius=8, fill=ACCENT)
d.text((86, 163), "VERDICT", font=font(22), fill=(255, 255, 255))
d.text((228, 156), "AI-GENERATED", font=font(30), fill=(244, 237, 252))

# headline
d.text((48, 248), "AI video forensics,", font=font(52, bold=True), fill=INK)
d.text((48, 306), "frame by frame", font=font(52, bold=True), fill=ACCENT_DARK)

# body
lines = [
    "A 30-second clip passed every classic deepfake check.",
    "The proof was hiding in the motion cadence:",
    "half-rate sampling with synthetic in-between frames.",
]
y = 396
for ln in lines:
    d.text((48, y), ln, font=font(24, bold=False), fill=SOFT)
    y += 38

# footer
d.text((48, 560), "GLM 5.3 Flash · mia-ai lab · 1× NVIDIA DGX Spark · pi coding agent",
       font=font(20, bold=False), fill=SOFT)

# right side: video frame with purple border
frame = Image.open("full/full_0300.jpg").convert("RGB")
# crop to 4:3-ish card panel
fw, fh = frame.size  # 1280x720
crop = frame.crop((200, 40, 1120, 660))  # portrait-ish region with subject
crop = crop.resize((430, 470), Image.LANCZOS)
d.rounded_rectangle([736, 118, 1170, 586], radius=18, fill=ACCENT)
img.paste(crop, (752, 134))
d.rounded_rectangle([752, 134, 752 + 430 - 1, 134 + 470 - 1], radius=10, outline=BG, width=3)
d.text((752, 598), "Frame t≈12.5 s — visually indistinguishable from real footage",
       font=font(17, bold=False), fill=SOFT)

img.save("assets/og-card.png", optimize=True)
print("assets/og-card.png", os.path.getsize("assets/og-card.png"), "bytes")
