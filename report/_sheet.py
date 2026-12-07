import glob
import sys

from PIL import Image

files = sorted(glob.glob("_deck_render/p*.png"))
cols = 6
w, h = 310, 174
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w + (cols + 1) * 5, rows * h + (rows + 1) * 5), "#dddddd")
for i, f in enumerate(files):
    im = Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS)
    x = 5 + (i % cols) * (w + 5)
    y = 5 + (i // cols) * (h + 5)
    sheet.paste(im, (x, y))
# разбиваем на две части, чтобы читалось
half = (rows + 1) // 2
for part in range(2):
    top = part * half
    bottom = min(rows, (part + 1) * half)
    crop = sheet.crop((0, 5 + top * (h + 5), sheet.width, 5 + bottom * (h + 5)))
    crop.save(f"_deck_render/sheet{part + 1}.png")
    print("ok", part + 1, crop.size)
