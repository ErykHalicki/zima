import io
from pathlib import Path

from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

root = str(Path(__file__).resolve().parent.parent) + "/"
tiles = [
    ("zima1/assets/zima1.jpeg", "Zima 1", (0, 860, 3024, 3884)),
    ("zima2/assets/zima2.jpeg", "Zima 2", (458, 0, 1130, 672)),
    ("zima3/assets/zima3.jpeg", "Zima 3", (390, 0, 3414, 3024)),
]
size = 900
font = ImageFont.truetype("/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf", 64)
out = Image.new("RGB", (size * 3, size))
fade = 260
grad = Image.new("L", (1, fade))
for y in range(fade):
    grad.putpixel((0, y), int(170 * (y / fade) ** 1.5))
grad = grad.resize((size, fade))
for i, (f, name, box) in enumerate(tiles):
    im = ImageOps.exif_transpose(Image.open(root + f))
    icc = im.info.get("icc_profile")
    if icc:
        im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"))
    im = im.convert("RGB")
    im = im.crop(box).resize((size, size), Image.LANCZOS)
    im.paste(Image.new("RGB", (size, fade), "black"), (0, size - fade), grad)
    ImageDraw.Draw(im).text((44, size - 44), name, font=font, fill="white", anchor="ls")
    out.paste(im, (i * size, 0))
out.save(root + "assets/zimas.jpeg", quality=88)
