import qrcode, io, numpy as np
from PIL import Image, ImageDraw, ImageFilter


def extract_colors(logo_path, n_colors=6):
    """Extract dominant colors — works across all Pillow versions."""
    img = Image.open(logo_path).convert("RGBA")
    data = np.array(img)

    # Filter transparent and near-black pixels
    mask = (data[:, :, 3] > 50) & (
        (data[:, :, 0].astype(int) + data[:, :, 1].astype(int) + data[:, :, 2].astype(int)) > 60
    )
    valid = data[mask][:, :3].astype(np.uint8)

    # Sample down to speed up quantization
    step = max(1, len(valid) // 50000)
    sampled = valid[::step]

    flat_img = Image.fromarray(sampled.reshape(1, -1, 3), "RGB")
    quantized = flat_img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)

    # getpalette() can return None in some Pillow builds — use fallback
    palette = quantized.getpalette()
    if palette is not None:
        return [(palette[i], palette[i+1], palette[i+2]) for i in range(0, n_colors * 3, 3)]

    # Fallback: convert back to RGB and sample unique colors from result
    rgb = np.array(quantized.convert("RGB")).reshape(-1, 3)
    unique = np.unique(rgb, axis=0)
    return [tuple(int(v) for v in c) for c in unique[:n_colors]]


def luminance(c):
    return sum(x / 255 * w for x, w in zip(c, (0.2126, 0.7152, 0.0722)))


def contrast_ratio(c1, c2):
    l1, l2 = luminance(c1) + 0.05, luminance(c2) + 0.05
    return max(l1, l2) / min(l1, l2)


def pick_colors(colors):
    """Pick bg (darkest), module (best contrast vs bg), accent (next best)."""
    bg = min(colors, key=luminance)
    rest = [c for c in colors if c != bg]
    module = max(rest, key=lambda c: contrast_ratio(c, bg))
    rest2 = [c for c in rest if c != module]
    accent = max(rest2, key=lambda c: contrast_ratio(c, bg)) if rest2 else module
    return bg, module, accent


def make_qr_wallpaper(
    url: str,
    logo_path: str,
    output_path: str = "qr_wallpaper.png",
    wallpaper_size: tuple = (1170, 2532),  # iPhone 14 resolution
):
    colors = extract_colors(logo_path)
    bg_color, module_color, accent_color = pick_colors(colors)

    print(f"Background : #{bg_color[0]:02x}{bg_color[1]:02x}{bg_color[2]:02x}")
    print(f"Modules    : #{module_color[0]:02x}{module_color[1]:02x}{module_color[2]:02x}")
    print(f"Accent     : #{accent_color[0]:02x}{accent_color[1]:02x}{accent_color[2]:02x}")
    print(f"Contrast   : {contrast_ratio(module_color, bg_color):.1f}:1")

    # QR code
    qr = qrcode.QRCode(error_correction=qrcode.ERROR_CORRECT_H, box_size=14, border=4)
    qr.add_data(url)
    qr.make(fit=True)
    png_img = qr.make_image(
        fill_color="#{:02x}{:02x}{:02x}".format(*module_color),
        back_color="#{:02x}{:02x}{:02x}".format(*bg_color),
    )
    stream = io.BytesIO()
    png_img.save(stream)
    stream.seek(0)
    qr_img = Image.open(stream).convert("RGBA")

    # Glow effect behind modules
    qr_rgb = np.array(qr_img.convert("RGB"))
    mr, mg, mb = module_color
    is_module = (
        (np.abs(qr_rgb[:, :, 0].astype(int) - mr) < 60) &
        (np.abs(qr_rgb[:, :, 1].astype(int) - mg) < 60) &
        (np.abs(qr_rgb[:, :, 2].astype(int) - mb) < 60)
    )
    glow_arr = np.zeros((*qr_img.size[::-1], 4), dtype=np.uint8)
    glow_arr[is_module] = [*module_color, 180]
    glow_layer = Image.fromarray(glow_arr, "RGBA").filter(ImageFilter.GaussianBlur(radius=8))
    qr_img = Image.alpha_composite(qr_img, glow_layer)

    # Logo overlay
    logo = Image.open(logo_path).convert("RGBA")
    logo_size = int(qr_img.size[0] * 0.20)
    logo = logo.resize((logo_size, logo_size), Image.Resampling.LANCZOS)
    circle_mask = Image.new("L", (logo_size, logo_size), 0)
    ImageDraw.Draw(circle_mask).ellipse((0, 0, logo_size, logo_size), fill=255)
    logo.putalpha(circle_mask)

    pad = int(logo_size * 0.14)
    bg_sz = logo_size + pad * 2
    pad_img = Image.new("RGBA", (bg_sz, bg_sz), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pad_img)
    pd.ellipse((0, 0, bg_sz, bg_sz), fill=(*bg_color, 255))
    pd.ellipse((0, 0, bg_sz, bg_sz), outline=accent_color, width=4)
    qr_img.paste(pad_img, ((qr_img.size[0]-bg_sz)//2, (qr_img.size[1]-bg_sz)//2), mask=pad_img)
    qr_img.paste(logo, ((qr_img.size[0]-logo_size)//2, (qr_img.size[1]-logo_size)//2), mask=logo)

    # Wallpaper canvas with radial glow
    W, H = wallpaper_size
    wallpaper = Image.new("RGBA", (W, H), (*bg_color, 255))
    vignette = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vignette)
    cx, cy = W // 2, H // 2
    for r in range(min(W, H) // 2, 0, -15):
        alpha = int(55 * (1 - r / (min(W, H) / 2)))
        vd.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(*module_color, alpha))
    vignette = vignette.filter(ImageFilter.GaussianBlur(radius=90))
    wallpaper = Image.alpha_composite(wallpaper, vignette)

    qr_x = (W - qr_img.size[0]) // 2
    qr_y = (H - qr_img.size[1]) // 2
    wallpaper.paste(qr_img, (qr_x, qr_y), mask=qr_img)
    wallpaper.convert("RGB").save(output_path)
    print(f"Saved → {output_path}  ({W}x{H})")


if __name__ == "__main__":
    url = input("Enter the URL for the QR code: ").strip()
    logo_path = input("Enter the filename of the logo (e.g. SLLogo.png): ").strip()
    output_name = input("Enter the output filename (e.g. my_wallpaper): ").strip()
    if not output_name.lower().endswith(".png"):
        output_name += ".png"
    make_qr_wallpaper(
        url=url,
        logo_path=logo_path,
        output_path=output_name,
    )
 
