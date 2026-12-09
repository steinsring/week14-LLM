# -*- coding: utf-8 -*-
"""Generate a clean, text-free PNG diagram showing full causal mask
pre-allocation (8x8) and slicing the top-left [:T, :T] submatrix (4x4).
"""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent


def render_slice_diagram() -> Image.Image:
    W, H = 1920, 840  # 2x supersampled
    img = Image.new("RGBA", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Left: 8x8 full causal mask buffer
    n_full = 8
    n_slice = 4
    cs_left = 74
    gap_left = 10
    full_size = n_full * cs_left + (n_full - 1) * gap_left
    lx0 = 120
    ly0 = (H - full_size) // 2

    # Outer subtle container for full buffer
    pad_box = 22
    draw.rounded_rectangle(
        [lx0 - pad_box, ly0 - pad_box, lx0 + full_size + pad_box, ly0 + full_size + pad_box],
        radius=26, fill="#F8FAFC", outline="#CBD5E1", width=4
    )

    for i in range(n_full):
        for j in range(n_full):
            x = lx0 + j * (cs_left + gap_left)
            y = ly0 + i * (cs_left + gap_left)
            in_slice = (i < n_slice) and (j < n_slice)
            is_upper = j > i
            if in_slice:
                col = "#E85D4A" if is_upper else "#2563EB"
            else:
                col = "#FECACA" if is_upper else "#BFDBFE"
            draw.rounded_rectangle([x, y, x + cs_left, y + cs_left], radius=12, fill=col)

    # Bold crop frame around top-left 4x4 [:T, :T]
    slice_left_size = n_slice * cs_left + (n_slice - 1) * gap_left
    crop_pad = 12
    cx0, cy0 = lx0 - crop_pad, ly0 - crop_pad
    cx1, cy1 = lx0 + slice_left_size + crop_pad, ly0 + slice_left_size + crop_pad
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=20, outline="#18181B", width=9)

    # Right: enlarged 4x4 sliced active mask
    cs_right = 104
    gap_right = 14
    right_size = n_slice * cs_right + (n_slice - 1) * gap_right
    rx0 = W - 140 - right_size
    ry0 = (H - right_size) // 2

    r_pad = 22
    draw.rounded_rectangle(
        [rx0 - r_pad, ry0 - r_pad, rx0 + right_size + r_pad, ry0 + right_size + r_pad],
        radius=26, fill="#FFFFFF", outline="#18181B", width=7
    )

    for i in range(n_slice):
        for j in range(n_slice):
            x = rx0 + j * (cs_right + gap_right)
            y = ry0 + i * (cs_right + gap_right)
            col = "#E85D4A" if j > i else "#2563EB"
            draw.rounded_rectangle([x, y, x + cs_right, y + cs_right], radius=16, fill=col)

    # Subtle projection guides from crop corners + bold center arrow
    draw.line([(cx1 + 8, cy0 + 8), (rx0 - r_pad - 12, ry0 - r_pad + 12)], fill="#CBD5E1", width=4)
    draw.line([(cx1 + 8, cy1 - 8), (rx0 - r_pad - 12, ry0 + right_size + r_pad - 12)], fill="#CBD5E1", width=4)

    ax0 = lx0 + full_size + pad_box + 56
    ax1 = rx0 - r_pad - 56
    ay = H // 2
    draw.line([(ax0, ay), (ax1 - 24, ay)], fill="#18181B", width=12)
    draw.polygon([(ax1, ay), (ax1 - 44, ay - 26), (ax1 - 44, ay + 26)], fill="#18181B")

    return img.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "demo/causal_mask_slice.png")
    args = parser.parse_args()

    out_img = render_slice_diagram()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(args.out, format="PNG", optimize=True)
    print(f"Wrote PNG: {args.out} ({args.out.stat().st_size / 1024:.1f} KB, {out_img.size})")


if __name__ == "__main__":
    main()
