# -*- coding: utf-8 -*-
"""Generate a clean, text-free animated GIF of ONLY the 4x4 lower-triangular
tiling matrix (representing an 8x8 causal attention matrix) using Pillow.
"""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent


def draw_hatched_rounded_rect(base_img: Image.Image, box, radius: int, fill: str, hatch: str, outline: str, width: int):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    tile_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile_img)
    td.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=fill)

    # Diagonal 45-degree hatch lines clipped inside rounded mask
    hatch_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hatch_layer)
    step = 24
    for d in range(-h, w + h, step):
        hd.line([(d, h), (d + h, 0)], fill=hatch, width=6)

    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    tile_img.paste(hatch_layer, (0, 0), mask)

    td.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, outline=outline, width=width)
    base_img.alpha_composite(tile_img, (x0, y0))


def draw_dashed_rounded_rect(draw: ImageDraw.ImageDraw, box, radius: int, fill: str, outline: str, width: int):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline="#E2E8F0", width=max(1, width // 2))
    # Subtle inner dashed frame segments on top/bottom/left/right
    dash = 14
    gap = 10
    inset = width // 2
    for x in range(x0 + radius, x1 - radius, dash + gap):
        ex = min(x + dash, x1 - radius)
        draw.line([(x, y0 + inset), (ex, y0 + inset)], fill=outline, width=width)
        draw.line([(x, y1 - inset), (ex, y1 - inset)], fill=outline, width=width)
    for y in range(y0 + radius, y1 - radius, dash + gap):
        ey = min(y + dash, y1 - radius)
        draw.line([(x0 + inset, y), (x0 + inset, ey)], fill=outline, width=width)
        draw.line([(x1 - inset, y), (x1 - inset, ey)], fill=outline, width=width)


def render_frame(active_tr: int, active_tc: int, active_order: int, tiles: list[tuple[int, int]]) -> Image.Image:
    S = 960  # 2x supersampled canvas
    margin = 48
    gap = 20
    tile_size = (S - 2 * margin - 3 * gap) // 4

    img = Image.new("RGBA", (S, S), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    for tr in range(4):
        for tc in range(4):
            x0 = margin + tc * (tile_size + gap)
            y0 = margin + tr * (tile_size + gap)
            x1 = x0 + tile_size
            y1 = y0 + tile_size

            is_future = tc > tr
            is_active = (tr == active_tr and tc == active_tc)

            if is_future:
                draw_hatched_rounded_rect(
                    img, (x0, y0, x1, y1), radius=20,
                    fill="#ECFDF5", hatch="#6EE7B7", outline="#A7F3D0", width=4
                )
            elif is_active:
                draw.rounded_rectangle(
                    [x0, y0, x1, y1], radius=20,
                    fill="#DBEAFE", outline="#2563EB", width=10
                )
                sub_pad = 22
                sub_gap = 14
                sub_size = (tile_size - 2 * sub_pad - sub_gap) // 2
                for sr in range(2):
                    for sc in range(2):
                        sx0 = x0 + sub_pad + sc * (sub_size + sub_gap)
                        sy0 = y0 + sub_pad + sr * (sub_size + sub_gap)
                        masked_sub = (tr == tc) and (sc > sr)
                        sub_col = "#CBD5E1" if masked_sub else "#2563EB"
                        draw.rounded_rectangle(
                            [sx0, sy0, sx0 + sub_size, sy0 + sub_size],
                            radius=10, fill=sub_col
                        )
            else:
                order = tiles.index((tr, tc))
                if order < active_order:
                    draw_dashed_rounded_rect(
                        draw, (x0, y0, x1, y1), radius=20,
                        fill="#F8FAFC", outline="#94A3B8", width=4
                    )
                else:
                    draw.rounded_rectangle(
                        [x0, y0, x1, y1], radius=20,
                        fill="#FFFFFF", outline="#CBD5E1", width=4
                    )

    small = img.convert("RGB").resize((480, 480), Image.Resampling.LANCZOS)
    return small


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "demo/causal_lower_tri.gif")
    parser.add_argument("--duration", type=int, default=650)
    args = parser.parse_args()

    tiles = [(tr, tc) for tr in range(4) for tc in range(tr + 1)]
    frames = [render_frame(tr, tc, idx, tiles) for idx, (tr, tc) in enumerate(tiles)]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=args.duration,
        loop=0,
        optimize=True,
    )
    print(f"Wrote GIF: {args.out} ({args.out.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
