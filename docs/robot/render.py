"""Replay Figure 2 from the saved purchase positions, using Pillow >= 10.

Run python docs/robot/render.py [destination.gif]. The grid follows
development-set order. No archive trial identifiers or labels are needed.
"""

from __future__ import annotations

import json, math
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

G = 0.005
W, H, SCALE = 1280, 648, 2
INK, SLATE, TEAL = "#263740", "#365973", "#185A54"
AMBER, DARK_AMBER, CLAY = "#DB982F", "#895616", "#A86B50"
PAPER, WASH, LIGHT, RULE = "#FFFFFF", "#EAF3EF", "#D9E3E8", "#B3C4C6"


def load_study(root):
    study = json.loads((root / "trace.json").read_text())
    reviews = study["review_order"]
    assert len(set(reviews)) == len(reviews) == 535
    assert (
        min(reviews) >= study["training"] == 128
        and max(reviews) < study["full"] == 4095
    )
    return study["updates"], study["training"], reviews


@lru_cache(None)
def font(size, bold):
    # Use system fonts only. No font files are bundled with the animation.
    for name in (
        ("cambriab.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf")
        if bold
        else ("cambria.ttc", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf")
    ):
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            pass
    raise OSError("Install Cambria, Liberation Serif or DejaVu Serif.")


def message(t, current, stop):
    if t == stop:
        return (
            "The last 23 reviews settle the final comparison.",
            "LES selects the right-wrist model with penalty 0.003 using 663 labels in all.",
        )
    if t < 128:
        return (
            "Fit 33 models with the same 128 training labels.",
            "LES first proposes the right-wrist model with penalty 0.01. Each review scores all 33 models.",
        )
    headlines = {
        128: "LES tightens the tolerance and switches to penalty 0.003.",
        256: "The validation tolerance rises above the test standard.",
        384: "LES widens the tolerance again for the same model.",
        512: "The tolerance reaches its cap. One comparison stays open.",
    }
    n = int(current["eligible_draws"])
    a = current["accepted_under_model"]
    b = current["accepted_full_under_model"]
    return (
        headlines[int(current["paid"])],
        f"In {n:,} paired simulations within tolerance, LES succeeds {a} times and full validation {b} times.",
    )


def render(t, updates, training, purchases):
    img = Image.new("RGB", (W * SCALE, H * SCALE), PAPER)
    draw = ImageDraw.Draw(img)

    def xy(*args):
        return tuple(round(x * SCALE) for x in args)

    def box(x0, y0, x1, y1, color):
        draw.rectangle(xy(x0, y0, x1, y1), fill=color)

    def label(x, y, value, size, color=INK, *, bold=False, anchor="lm", space=None):
        f = font(size, bold)
        if space:
            while draw.textlength(value, font=f) > space * SCALE:
                size -= 1
                f = font(size, bold)
        draw.text(xy(x, y), value, font=f, anchor=anchor, fill=color)

    def line(x0, y0, x1, y1, color=RULE, width=1, dash=None):
        if dash:
            length = math.hypot(x1 - x0, y1 - y0)
            if length == 0:
                return
            pos, i = 0, 0
            while pos < length:
                end = min(length, pos + dash[i % len(dash)])
                if i % 2 == 0:
                    a, b = pos / length, end / length
                    line(
                        x0 + a * (x1 - x0),
                        y0 + a * (y1 - y0),
                        x0 + b * (x1 - x0),
                        y0 + b * (y1 - y0),
                        color,
                        width,
                    )
                pos, i = end, i + 1
        else:
            draw.line(xy(x0, y0, x1, y1), fill=color, width=round(width * SCALE))

    def dot(x, y, radius, color):
        draw.ellipse(xy(x - radius, y - radius, x + radius, y + radius), fill=color)

    # Header and the two aligned panel legends.
    selected = [r for r in updates if int(r["paid"]) <= t]
    current = selected[-1]
    paid = training + t
    label(44, 54, "Label-Efficient Selection", 50, TEAL, bold=True)
    label(1236, 58, "Robot grasp trials  ·  33 models", 29, SLATE, anchor="rm")
    line(44, 99, 1236, 99, TEAL, 2)
    line(44, 104, 1236, 104)
    line(631, 133, 631, 490)

    label(44, 143, f"{paid:,} of 4,095 labels purchased", 32, bold=True, space=548)
    label(674, 143, "Tolerance by review", 32, bold=True, space=365)
    label(1236, 143, f"v = {float(current['v']):.5f}", 31, TEAL, bold=True, anchor="rm")
    for x, color, value in (
        (44, SLATE, "128 training"),
        (208, AMBER, f"{t} validation"),
        (398, LIGHT, f"{4095-paid:,} unused"),
    ):
        box(x, 179, x + 15, 194, color)
        label(x + 24, 186, value, 23)
    for x, color, dash, title in (
        (674, TEAL, None, "Validation"),
        (844, CLAY, (10, 4, 2, 4), "Cap"),
        (964, SLATE, (7, 5), "Test standard  g = 0.005"),
    ):
        line(x, 186, x + 32, 186, color, 4 if not dash else 3, dash)
        label(x + 41, 186, title, 23, space=232)

    # One pixel-aligned square per development record. Test labels stay hidden.
    reviewed = set(purchases[:t])
    for i in range(4095):
        x, y = 44 + 6 * (i % 91), 220 + 6 * (i // 91)
        color = SLATE if i < training else AMBER if i in reviewed else LIGHT
        box(x, y, x + 4.5, y + 4.5, color)

    # A horizontal segment lasts for the entire batch. Values change only
    # after observing 128 new labels, never between updates.
    def X(count):
        return 740 + 487 * count / len(purchases)

    def Y(value):
        return 453 - 233 * value / 0.025

    for i in range(6):
        v = i * 0.005
        line(X(0), Y(v), X(535), Y(v), "#D3DFE1")
        label(X(0) - 11, Y(v), f"{v:.3f}" if i else "0", 21, SLATE, anchor="rm")
    for r in updates:
        x = X(int(r["paid"]))
        line(x, Y(0), x, Y(0.025), "#CAD7DA", 1, (2, 5))
        label(x, 479, r["paid"], 22, SLATE, anchor="mm")
    line(X(0), Y(0), X(535), Y(0), SLATE, 1.5)
    line(X(0), Y(0), X(0), Y(0.025), SLATE, 1.5)
    line(X(0), Y(G), X(535), Y(G), SLATE, 2.5, (8, 6))
    if t:
        line(X(t), Y(0), X(t), Y(float(current["v"])), AMBER, 2)

    for field, color, width, dash in (
        ("cap", CLAY, 3, (10, 4, 2, 4)),
        ("v", TEAL, 4.5, None),
    ):
        for i, row in enumerate(selected):
            if not row[field]:
                continue
            x = X(int(row["paid"]))
            y = Y(float(row[field]))
            end = X(int(selected[i + 1]["paid"])) if i + 1 < len(selected) else X(t)
            line(x, y, end, y, color, width, dash)
            if i and selected[i - 1][field]:
                line(x, Y(float(selected[i - 1][field])), x, y, color, width, dash)
    for r in selected:
        dot(X(int(r["paid"])), Y(float(r["v"])), 5.5, TEAL)
    y = Y(float(current["v"]))
    dot(X(t), y, 8.5, INK)
    dot(X(t), y, 6.5, AMBER)
    if t == len(purchases):
        line(X(t) - 4, y + 13, X(t) - 40, y + 89, INK, 1.5)
        label(X(t) - 46, y + 94, "Stop at 535", 22, INK, bold=True, anchor="rm")

    # Keep counts and text at fixed locations, including during a batch.
    box(0, 520, W, H, WASH)
    line(0, 520, W, 520)
    label(110, 565, f"{t}", 52, DARK_AMBER, anchor="mm", bold=True)
    label(110, 610, "reviews", 24, INK, anchor="mm")
    line(208, 543, 208, 625)
    headline, detail = message(t, current, len(purchases))
    label(242, 561, headline, 31, TEAL, bold=True, space=995)
    label(242, 605, detail, 24, INK, space=995)
    return img.resize((W, H), Image.Resampling.LANCZOS)


def main(root, output):
    study = load_study(root)
    stop = len(study[-1])
    poster = render(stop, *study)
    palette = poster.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    # A completed run is the first frame for readers with animation disabled.
    plan = [(stop, 1600), (0, 2100)]
    for start in range(0, 512, 128):
        plan.extend((start + i, 90) for i in range(8, 128, 8))
        plan.append((start + 128, 2400))
    plan.extend((i, 90) for i in range(514, stop, 2))
    plan.append((stop, 2200))
    frames = []
    for t, _ in plan:
        frame = poster if t == stop else render(t, *study)
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=[ms for _, ms in plan],
        disposal=1,
        optimize=True,
        loop=0,
    )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    main(here, Path(sys.argv[1]) if len(sys.argv) > 1 else here / "les-replay.gif")
