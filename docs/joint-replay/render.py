"""Draw a bilingual GitHub replay directly from the fixed-plan example.

The rows in path.json contain synthetic observations. Only the revealed prefix
is printed on a frame. Each cell is closed at its recorded first crossing.
Requires Pillow and Segoe UI or a comparable system font. Chinese frames also
use Microsoft YaHei or Noto Sans CJK SC.
"""

from pathlib import Path
from functools import lru_cache
import argparse
import json
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PENALTIES = (1e-5, 3e-5, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 0.5, 1.0, 2.0)
GRID = (".00001", ".00003", ".0001", ".0003", ".001", ".003", ".01", ".1", ".5", "1", "2")
BLACK = "#181c21"
TEAL, LIGHT = "#17625b", "#e4efed"
LINE, SLATE = "#c7d1d3", "#59757b"
AMBER, FRESH = "#dfb462", "#fbefd7"
BG, WHITE = "#f6f8f9", "#ffffff"
S = 2
W, H = 1060, 592


def find_font(paths):
    for s in paths:
        if Path(s).is_file():
            return s
    raise FileNotFoundError(
        "Install Segoe UI or Noto Sans, and YaHei or Noto Sans CJK SC for Chinese."
    )


@lru_cache(None)
def font(size, bold, zh):
    if zh:
        path = find_font(
            [
                "C:/Windows/Fonts/msyh" + ("bd" if bold else "") + ".ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-"
                + ("Bold" if bold else "Regular")
                + ".ttc",
            ]
        )
    else:
        style = "Bold" if bold else "Regular"
        path = find_font(
            [
                "C:/Windows/Fonts/" + ("seguisb.ttf" if bold else "segoeui.ttf"),
                "C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"),
                "/usr/share/fonts/truetype/noto/NotoSans-" + style + ".ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
            ]
        )
    return ImageFont.truetype(
        path, size * S, index=2 if path.endswith(".ttc") and "Noto" in path else 0
    )


def frame(data, lang, t, reveal=True):
    bitmap = Image.new("RGB", (W * S, H * S), WHITE)
    paint = ImageDraw.Draw(bitmap)
    zh = lang == "zh"

    def say(en, cn):
        return cn if zh else en

    def line(x, y, xx, yy, fill=LINE, weight=1):
        paint.line((x * S, y * S, xx * S, yy * S), fill=fill, width=round(weight * S))

    def rect(x, y, xx, yy, fill, outline=None, weight=1):
        paint.rectangle(
            (x * S, y * S, xx * S, yy * S), fill=fill, outline=outline, width=round(weight * S)
        )

    def label(x, y, message, size=18, bold=False, align="l", color=BLACK, limit=None):
        v = str(message)

        def face():
            return font(size, bold, any("\u3400" <= ch <= "\u9fff" for ch in v))

        while limit and paint.textlength(v, font=face()) / S > limit and size > 13:
            size -= 1
        bb = paint.textbbox((0, 0), v, font=face(), anchor=align + "m")
        dy = (bb[1] + bb[3]) / 2
        assert bb[0] + x * S >= 0 and bb[2] + x * S <= W * S, (x, y, v)
        if limit:
            assert (bb[2] - bb[0]) / S <= limit + 3, (v, limit)
        paint.text((x * S, y * S - dy), v, font=face(), anchor=align + "m", fill=color)

    def tick(x, y, color=TEAL, width=2.6):
        line(x - 8, y - 1, x - 2, y + 5, color, width)
        line(x - 2, y + 5, x + 9, y - 6, color, width)

    def diamond(x, y):
        paint.polygon(
            [
                (x * S, (y - 8) * S),
                ((x - 8) * S, y * S),
                (x * S, (y + 8) * S),
                ((x + 8) * S, y * S),
            ],
            fill=BLACK,
        )

    labels = data["queries"]
    count = t if reveal else t - 1
    last = count == len(labels)
    passes = list(data["first_passes"])
    passed = sum(i <= count for i in passes)
    i = data["nominee"][0] * 11 + PENALTIES.index(data["nominee"][1])
    passes.insert(i, None)
    n = data["training"]
    assert len(passes) == 22 and len(labels) == data["additional"] and data["chosen"] == [0, 0.001]
    assert data["nominees"] == [data["chosen"]] and n + len(labels) == data["total"]
    assert data["pilot_penalties"] == [0.01, 0.01] and passes.count(14) == 13
    assert not data["fallback"] and labels[18]["answer"] == 0 and labels[18]["prediction"] > 0.5
    # Heading and the state of the single proposed model.
    rect(25, 22, 31, 44, TEAL)
    label(44, 33, "LEC", 22, True)
    line(102, 21, 102, 45, LINE, 1.5)
    label(118, 33, say("Fixed cross-validation", "固定交叉验证"), 19)
    label(
        1032,
        33,
        say(
            "Simulated data     ·     g = .05     δ = .05",
            "模拟数据      ·      g = .05     δ = .05",
        ),
        18,
        align="r",
    )
    line(26, 64, 1033, 64, TEAL, 1.6)
    if t == 0:
        title = say("Propose encoder A at λ = .001", "提名编码器 A，λ = .001")
        note = say(
            "The pilot favors .01 for both encoders. Predictions using all 320 paid answers favor A at .001.",
            "试点为两种编码器都推荐了 .01。用已购的 320 个答案预测后，A 在 .001 处的预计损失最低。",
        )
    elif last:
        title = say("Choose encoder A at λ = .001", "选定编码器 A，λ = .001")
        note = say(
            "All 21 comparisons pass. The final fit reuses labels already bought for training.",
            "对其余 21 个组合的检验均已通过。最终训练直接复用已购标签。",
        )
    elif count == 19:
        title = say("A prediction turns out to be wrong", "发现一条预测错误")
        note = say(
            "For object 812, attribute 3 was predicted present. The observed answer updates the last open check.",
            "预测认为对象 812 具有属性 3。实际答案是“否”，用这个答案更新最后一项检验。",
        )
    elif count == 14:
        title = say("One answer settles 13 comparisons", "一个答案让 13 项检验同时通过")
        note = say(
            "Attribute 1 of object 1791 changes the evidence for both encoders and several penalties.",
            "对象 1791 的第 1 个属性同时影响两种编码器和多个正则参数下的比较。",
        )
    else:
        title = say("Check one predicted label at a time", "逐个核查预测标签")
        note = say(
            "Each answer updates every open comparison that depends on the same object and attribute.",
            "每买一个答案，就更新所有仍需核查且用到这条标签的比较。",
        )
    label(26, 104, title, 33, True, limit=1008)
    label(27, 147, note, 19, limit=1007)

    # Membership in the candidate grid. Checkmarks refer to inequalities.
    left, step = 154, 80
    label(27, 198, say("Penalty λ", "惩罚系数 λ"), 17, True)
    for a, name in enumerate(GRID):
        label(left + step * a + 38, 198, name, 16, align="m", limit=75)
    for row in (0, 1):
        y = 237 + 48 * row
        label(27, y, say("Encoder ", "编码器 ") + "AB"[row], 18, True)
        for col in range(11):
            time = passes[11 * row + col]
            x = left + step * col
            if time is None:
                rect(x, y - 20, x + 75, y + 20, LIGHT, TEAL, 2)
                diamond(x + 37, y)
            elif time <= count:
                rect(x, y - 20, x + 75, y + 20, LIGHT)
                tick(x + 37, y)
            else:
                rect(x, y - 20, x + 75, y + 20, WHITE, LINE)
                line(x + 31, y, x + 43, y, SLATE, 1.5)
    diamond(35, 336)
    label(55, 336, say("Proposal", "提名组合"), 17)
    tick(197, 336)
    label(218, 336, say("Check passed", "已通过"), 17)
    line(394, 336, 408, 336, SLATE, 1.5)
    label(421, 336, say("Open", "待核查"), 17)
    label(
        1031,
        336,
        say(f"{passed} of 21 comparisons passed", f"已通过 {passed} / 21 项检验"),
        19,
        True,
        "r",
    )
    line(26, 365, 1033, 365)

    # The last three purchases and a complete distinct-label bill.
    label(27, 397, say("Recent queries", "最近核查的标签"), 20, True)
    rect(26, 422, 668, 454, BG)
    for x, field in zip(
        (110, 245, 423, 599),
        [
            say("Object", "对象编号"),
            say("Attribute", "属性编号"),
            say("Predicted P(yes)", "预测为“是”的概率"),
            say("Answer", "真实答案"),
        ],
    ):
        label(x, 438, field, 16, True, "m", limit=193)
    if not t:
        label(
            347,
            513,
            say("Four checks pass before the first query.", "尚未追加购标，已有四项检验通过。"),
            19,
            align="m",
        )
    for a in range(max(0, t - 3), t):
        pos = labels[a]
        y = 473 + 36 * (a - max(0, t - 3))
        latest = a == t - 1
        if latest:
            rect(26, y - 17, 668, y + 17, FRESH)
            rect(26, y - 17, 31, y + 17, AMBER)
        for x, msg in zip(
            (110, 245, 423), [pos["object"], pos["attribute"], f"{pos['prediction']:.2f}"]
        ):
            label(x, y, msg, 18, align="m")
        show = reveal or not latest
        if latest and show:
            rect(556, y - 17, 641, y + 17, AMBER)
        ans = say("Yes", "是") if pos["answer"] else say("No", "否")
        label(599, y, ans if show else "…", 18, latest, "m")
    line(712, 391, 712, 562)
    label(747, 397, say("Labels bought", "已购标签"), 20, True)
    label(747, 455, str(n + count), 45, True)
    label(1033, 464, say("of 8,192", "共 8,192 个"), 18, align="r")
    line(747, 492, 1033, 492)
    label(748, 516, say("Training incl. pilot", "训练，包含试点"), 17)
    label(1032, 516, n, 18, align="r")
    label(748, 551, say("Additional checks", "追加核查"), 17)
    label(1032, 551, "+" + str(count), 18, True, "r")
    # One common palette avoids jitter across frames.
    return bitmap.resize((W * 3 // 2, H * 3 // 2), Image.Resampling.LANCZOS)


def render(data, lang):
    key = "audit" if lang == "en" else "audit.zh-CN"
    art = frame(data, lang, 14)
    art.save(ROOT / (key + ".png"), optimize=True)
    palette = art.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    frames, times = [], []

    def push(t, show, ms):
        pic = frame(data, lang, t, show).quantize(palette=palette, dither=Image.Dither.NONE)
        frames.append(pic)
        times.append(ms)

    push(0, True, 3800)
    for j in range(1, len(data["queries"]) + 1):
        push(j, False, 700 if j in (1, 14, 19, 22) else 170)
        push(j, True, {1: 1400, 11: 800, 14: 2900, 17: 800, 19: 3200, 22: 4200}.get(j, 290))
    frames[0].save(
        ROOT / (key + ".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=times,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(key, len(frames), sum(times), "ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="both", choices=["both", "zh", "en"])
    arg = parser.parse_args()
    contents = json.loads((ROOT / "path.json").read_text(encoding="utf-8"))
    for name in ("en", "zh") if arg.lang == "both" else (arg.lang,):
        render(contents, name)
