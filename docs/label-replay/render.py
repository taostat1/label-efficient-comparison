"""Render the README animation from the small, recorded ADE20K cache window."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 960, 460
SCALE, PIXEL_RATIO = 3, 2
WHITE = "#FFFFFF"
TEXT = "#000000"
INK = "#263740"
GRAY = "#58656C"
RULE = "#AAB3B6"
TEAL = "#185A54"
TEAL_WASH = "#E2ECE8"
AMBER = "#E3B769"

# These are the system sans-serif faces used by a Windows GitHub reader.
LATIN_FACES = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "italic": "segoeuii.ttf"}


def blend(start, end, fraction):
    def rgb(color):
        return tuple(bytes.fromhex(color.lstrip("#")))
    return "#" + "".join(f"{round(a + (b-a)*fraction):02x}" for a,b in zip(rgb(start), rgb(end)))


class Fonts:
    def __init__(self, lang, cjk, directory):
        self.lang = lang
        self.directory = directory
        self.cjk = cjk

    @lru_cache(maxsize=None)
    def get(self, role, size, chinese=False):
        index = 0
        if not chinese:
            path = self.directory / LATIN_FACES[role]
        elif self.cjk:
            path = self.cjk
        else:
            path = self.directory / ("msyhbd.ttc" if role == "semibold" else "msyh.ttc")
            index = 1  # Microsoft YaHei UI in the Windows font collection.
        if not path.is_file():
            raise FileNotFoundError(f"Missing font {path}. Set --font-dir to the Windows Fonts directory.")
        font = ImageFont.truetype(str(path), size*SCALE, index=index)
        if chinese and self.cjk:
            try:
                axes = font.get_variation_axes()
            except OSError:  # A static font has no variable-weight axis.
                return font
            values = [(600 if role == "semibold" else 400)
                      if axis["name"] == b"Weight" else axis["default"] for axis in axes]
            font.set_variation_by_axes(values)
        return font


class Plate:
    def __init__(self, lang, fonts):
        self.lang, self.fonts = lang, fonts
        self.image = Image.new("RGB", (WIDTH*SCALE, HEIGHT*SCALE), WHITE)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, en, zh=None, *, size=21, role="regular", anchor="lm"):
        value = zh if self.lang == "zh" and zh is not None else en
        chinese = self.lang == "zh" and any("\u3400" <= c <= "\u9fff" for c in value)
        self.draw.text((round(x*SCALE), round(y*SCALE)), value, anchor=anchor,
                       font=self.fonts.get(role, size, chinese), fill=TEXT)

    def line(self, coords, color=RULE, width=1):
        self.draw.line(tuple(round(c*SCALE) for c in coords), fill=color, width=round(width*SCALE))

    def rect(self, coords, fill=None, outline=None, width=1):
        self.draw.rectangle(tuple(round(c*SCALE) for c in coords), fill=fill, outline=outline,
                            width=round(width*SCALE))

    def dot(self, x, y, radius, color):
        box = (x-radius, y-radius, x+radius, y+radius)
        self.draw.ellipse(tuple(round(c*SCALE) for c in box), fill=color)

    def header(self, number, kind, title, subtitle, *, divider=True):
        self.text(34, 27, "ADE20K", size=20, role="semibold")
        self.line((134, 18, 134, 36), RULE)
        self.text(148, 27, "Fixed cross-validation", "固定交叉验证", size=19)
        tag = f"Draw {number:,}" if kind == "draw" else f"Inspection at {number:,} draws"
        tag_zh = f"第 {number:,} 次抽样" if kind == "draw" else f"累计 {number:,} 次抽样"
        self.text(926, 27, tag, tag_zh, size=19, anchor="rm")
        self.line((34, 49, 926, 49), TEAL, 1.25)
        self.text(33, 88, *title, size=33, role="semibold")
        self.text(35, 130, *subtitle, size=21)
        if divider:
            self.line((602, 164, 602, 373), blend(WHITE, RULE, .66))

    def finish(self):
        return self.image.resize((WIDTH*PIXEL_RATIO, HEIGHT*PIXEL_RATIO), Image.Resampling.LANCZOS)


DRAW_TITLES = [
    ("Buy two missing labels", "买下两个新标签"),
    ("Reuse one answer", "复用一个答案"),
    ("Reuse both answers", "两个答案都已买过"),
]
ATTRS = {"building": ("Building", "建筑"), "sky": ("Sky", "天空"), "tree": ("Tree", "树木"),
         "road": ("Road", "道路"), "person": ("Person", "行人"), "car": ("Car", "汽车")}


def draw_note(data,index):
    tracked=data["tracked"]
    lookup={a["key"]: a for a in data["labels"]}
    image=lookup[tracked]["image"]
    if index==0:
        return ("Both requested answers are missing from the cache.","这次请求的两个答案都需要购买。")
    if index==1:
        return (f"The person label on image {image} is already in the cache.",f"图 {image} 的“行人”标签已经买过。")
    other=next(k for k in data["draws"][2]["pair"] if k!=tracked)
    m=lookup[other]["first_draw"]
    return (f"Both answers are cached. The second label first appeared at draw {m:,}.",
            f"两个答案都已购买，另一标签最早出现在第 {m:,} 次抽样。")


def draw_cache(plate, data, selected, reveal):
    n, pair = selected["n"], selected["pair"]
    lookup = {(item["image"], item["attribute"]): item for item in data["labels"]}
    left, split, right, top, row_h = 35, 164, 567, 194, 44
    cell_w = (right - split) / len(data["attributes"])
    plate.rect((left, 158, right, top), blend(WHITE, TEAL, .085))
    plate.line((left, 158, right, 158), TEAL)
    plate.line((left, top, right, top), TEAL)
    plate.text(52, 176, "Image", "图像", size=19, role="semibold")
    for col, attr in enumerate(data["attributes"]):
        center = split + (col + .5)*cell_w
        plate.text(center, 176, *ATTRS[attr], size=19, role="semibold", anchor="mm")
    for row, image in enumerate(data["images"]):
        y = top + row*row_h
        plate.line((left, y+row_h, right, y+row_h), blend(WHITE, RULE, .64))
        plate.text(52, y+row_h/2, str(image), size=22)
        for col, attr in enumerate(data["attributes"]):
            x = split + cell_w*col
            item = lookup.get((image, attr))
            present = item is not None and item["first_draw"] <= n
            active = present and item["key"] in pair
            new = active and item["first_draw"] == n
            cx, cy = x+cell_w/2, y+row_h/2
            if active:
                fill = blend(WHITE, AMBER, reveal) if new else TEAL_WASH
                edge = INK if new else TEAL
                plate.rect((x+6, y+4, x+cell_w-6, y+row_h-4), fill, edge, 1.5)
            if present and (not new or reveal >= .55):
                answer = ("Yes", "有") if item["value"] else ("No", "无")
                plate.text(cx, cy, *answer, size=23, role="semibold" if active else "regular", anchor="mm")
            else:
                plate.text(cx, cy, "?", size=22, anchor="mm")


def draw_scene(data, index, reveal, fonts):
    plate = Plate(fonts.lang, fonts)
    selected = data["draws"][index]
    n = selected["n"]
    plate.header(n, "draw", DRAW_TITLES[index], draw_note(data,index))
    draw_cache(plate, data, selected, reveal)
    keyed = {item["key"]: item for item in data["labels"]}
    factors = [keyed[key] for key in selected["pair"]]
    cost = sum(item["first_draw"] == n for item in factors)
    plate.text(632, 177, "New labels this draw", "本次新购标签", size=22)
    plate.text(630, 227, f"+{cost}", size=54)
    plate.line((632, 273, 919, 273), blend(WHITE, RULE, .7))
    plate.text(632, 303, "Signed label product", "有符号标签乘积", size=20)
    signs = [2*item["value"]-1 for item in factors]
    known = [item["first_draw"] < n or reveal >= .55 for item in factors]
    def sign(value):
        return "+1" if value == 1 else "−1"
    first, second = [sign(value) if shown else "?" for value, shown in zip(signs, known)]
    result = sign(signs[0]*signs[1]) if all(known) else "?"
    plate.text(632, 338, f"{first}  ×  {second}  =  {result}", size=29)
    plate.text(632, 372, "Yes = +1    No = −1", "有 = +1　无 = −1", size=17)

    plate.line((35, 397, 926, 397), RULE)
    for x, fill, edge, en, zh in [
        (36, AMBER, INK, "Bought now", "本次新购"),
        (222, TEAL_WASH, TEAL, "Reused now", "本次复用")]:
        plate.rect((x, 417, x+18, 435), fill, edge, 1.3)
        plate.text(x+28, 426, en, zh, size=18)
    plate.text(414, 426, "?", size=20)
    plate.text(434, 426, "Unqueried", "尚未查询", size=18)
    return plate.finish()



def weighted_scene(data, reveal, fonts):
    plate = Plate(fonts.lang, fonts)
    first = data["draws"][0]
    plate.header(first["n"], "draw",
                 ("Draw a label pair", "按权重抽取一对标签"),
                 ("Public features set the weights. A random point selects a pair.",
                  "公开特征决定各对标签的权重，随机落点选中其中一对。"))
    plate.text(36, 177, "Five neighboring pairs, magnified", "五个相邻抽样区间的局部放大",
               size=20, role="semibold")
    left, right, top, bottom = 47, 552, 257, 299
    strip = data["weighted_draw"]
    def x(value):
        return left + (right-left)*value
    for i, (a, b) in enumerate(zip(strip["edges"], strip["edges"][1:])):
        background = blend(WHITE, TEAL, .08 if i % 2 == 0 else .15)
        tint = blend(background, TEAL, reveal) if i == strip["selected"] else background
        plate.rect((x(a), top, x(b), bottom), tint, TEAL)
    mark = x(strip["point"])
    tip = top-5-19*(1-reveal)
    plate.line((mark, tip-21, mark, tip-4), INK, 1.8)
    plate.line((mark-4, tip-8, mark, tip), INK, 2)
    plate.line((mark+4, tip-8, mark, tip), INK, 2)
    plate.text(mark, tip-39, "Random draw", "随机落点", size=18, role="italic", anchor="mm")
    plate.text(36, 342, "Wider segments have higher sampling probability.",
               "区间越宽，被抽中的概率越大。", size=20)
    plate.text(632, 177, "Selected pair", "抽中的标签对", size=22)
    labels = {item["key"]: item for item in data["labels"]}
    for y, key in zip((232, 321), first["pair"]):
        item = labels[key]
        en, zh = ATTRS[item["attribute"]]
        plate.text(632, y, f"Image {item['image']}", f"图 {item['image']}", size=23, role="semibold")
        plate.text(810, y, en, zh, size=23)
    plate.text(636, 279, "×", size=25)
    plate.line((35, 397, 926, 397), RULE)
    plate.text(36, 426, "Each label answers one question about one image.",
               "一个标签回答一张图像上的一个属性问题。", size=20)
    return plate.finish()


def consecutive_scene(data, count, fonts):
    rows = data["consecutive_draws"][:count]
    plate = Plate(fonts.lang, fonts)
    plate.header(rows[-1]["n"], "draw",
                 ("Four consecutive draws", "连续四次抽样"),
                 ("Each row adds one signed product to the comparison.",
                  "每抽中一对标签，就用两个答案计算一个乘积。"), divider=False)
    plate.rect((35, 156, 925, 192), blend(WHITE, TEAL, .085))
    plate.line((35, 192, 925, 192), TEAL)
    for x, en, zh in [(45, "Draw", "抽样"), (144, "First label", "第一个标签"),
                      (397, "Second label", "第二个标签"), (672, "Product", "乘积"),
                      (802, "Cache size", "已购标签数")]:
        plate.text(x, 174, en, zh, size=19, role="semibold")
    for i, row in enumerate(rows):
        y = 216 + 44*i
        current = i == len(rows)-1
        plate.text(45, y, str(row["n"]), size=21, role="semibold" if current else "regular")
        for x, key, first in zip((144, 397), row["pair"], row["first_draws"]):
            attributes = data["coordinate_attributes"]
            image, attr = divmod(key, len(attributes))
            en, zh = ATTRS[attributes[attr]]
            if current:
                plate.rect((x-5, y-16, x+210, y+16),
                           AMBER if first == row["n"] else TEAL_WASH)
            plate.text(x+2, y, f"{image+1} · {en}", f"图 {image+1} · {zh}", size=20)
        signs = [2*v-1 for v in row["values"]]
        plate.text(672, y, "+1" if signs[0]*signs[1] == 1 else "−1", size=21)
        plate.text(802, y, f'{row["total_labels"]:,}', size=21)
        plate.line((35, y+21, 925, y+21), blend(WHITE, RULE, .64))
    plate.line((35, 397, 925, 397), RULE)
    plate.text(36, 426, "Amber marks a new label. Each answer stays in the cache.",
               "琥珀色标出刚买的标签。每个答案都会存入缓存。", size=20)
    return plate.finish()


def interval_scene(data, final, reveal, fonts):
    plate = Plate(fonts.lang, fonts)
    rows = data["inspections"][-3:]
    current = rows[-1 if final else -2]
    choice=data["choice"]
    is_a=choice=="A"
    title = (f"Stop and choose rule {choice}", f"停止查询，选择规则 {choice}") if final else (
        "The choice is still open", "继续查询")
    if final:
        unknown = current["unrevealed_draws"]
        if unknown:
            subject = "product sign is" if unknown == 1 else "product signs are"
            note = (f"{unknown:,} {subject} still unknown. Every completion supports {choice}.",
                    f"还有 {unknown:,} 个乘积的符号未知。无论这些符号取何值，都足以选择 {choice}。")
        else:
            note = ("All product signs are known. The interval includes the approximation error.",
                    "所有乘积的符号都已揭晓。区间两端还计入了近似误差。")
    else:
        note = ("The next batch ranks purchases using fits to the training answers already in the cache.",
                "下一批用缓存中的训练答案估计工作系数，决定先买哪些标签。")
    plate.header(current["draws"], "inspection", title, note)
    left, right = 160, 566
    limit = 1.12*max(data["tolerance"], *(abs(r[k]) for r in rows for k in ("lower","upper")))
    lo, hi = -limit, limit
    def pos(value):
        return left + (value-lo)/(hi-lo)*(right-left)
    g = data["tolerance"]
    plate.text(36, 175, "Loss of A minus loss of B", "规则 A 的损失减去规则 B 的损失",
               size=20, role="semibold")
    plate.rect((pos(-g), 192, pos(g), 346), TEAL_WASH)
    for threshold in (-g, g):
        for y in range(192, 347, 9):
            plate.line((pos(threshold), y, pos(threshold), min(y+4,346)),
                       TEAL if threshold > 0 else GRAY)
    visible = rows if final else rows[:-1]
    for i, row in enumerate(visible):
        y = 213 + i*55
        newest = i == len(visible)-1
        clr = TEAL if final and newest else GRAY
        clr = blend(WHITE, clr, .28+.72*reveal) if newest else clr
        plate.text(36, y, f'{row["draws"]:,} draws', f'{row["draws"]:,} 次',
                   size=19)
        x0, x1 = pos(row["lower"]), pos(row["upper"])
        plate.line((x0, y, x1, y), clr, 3.5 if newest else 2)
        for endpoint in (x0, x1):
            plate.line((endpoint, y-7, endpoint, y+7), clr, 1.5)
        if newest:
            plate.dot(x1 if is_a else x0, y, 3.7, clr)
    plate.line((left, 346, right, 346), GRAY)
    for value, label in ((-g, f"−{g}"), (0, "0"), (g, f"+{g}")):
        x = pos(value)
        plate.line((x, 346, x, 352), GRAY)
        plate.text(x, 370, label, size=18, anchor="mm")
    plate.text(632, 177, "Upper endpoint" if is_a else "Lower endpoint", "区间上端" if is_a else "区间下端", size=22)
    plate.text(630, 227, f'{current["upper" if is_a else "lower"]:.5f}', size=48)
    plate.line((632, 273, 919, 273), blend(WHITE, RULE, .7))
    threshold = f"+{g}" if is_a else f"−{g}"
    plate.text(632, 304, f"Decision threshold for {choice}", f"选择 {choice} 的阈值", size=20)
    plate.text(632, 348, threshold, size=34)
    plate.line((35, 397, 926, 397), RULE)
    if final:
        comp, train, total = (data[k] for k in ("comparison_labels","final_new","total_labels"))
        plate.text(36, 426, f"{comp:,} for comparison  +  {train:,} for final training  =  {total:,} distinct labels",
                   f"比较 {comp:,} 个 ＋ 最终训练新增 {train:,} 个 ＝ 共购买 {total:,} 个标签", size=21)
    else:
        count = current["labels"]
        plate.text(36, 426, f"{count:,} distinct labels purchased through this inspection",
                   f"截至这次检查，累计购买 {count:,} 个不同的标签。", size=20)
    return plate.finish()


def render(data, lang, cjk, destination, font_dir):
    fonts = Fonts(lang, cjk, font_dir)
    frames, durations = [], []
    def add(frame, duration):
        frames.append(frame)
        durations.append(duration)
    for reveal, duration in ((.25, 200), (.65, 160), (1, 3200)):
        add(weighted_scene(data, reveal, fonts), duration)
    for index in range(len(data["draws"])):
        if index == 2:
            for count in range(1, len(data["consecutive_draws"])+1):
                add(consecutive_scene(data, count, fonts), 2400 if count >= 3 else 1600)
        add(draw_scene(data, index, 0, fonts), 950 if index < 2 else 450)
        if index < 2:
            for reveal in (.2, .4, .6, .8):
                add(draw_scene(data, index, reveal, fonts), 90)
        add(draw_scene(data, index, 1, fonts), 3350)
    for final in (False, True):
        for reveal in (.28, .65):
            add(interval_scene(data, final, reveal, fonts), 150)
        add(interval_scene(data, final, 1, fonts), 5400 if final else 3350)

    stem = "label-purchases" if lang == "en" else "label-purchases.zh-CN"
    draw_scene(data, 1, 1, fonts).save(destination / f"{stem}.png", optimize=True)
    # A shared palette keeps the manuscript tones and anti-aliased letters stable.
    palette_sheet = Image.new("RGB", (WIDTH, HEIGHT*5), WHITE)
    for i, frame in enumerate([draw_scene(data, j, 1, fonts) for j in range(3)] +
                              [interval_scene(data, end, 1, fonts) for end in (False, True)]):
        palette_sheet.paste(frame.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS), (0,i*HEIGHT))
    palette = palette_sheet.quantize(colors=240, method=Image.Quantize.MEDIANCUT)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(destination / f"{stem}.gif", save_all=True, append_images=indexed[1:],
                    duration=durations, loop=0, disposal=1, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("en","zh","both"), default="both")
    parser.add_argument("--font-dir", type=Path, default=Path(os.environ.get("WINDIR", "/")) / "Fonts",
                        help="Directory containing the Windows system typefaces.")
    parser.add_argument("--cjk-font", type=Path, help="Optional Chinese font file.")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    path = json.loads((HERE/"path.json").read_text(encoding="utf-8"))
    for language in (("en","zh") if args.lang == "both" else (args.lang,)):
        render(path, language, args.cjk_font, args.output, args.font_dir)
