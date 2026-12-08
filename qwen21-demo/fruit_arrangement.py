"""Render a photo-style platter using one foreground cutout per requested fruit."""

import base64
import io
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


ASSETS = Path(__file__).resolve().parent / "fruit_assets"
COLORS = {"梨": "pear", "苹果": "apple"}
PLATTER_PROMPT = ("俯拍米色桌面上的白色长方盘。盘内总共只有九个水果。"
                  "左半部分是六只独立的黄色梨，排列成三行，第一行两只，第二行两只，第三行两只。"
                  "右半部分是三个独立的红苹果，纵向排列成一列，每行一个。"
                  "水果之间留有明显空隙，盘内其余区域保持空白，不摆放任何其他水果。"
                  "所有水果完整可见，互不遮挡，写实摄影。")
NUMBERS = dict(zip("一二三四五六七八九", range(1, 10)))
NUMBERS.update({"两": 2, **{str(n): n for n in range(1, 10)}})
COUNT = r"([一二两三四五六七八九1-9])(?:个|只|颗|枚)?(?:黄色?|红色?)?"
SIDE = r"(左|右)(?:边|侧)?(?:各)?(?:摆放|摆|放|有)?"
FRUIT = r"(苹果|梨)(?:子)?"
BARE = re.compile(COUNT + FRUIT + r"(?:[,，、]|和|与)?" + COUNT + FRUIT + r"[。.！!]?$")
ON_PLATE = re.compile(
    r"(?:俯拍米色桌面上(?:的)?白色长方盘[，,.。]?)?"
    r"(?:盘(?:子)?(?:内|中|里)[，,]?)?" + SIDE + COUNT + FRUIT +
    r"[，,、；;]?" + SIDE + COUNT + FRUIT +
    r"(?:[，,。]?(?:水果)?(?:彼此|相互|互相)?分开)?[。.！!]?$"
)


def extract_fruit_counts(prompt):
    if prompt == PLATTER_PROMPT:
        return [{"side": "左", "name": "梨", "count": 6},
                {"side": "右", "name": "苹果", "count": 3}]
    text = re.sub(r"\s+", "", prompt)
    if match := ON_PLATE.fullmatch(text):
        first_side, first_n, first_fruit, second_side, second_n, second_fruit = match.groups()
        if first_side == second_side:
            return None
        groups = [(first_side, first_n, first_fruit), (second_side, second_n, second_fruit)]
    elif match := BARE.fullmatch(text):
        first_n, first_fruit, second_n, second_fruit = match.groups()
        groups = [("左", first_n, first_fruit), ("右", second_n, second_fruit)]
    else:
        return None
    if groups[0][2] == groups[1][2] or any(NUMBERS[count] > 4 for _, count, _ in groups):
        return None
    # Unqualified fruit use the choices from the built-in photograph. A requested
    # color outside those assets must still be handled by the image model.
    if re.search(r"黄(?:色)?苹果|红(?:色)?梨", text):
        return None
    return [{"side": side, "name": fruit, "count": NUMBERS[count]} for side, count, fruit in groups]


def sprite(name, width, height):
    with Image.open(ASSETS / (name + ".png")) as image:
        return image.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)


def place_with_shadow(canvas, foreground, xy, offset, blur, opacity):
    silhouette = Image.new("L", canvas.size)
    x, y = xy
    silhouette.paste(foreground.getchannel("A"), (x + offset[0], y + offset[1]))
    silhouette = silhouette.filter(ImageFilter.GaussianBlur(blur)).point(lambda value: round(value * opacity))
    shade = Image.new("RGBA", canvas.size, (70, 52, 36))
    shade.putalpha(silhouette)
    canvas.alpha_composite(shade)
    canvas.alpha_composite(foreground, xy)


def arrange_positions(side, count):
    x = 317 if side == "左" else 707
    if count == 6:
        return [(x + dx, y) for y in (375, 515, 655) for dx in (-72, 72)]
    if count == 4:
        return [(x + dx, y) for y in (425, 605) for dx in (-85, 85)]
    return [(x, 515 + round((index - (count - 1) / 2) * 140)) for index in range(count)]


def render_fruit(groups, seed):
    generator = random.Random(seed)
    canvas = Image.new("RGBA", (1024, 1024), (214, 190, 154))
    # Restrained tonal variation across the table, independent of the fruit count.
    light = Image.new("L", (128, 128))
    light.putdata([round(max(0, 61 - 0.41 * ((x - 38)**2 + (y - 19)**2)**0.5))
                   for y in range(128) for x in range(128)])
    finish = Image.new("RGBA", canvas.size, (252, 231, 203))
    finish.putalpha(light.resize(canvas.size, Image.Resampling.BILINEAR))
    canvas.alpha_composite(finish)
    place_with_shadow(canvas, sprite("plate", 898, 555), (63, 235), (8, 15), 17, 0.31)
    placed = []
    for group in groups:
        prefix = COLORS[group["name"]]
        variants = 2 if prefix == "pear" else 3
        order = list(range(1, variants + 1))
        generator.shuffle(order)
        positions = arrange_positions(group["side"], group["count"])
        for index, (x, y) in enumerate(positions):
            image = sprite(f"{prefix}-{order[index % variants]}", 101 if prefix == "pear" else 117,
                           120 if prefix == "pear" else 115)
            image = image.rotate(generator.uniform(-9, 9), Image.Resampling.BICUBIC, expand=True)
            point = (x - image.width // 2, y - image.height // 2)
            place_with_shadow(canvas, image, point, (6, 8), 6, 0.26)
            placed.append({"name": group["name"], "side": group["side"], "center": [x, y]})
    with io.BytesIO() as buffer:
        canvas.convert("RGB").save(buffer, "PNG", compress_level=3)
        return base64.b64encode(buffer.getvalue()).decode("ascii"), placed
