"""Extract explicit Chinese counts and positions separately from the scene description."""

import re
import unicodedata
from dataclasses import asdict, dataclass


NUMERALS = dict(zip("零一二三四五六七八九", range(10)))
NUMERALS.update({"两": 2, "〇": 0})
NUMBER = r"(?:[1-9][0-9]?|[一二两三四五六七八九]?十[一二两三四五六七八九]?|[一二两三四五六七八九])"
UNITS = "个只颗枚件把瓶本根朵条盏辆台双盆杯碗盘份对串张盒座支片块"
QUANTITY = re.compile(rf"(?<![0-9一二两三四五六七八九十])(?P<count>{NUMBER})\s*(?P<unit>[{UNITS}])")
DELIMITER = re.compile(r"[，,。.!！；;？?：:\n、]")
QUOTED = re.compile(r"「[^」]*」|『[^』]*』|“[^”]*”|\"[^\"]*\"|‘[^’]*’")
SIDES = (
    "左上角", "右上角", "左下角", "右下角", "左上", "右上", "左下", "右下", "左边", "右边", "左侧", "右侧",
    "正中央", "正中心", "中央", "中间", "正中", "前排", "后排", "上排", "下排", "前景", "后景", "顶部",
    "底部", "左", "右",
)
POSITION = "(?:" + "|".join(SIDES) + ")"
POSITIONED_QUANTITY = re.compile(
    rf"(?P<position>{POSITION})\s*(?:摆放|放置|摆|放|有)?\s*"
    rf"(?P<count>{NUMBER})(?![\d一二两三四五六七八九十])(?=[\u3400-\u9fff])"
)
LOC_NAMES = {"左": "左侧", "左边": "左侧", "右": "右侧", "右边": "右侧",
             "正中央": "中央", "正中心": "中央", "中间": "中央", "正中": "中央"}
VERB = r"(?:各|分别)?\s*(?:摆放|摆上|摆着|放置|放上|放着|摆|放|有|排列|陈列)"
BEFORE_POSITION = re.compile(rf"(?P<position>{POSITION})\s*(?:{VERB})?\s*(?:整齐(?:地)?\s*)?(?:各|恰好|正好|仅|只有)?\s*$")
AFTER_POSITION = re.compile(rf"(?:摆在|放在|位于|挨着|在|靠)\s*(?P<position>{POSITION})(?=$|[，,。；;]|\s)")
POSITION_ONLY = re.compile(rf"(?P<position>{POSITION})\s*{VERB}\s*(?P<name>[\u3400-\u9fff][^，,。；;：:、\n]{{0,43}})")
NEGATED = re.compile(r"不要|禁止|不得|没有|别放|排除|不许|不加|不要画|除了")
CONTAINER = re.compile(r"((?:盘|碟|碗|托盘|篮|箱|盒)(?:子)?)(?:内|里|中)")
NAME_STOP = re.compile(r"\s*(?:和|与|以及|及)\s*$|(?:均|都)?(?:完整可见|互不遮挡|彼此分开|分开放置|分开摆放|各自分开|不重叠).*")


@dataclass(frozen=True)
class ObjectConstraint:
    name: str
    count: int | None
    unit: str | None
    position: str | None
    container: str | None


def number(text):
    if text.isdecimal():
        return int(text)
    if "十" in text:
        left, right = text.split("十")
        return 10 * (NUMERALS[left] if left else 1) + (NUMERALS[right] if right else 0)
    return NUMERALS[text]


def clean_name(text):
    name = NAME_STOP.sub("", text).strip()
    if not 1 <= len(name) <= 28 or not re.search(r"[\u3400-\u9fffA-Za-z]", name):
        return None
    if re.search(r"^[各每约大概差不多]|左右$|至少|最多|以上|以下|或|其余|不要|不要画|\d|[「」『』“”\"]", name):
        return None
    if re.fullmatch(r"(?:高清|写实|彩色)?(?:照片|图片|插画|海报|画面|构图|镜头|图像)", name):
        return None
    return name


def extract_constraints(prompt):
    normalized = unicodedata.normalize("NFKC", prompt)
    normalized = QUOTED.sub(lambda match: " " * len(match[0]), normalized)
    objects = []
    inherited_container = None
    for clause in DELIMITER.split(normalized):
        if (negation := NEGATED.search(clause)):
            # Keep completed positive requirements that precede a trailing prohibition.
            clause = clause[:negation.start()].rstrip()
        if not clause.strip():
            continue
        # A later clause without a new container can continue an explicitly stated placement.
        container_match = CONTAINER.search(clause)
        if container_match:
            inherited_container = container_match[1]
        elif re.search(r"盘外|碗外|盒外|旁边的|另一[个只]|旁边另|桌(?:面)?(?:上)?(?:另|摆|放|有)", clause):
            inherited_container = None
        quantities = [(match, match["unit"], None) for match in QUANTITY.finditer(clause)]
        for match in POSITIONED_QUANTITY.finditer(clause):
            if not any(existing.start() <= match.end("count") - 1 < existing.end()
                       for existing, _, _ in quantities):
                quantities.append((match, "个", match["position"]))
        quantities.sort(key=lambda item: item[0].start())
        if not quantities:
            if (match := POSITION_ONLY.search(clause)) and (name := clean_name(match["name"])):
                objects.append(ObjectConstraint(name, None, None, LOC_NAMES.get(match["position"], match["position"]),
                                                inherited_container))
            continue
        cursor = 0
        for i, (match, unit, leading_position) in enumerate(quantities):
            start_next = quantities[i + 1][0].start() if i + 1 < len(quantities) else len(clause)
            prefix = clause[cursor:match.start()]
            tail = clause[match.end():start_next].strip()
            cursor = match.end()
            if re.search(r"(?:约|至少|至多|最多|少于|多于|不少于|大约|每侧|每边|每组)\s*$", prefix):
                continue
            position = BEFORE_POSITION.search(prefix)
            suffix_position = AFTER_POSITION.search(tail)
            if suffix_position:
                tail = tail[:suffix_position.start()].strip()
                position = position or suffix_position
            if i + 1 < len(quantities) and (next_position := BEFORE_POSITION.search(tail)):
                cursor += next_position.start() + (len(clause[match.end():start_next]) - len(clause[match.end():start_next].lstrip()))
                tail = tail[:next_position.start()]
            if name := clean_name(tail):
                location = leading_position or (position["position"] if position else None)
                objects.append(ObjectConstraint(name, number(match["count"]), unit,
                                                LOC_NAMES.get(location, location), inherited_container))
    return objects[:10]


def object_plan(objects):
    return [asdict(item) for item in objects]


def count_guidance(objects):
    instructions = []
    for item in objects:
        area = (item.container + "内" if item.container else "") + (item.position or "")
        if item.count is None:
            instructions.append(f"{item.name}放在{area}")
            continue
        quantity = f"{item.count}{item.unit}{item.name}"
        instructions.append(f"{area}有{quantity}" if area else f"{item.name}共{item.count}{item.unit}")
    return "。构图要求：" + "；".join(instructions) + "。"
