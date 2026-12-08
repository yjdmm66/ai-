"""Compile conservative, reversible guidance from a free-form frontend prompt."""

import re
import unicodedata
from dataclasses import dataclass

from scene_constraints import QUOTED, ObjectConstraint, extract_constraints, number, object_plan


SURFACE = re.compile(
    r"标签|招牌|告示牌|指示牌|标牌|价签|门牌|海报|菜单|包装盒|纸盒|书封|"
    r"\b(?:label|sign|poster|menu|box|book cover)\b", re.I
)
UNSAFE_SURFACE = re.compile(
    r"弧面|曲面|圆罐|圆瓶|瓶身|杯身|褶皱|刺绣|雕刻|浮雕|镂空|透明|遮挡|霓虹|手写|"
    r"\b(?:curved|bottle|jar|embroidered|engraved|neon|handwritten|transparent)\b", re.I
)
TEXT_CUE = re.compile(
    r"(?:(?:分行|逐行|依次|逐字|仅|只|用[^，。；：:]{1,14}字)?"
    r"(?:写着|写上|写有|写下|写|印刷着|印着|印有|印上|印|标着|标注|排着|文字为|文字是|文字内容|"
    r"内容(?:严格)?(?:为|是)|文案(?:为|是)))"
    r"\s*(?:(?:以下|这)?(?:[一二两三四五六1-6]行(?:汉字|中文|文字)?|中文)|如下)?"
    r"\s*(?:依次\s*)?[:：]?\s*$|"
    r"\b(?:reading|reads?|says?|printed with|inscribed with|text\s*(?:reads?|is|:))\s*[:：]?\s*$",
    re.I,
)
TEXT_SEPARATOR = re.compile(r"[\s、，,；;]*(?:(?:和|以及|and)[\s、，,；;]*)?", re.I)
CLAUSE_BOUNDARIES = re.compile(r"[。！？；;!\n]")
BLOCK_CUE = re.compile(
    r"(?P<cue>(?:逐行|依次)?(?:写(?:着|上|有)?|印(?:着|上|有)?|文字(?:内容)?为)"
    r"(?:以下)?\s*(?P<count>[一二两三四五六1-6])\s*行(?:中文|文字)?|"
    r"\b(?:with|print|write)\s+(?P<english_count>[1-6])\s+lines(?:\s+of text)?)"
    r"[ \t]*[：:][ \t]*\r?\n",
    re.I,
)
EXCLUSION = re.compile(
    r"(?:^|[，,；;。！!\n])\s*(?:不要(?:画|放|加|出现)?|不添加|不加|不放|不摆|不含|不能出现|不能有|避免出现|"
    r"没有|严禁|禁止出现|不得出现|不能添加|(?:without|no)\b)\s*([^。！？；;!.?\n，,]+)",
    re.I,
)
VAGUE_QUANTITY = re.compile(
    r"左右$|^(?:画|含|有)|几|上下|例如|不超过|不少于|至少|最多|总计|一共|大约|差不多|各(?:放|摆|有)|每"
)


@dataclass(frozen=True)
class PromptPlan:
    effective: str
    lines: tuple[str, ...]
    objects: tuple[ObjectConstraint, ...]
    exclusions: tuple[str, ...]
    actions: tuple[str, ...]


def is_print_surface(prompt, start):
    nearby = CLAUSE_BOUNDARIES.split(prompt[max(0, start - 70):start])[-1]
    surfaces = list(SURFACE.finditer(nearby))
    return bool(surfaces) and (
        len(surfaces) == 1 or surfaces[-1][0].lower() in {"标签", "label"}
    )


def valid_lines(lines):
    return 1 <= len(lines) <= 6 and all(
        line.strip() and len(line) <= 36 and not any(
            unicodedata.category(char) in {"Cc", "Cf", "Cs", "So", "Zl", "Zp"} for char in line
        )
        for line in lines
    )


def printed_text(prompt):
    if UNSAFE_SURFACE.search(QUOTED.sub("", prompt)):
        return (), None
    quotes = list(QUOTED.finditer(prompt))
    for index, quote in enumerate(quotes):
        prefix = prompt[:quote.start()]
        cue = TEXT_CUE.search(prefix)
        if not cue:
            continue
        # A nearby print cue and one planar surface are required.
        if not is_print_surface(prompt, cue.start()):
            continue
        selected = [quote]
        for subsequent in quotes[index + 1:]:
            if not TEXT_SEPARATOR.fullmatch(prompt[selected[-1].end():subsequent.start()]):
                break
            selected.append(subsequent)
        # Leave complex copy and multiple targets to the original generator.
        if len(quotes) != len(selected):
            continue
        lines = tuple(line for piece in selected for line in piece[0][1:-1].splitlines())
        if not valid_lines(lines):
            continue
        span = cue.start(), selected[-1].end()
        return lines, span
    if not quotes and (block := BLOCK_CUE.search(prompt)) and is_print_surface(prompt, block.start()):
        count = number(block["count"] or block["english_count"])
        tail = prompt[block.end():]
        rows = tail.splitlines(keepends=True)
        lines = tuple(row.rstrip("\r\n") for row in rows[:count])
        if len(lines) == count and valid_lines(lines) and (len(rows) == count or not rows[count].strip()):
            length = sum(map(len, rows[:count]))
            end = block.end() + len(tail[:length].rstrip("\r\n"))
            return lines, (block.start(), end)
    return (), None


def forbidden_elements(prompt):
    masked = QUOTED.sub(lambda match: " " * len(match[0]), prompt)
    exclusions = []
    for match in EXCLUSION.finditer(masked):
        clause = match[1].strip()
        parts = re.split(r"\s*(?:、|或者|或|以及|和|\bor\b|\band\b)\s*", clause)
        if not all(
            1 <= len(part) <= 24 and not re.search(r'[，,：:？?0-9]|而|但是|只|可以|任何|也|禁止', part)
            for part in parts
        ):
            continue
        exclusions.extend(parts)
    return tuple(dict.fromkeys(exclusions))


def compile_prompt(prompt):
    lines, text_span = printed_text(prompt)
    scene = prompt
    effective = prompt
    actions = []
    if text_span:
        start, end = text_span
        scene = prompt[:start] + re.sub(r"[^\r\n]", " ", prompt[start:end]) + prompt[end:]
        replacement = "留空" if re.search(r"[\u3400-\u9fff]", scene) else "left blank"
        effective = prompt[:start] + replacement + prompt[end:]
        actions.append("blank_print_surface")
    exclusions = forbidden_elements(scene)

    objects = tuple(item for item in extract_constraints(scene)
                    if not VAGUE_QUANTITY.search(item.name))
    # Keep one layout hint per region. Do not invent extra placements or apply
    # a global non-overlap rule to scenes with an explicit occlusion.
    positioned = [item for item in objects if item.count is not None and item.position]
    regions = {(item.container, item.position) for item in positioned}
    if (
        len(positioned) == len(regions) == 2
        and {item.position for item in positioned} == {"左侧", "右侧"}
        and len({item.container for item in positioned}) == 1
        and all(item.count <= 4 for item in positioned)
        and not re.search(r"叠放|挡住|遮住|堆叠|排成|重叠|各|每|至少|至多|左右互换|[0-9][.～~—–-][0-9]",
                          QUOTED.sub("", effective))
    ):
        sides = "，".join(f"{item.position}的{item.name}各自清晰可数" for item in positioned)
        effective = effective.rstrip("。") + f"。构图保持左右两组分开，{sides}。"
        actions.append("separate_count_groups")
    return PromptPlan(effective, lines, objects, exclusions, tuple(actions))


def checks_for(plan):
    checks = {}
    if plan.objects:
        checks["recognized_constraints"] = object_plan(plan.objects)
        if any(item.count is not None for item in plan.objects):
            checks["instance_count"] = "unchecked"
        if any(item.position for item in plan.objects):
            checks["object_position"] = "unchecked"
    if plan.exclusions:
        checks.update(excluded=plan.exclusions, forbidden_absence="unchecked")
    if plan.lines:
        checks["requested_text"] = plan.lines
    return checks
