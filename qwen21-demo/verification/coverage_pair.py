"""Frozen DMD2 pure-text comparison. Run from the deployed gateway directory."""
import base64
import io
import json
import random
import time
from pathlib import Path

CASES = [
    ("A01","从正上方拍一个白瓷盘，盘身白色，边缘是一圈钴蓝细边。盘里左边摆两颗金黄杏，右边摆三颗深紫李子。","俯拍。白色瓷盘有一圈细钴蓝边。盘内左侧为两颗金黄杏；盘内右侧为三颗深紫李子。",["从正上方拍","盘身白色","一圈钴蓝细边","左边摆两颗金黄杏","右边摆三颗深紫李子"]),
    ("A02","浅灰木桌上四只同款乳白瓷铃，排成一横排。每只铃之间都留空隙。","浅灰木桌。四只同款乳白瓷铃排成一横排，铃彼此分开。",["浅灰木桌","四只同款乳白瓷铃","一横排","每只铃之间都留空隙"]),
    ("A03","两个磨砂铜色抽屉把手在画面上排，三个亮银色圆形门钮在下排。背景是深灰石板。","深灰石板为背景。上排摆两个磨砂铜色抽屉把手；下排摆三个亮银色圆形门钮。",["两个磨砂铜色抽屉把手","上排","三个亮银色圆形门钮","下排","深灰石板"]),
    ("A04","正视的长条木架，左边两只墨绿玻璃瓶，右边一只透明球形玻璃瓶。透明瓶里只有一枝干薰衣草。","正视长条木架。左侧两只墨绿色玻璃瓶。右侧一只透明球形玻璃瓶，瓶子里面仅插一枝干薰衣草。",["正视的长条木架","左边两只墨绿玻璃瓶","右边一只透明球形玻璃瓶","只有一枝干薰衣草"]),
    ("A05","浅蓝布面上两枚黄铜钥匙并排，其中靠右的钥匙部分被一张折叠白纸遮住，露出钥匙头。","浅蓝布面。两枚黄铜钥匙并排。右侧钥匙被一张折叠白纸部分遮住，钥匙头露在纸外。",["浅蓝布面","两枚黄铜钥匙并排","靠右的钥匙部分被一张折叠白纸遮住","露出钥匙头"]),
    ("A06","一张室内商拍，深红陶壶居中，后面有一张竖立的米白卡片。卡上只写「秋山茶器」「手工烧制」「容量 450 毫升」三行。","室内商业摄影。中央是深红陶壶，壶后竖一张米白卡片。卡片只印三行，依次为「秋山茶器」「手工烧制」「容量 450 毫升」。",["室内商拍","深红陶壶居中","后面有一张竖立的米白卡片","秋山茶器","手工烧制","容量 450 毫升","只写"]),
    ("A07","用水彩画雨后的空街，右边是一把合拢的柠檬黄雨伞，左边有两盆矮绿植。留出明显的纸纹。","水彩画，雨后空街，有明显纸纹。右侧一把合拢的柠檬黄色雨伞；左侧两盆矮绿色植物。",["水彩画雨后的空街","右边是一把合拢的柠檬黄雨伞","左边有两盆矮绿植","明显的纸纹"]),
    ("A08","素色灰背景中只有五枚浅色木棋子，棋子站立，排成弧形，不放棋盘。","纯灰背景。图中只有五枚浅色木质棋子，全部直立，排列成弧。画面中无棋盘。",["素色灰背景","只有五枚浅色木棋子","棋子站立","排成弧形","不放棋盘"]),
    ("A09","斜俯视工作台，前排三颗青绿色玻璃弹珠，后排两颗琥珀色弹珠。后排左边靠一块灰色三角石，石头不挡住珠子。","斜俯视工作台。前排三颗青绿色玻璃弹珠，后排两颗琥珀色弹珠。后排左边有一块灰色三角石，石头靠近但不遮挡弹珠。",["斜俯视工作台","前排三颗青绿色玻璃弹珠","后排两颗琥珀色弹珠","后排左边靠一块灰色三角石","石头不挡住珠子"]),
    ("A10","垂直俯拍深蓝餐巾，中央两枚浅粉色纽扣；它们旁边放一个哑光白汤匙，勺柄指向画面上方。画面右下角有一根很细的红色棉线。","垂直俯拍深蓝餐巾。中央两枚浅粉纽扣，旁边一个哑光白汤匙，勺柄朝上。右下角保留一根很细的红棉线。",["垂直俯拍深蓝餐巾","中央两枚浅粉色纽扣","旁边放一个哑光白汤匙","勺柄指向画面上方","右下角有一根很细的红色棉线"]),
    ("A11","平视米白墙面上的正方形黑色牌子，牌面只写两行白字「北窗陶坊」「周四闭店」，两行均水平居中。","平视米白墙面。墙上有一块黑色方牌。只排白色两行字，逐行是「北窗陶坊」「周四闭店」，每行水平居中。",["平视米白墙面","正方形黑色牌子","只写两行白字","北窗陶坊","周四闭店","两行均水平居中"]),
    ("A12","窗边柔光静物摄影，桌上有一只透明长颈花瓶，内放两枝白色雏菊。不要蝴蝶结。靠窗的一侧只有一扇结露的玻璃窗，浅景深。","窗边柔光的浅景深静物摄影。桌上一只透明长颈花瓶，里面只有两枝白色雏菊。没有蝴蝶结。靠窗的一侧只有一扇结露的玻璃窗。",["窗边柔光静物摄影","一只透明长颈花瓶","内放两枝白色雏菊","不要蝴蝶结","一扇结露的玻璃窗","浅景深"]),
]
SEEDS = (1703, 8621)


def plan():
    cases = []
    for name, source, reference, checks in CASES:
        assert all(item in source for item in checks)
        requirements = [dict(text=item, source_start=source.index(item),
                             source_end=source.index(item)+len(item)) for item in checks]
        # Preserve literal quoted lines and their punctuation. Only delimiters
        # outside the quoted regions are eligible for deterministic normalization.
        text, quoted = [], False
        for char in source:
            if char == "「":
                quoted = True
            if char == "」":
                quoted = False
            text.append("。" if char in "；;" and not quoted else char)
        kept = "画面按以下描述完整呈现。" + "".join(text)
        assert all(item in kept for item in checks)
        cases.append(dict(id=name, original=source, preserved=kept,
                          editorial_reference=reference, requirements=requirements, seeds=SEEDS))
    return cases


def run():
    from PIL import Image, ImageDraw, ImageFont
    from constraint_api import validate_request, generate_image
    from demo_api import FONT
    root = Path.cwd()
    out = root / "coverage-results"
    out.mkdir()
    images = out / "blind"
    images.mkdir(exist_ok=True)
    token = json.loads((root.parent / "api-key.json").read_text())["local-client"]
    cases = plan()
    (out/"plan.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    ordered = [(case, seed, arm) for case in cases for seed in SEEDS for arm in ("current", "preserved")]
    random.Random(951220).shuffle(ordered)
    rows = []
    for index, (case, seed, arm) in enumerate(ordered, 1):
        prompt = case["original"] if arm=="current" else case["preserved"]
        args = validate_request({"prompt": prompt, "seed": seed, "mode": "auto" if arm=="current" else "model"})
        started = time.perf_counter()
        result = generate_image(*args, token)
        elapsed = (time.perf_counter()-started)*1000
        raw = base64.b64decode(result["data"][0]["b64_json"], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            assert image.size == (1024,1024) and image.format=="PNG"
            image.load()
        assert result["meta"]["steps"] == 2
        blind_id = f"R{index:03}"
        (images/(blind_id+".png")).write_bytes(raw)
        rows.append(dict(id=blind_id, case=case["id"], arm=arm, seed=seed, ms=round(elapsed,2), meta=result["meta"]))
        with (out/"measurements.jsonl").open("a", encoding="utf8") as journal:
            print(json.dumps(rows[-1],ensure_ascii=False),file=journal)
        print(blind_id,round(elapsed),flush=True)
    font=ImageFont.truetype(str(FONT),19)
    for start in range(0,len(rows),8):
        sheet=Image.new("RGB",(1200,684),"white")
        draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(rows[start:start+8]):
            x,y=(i%4)*300,(i//4)*342
            draw.text((x+4,y+2),row["id"]+" · "+row["case"],font=font,fill="black")
            with Image.open(images/(row["id"]+".png")) as image:
                sheet.paste(image.resize((300,300),Image.Resampling.LANCZOS),(x,y+35))
        sheet.save(out/f"blind-{start//8+1:02}.jpg",quality=93)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--plan"]:
        print(json.dumps(plan(),ensure_ascii=False,indent=2))
    else:
        run()
