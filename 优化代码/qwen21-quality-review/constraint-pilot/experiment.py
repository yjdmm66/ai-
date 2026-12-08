import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont


TEXT = [
    ("米白色纸质价目牌，咖啡馆墙面", "山雾咖啡", "燕麦拿铁 26 元", "营业 08:30–18:00"),
    ("淡蓝色招聘海报，社区图书馆", "海风书屋", "周六招募志愿者", "集合时间 09:15"),
    ("奶油色方形告示牌，花店入口", "春枝花房", "手绑花束 68 元", "周二暂停营业"),
    ("淡黄色印刷海报，室内市集入口", "南堤旧物集", "入口在二层", "开放 10:00–16:30"),
    ("浅灰色医院导引标牌，干净的墙面", "松林门诊", "采血窗口 3", "请在此处排队"),
    ("正面拍摄的中高端深绿色蜂蜜纸盒", "谷岭椴树蜜", "净含量 320 克", "开封后冷藏"),
    ("正面拍摄的浅紫色饼干硬纸盒", "紫米薄脆", "每盒 12 枚", "请置于阴凉处"),
    ("正面拍摄的深蓝色扁平扁纸盒香皂包装", "远山冷制皂", "无香型 95 克", "手工切制"),
    ("正面展示的米色挂耳咖啡礼盒", "晨露拼配", "规格 8 袋装", "建议水温 92 度"),
    ("正面拍摄的橙棕色坚果方形纸盒", "烘香榛子", "净含量 180 克", "生产批次 A07"),
]

COUNT = [
    ("米色桌面的白色长方盘", "左侧两只黄色梨，右侧三只红苹果", ["左上黄色梨", "左下黄色梨", "右上红苹果", "右中红苹果", "右下红苹果"]),
    ("白底摄影台", "左侧两颗棕色栗子，右侧两颗绿色青柠", ["左上棕色栗子", "左下棕色栗子", "右上绿色青柠", "右下绿色青柠"]),
    ("淡灰摄影台上的吊坠目录照", "正好四枚蓝色圆形吊坠", ["左上蓝色圆形吊坠", "右上蓝色圆形吊坠", "左下蓝色圆形吊坠", "右下蓝色圆形吊坠"]),
    ("浅木桌上的办公文具", "左侧一把红色剪刀，右侧恰好两卷紫色胶带", ["左中红色剪刀", "右上紫色胶带", "右下紫色胶带"]),
    ("白底餐具商品照", "正好三只青色陶瓷碗", ["左侧青色陶瓷碗", "正中青色陶瓷碗", "右侧青色陶瓷碗"]),
    ("浅灰色桌上的玻璃瓶陈列", "上排三只蓝玻璃瓶，下排两只棕玻璃瓶", ["左上蓝玻璃瓶", "中上蓝玻璃瓶", "右上蓝玻璃瓶", "左下棕玻璃瓶", "右下棕玻璃瓶"]),
    ("浅灰摄影台上的文具用品", "左边两本闭合的红封面笔记本，右边一本闭合的蓝封面笔记本", ["左上闭合红笔记本", "左下闭合红笔记本", "右中闭合蓝笔记本"]),
    ("暖色木板上的农产品目录照", "上排两根胡萝卜，下排三只红番茄", ["左上胡萝卜", "右上胡萝卜", "左下红番茄", "中下红番茄", "右下红番茄"]),
    ("无反光白底上的皮具目录照", "正好三只不同位置的深棕皮革钱包", ["左侧深棕皮革钱包", "正中深棕皮革钱包", "右侧深棕皮革钱包"]),
    ("蓝灰桌面上的玩具陈列", "左侧两只橙色玩具汽车，右侧两只蓝色小飞机", ["左上橙色玩具汽车", "左下橙色玩具汽车", "右上蓝色小飞机", "右下蓝色小飞机"]),
]

OMISSION = [
    ("白瓷盘上一片巧克力慕斯蛋糕", "草莓、水果、奶油装饰", "顶部是一块平整、连贯的纯深棕巧克力釉面，干净的白盘完整可见"),
    ("沙色陶碗中的南瓜浓汤", "香草、面包丁、勺子", "汤面通体均匀橙色，平滑细腻，陶碗四周是整洁的空桌面"),
    ("透明玻璃杯装满浅金色柠檬饮料", "柠檬片、吸管、冰块", "玻璃杯口完整露出，杯内通透均匀，完整的清澈液面可见"),
    ("一张近距离拍摄的深色木质披萨托盘，托盘上有圆形芝士披萨", "肉片、橄榄、罗勒", "披萨表面均匀铺满烤至浅金色的融化芝士"),
    ("白盘中的单层抹茶方蛋糕", "水果、糖粉、巧克力片", "顶面完整、均一的浅绿抹茶蛋糕色，盘沿光洁"),
    ("米白色桌面上的正面纸袋商品照", "文字、品牌标识、丝带", "袋面为完整的纯米白无印刷纸面，袋口平整、侧边干净"),
    ("白底摄影台上一只黑色高帮皮靴的侧面", "鞋带、扣环、品牌标志", "靴面是连续无缝的纯黑皮面，鞋口为光洁的套筒"),
    ("浅木茶几上的一只灰色马克杯", "茶匙、碟子、杯身图案", "杯身通体均匀哑光灰，杯底直接接触空木桌面"),
    ("淡蓝背景的一瓶透明香水", "瓶身文案、标签、蝴蝶结", "瓶身为完整的无标识透明玻璃，瓶颈光洁，只有简单银色瓶盖"),
    ("浅灰墙面挂着一面圆形原木时钟", "数字、字母、刻度", "表盘是完整光洁的原木圆面，上面只有两根深色指针"),
]

CONTROLS = [
    "雨后松林晨雾，柔和电影风格，无人物的自然风景。",
    "低角度拍摄海边岩石与层叠浪花，日出暖光，真实摄影。",
    "暖光下的木桌和陶瓷花器，杂志静物摄影，整体自然。",
]
SEEDS = (2053, 4139, 7109)


def plan(arm):
    if arm == "fast":
        cases = [dict(c, arm=mode) for mode in ("original", "adapted") for c in plan(mode)]
        random.Random(9471).shuffle(cases)
        return cases
    cases = []
    for seed in SEEDS:
        for i, (subject, *lines) in enumerate(TEXT, 1):
            plain = f"{subject}，正视平视构图，正面中央三行中文，依次只写" + "、".join(f"「{s}」" for s in lines) + "。字样清晰，不出现其他文字。"
            blank = f"{subject}，商业摄影，正视，居中正面，正面是一整块无任何印刷的哑光浅米白矩形标签居中，占画面宽约50%、高约34%。标签平整、横平竖直，留白完整，四周保留商品轮廓。"
            cases.append(dict(id=f"T{i:02}-{seed}", kind="text", seed=seed, expected=lines,
                              prompt=blank if arm == "adapted" else plain))
        for i, (scene, expected, slots) in enumerate(COUNT, 1):
            # Slots encode every instance, while the original prompt provides counts only.
            composition = "；".join(f"画面{slot[:2]}放一件{slot[2:]}" if slot[:2] in ("左上","右上","左下","右下","左中","右中","中上","中下","左侧","右侧","正中") else slot for slot in slots)
            base = f"俯拍商品目录摄影，{scene}。{expected}。所有目标完整、互不遮挡，目标之外留空。"
            cases.append(dict(id=f"C{i:02}-{seed}", kind="count", seed=seed, expected=expected,
                              prompt=base + (" 整体数量按以下独立位置分配：" + composition + "。" if arm == "adapted" else "")))
        for i, (subject, banned, positive) in enumerate(OMISSION, 1):
            prompt = f"商业目录照片，{subject}，画面简洁。"
            prompt += positive + "。" if arm == "adapted" else f"不要出现{banned}。"
            cases.append(dict(id=f"N{i:02}-{seed}", kind="omission", seed=seed, expected=banned, prompt=prompt))
        if arm != "adapted":
            for i, prompt in enumerate(CONTROLS, 1):
                cases.append(dict(id=f"P{i:02}-{seed}", kind="photo", seed=seed, expected=prompt, prompt=prompt))
    random.Random(20261204).shuffle(cases)
    return [dict(c, arm=arm) for c in cases]


def overlay(image_path, lines):
    start = perf_counter()
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    # Fixed planned title rectangle. No per-image manual intervention.
    draw.rounded_rectangle((283, 366, 741, 659), radius=11, fill=(249, 244, 232))
    for i, line in enumerate(lines):
        size = (54, 40, 34)[i]
        while True:
            font = ImageFont.truetype(os.environ["QWEN_PILOT_FONT"], size)
            if draw.textlength(line, font=font) <= 410:
                break
            size -= 1
        draw.text((512, (422, 512, 596)[i]), line, anchor="mm", font=font, fill=(30, 38, 35))
    image.save(image_path, compress_level=1)
    return (perf_counter() - start) * 1000


def run():
    import benchmark_qwen21_sp4_stage_ablation as bench
    from shutil import copy2
    arm = os.environ["QWEN_PILOT_ARM"]
    cases = plan(arm)

    def reuse(snapshot, work, checkpoint, *, preinstrumented=False):
        for name in (*bench.SERVICE_FILES, "sp4_experiment.py"):
            copy2(snapshot / name, work / name)
        if checkpoint == "dmd2":
            copy2(snapshot / "sp4_dmd2_merge.py", work / "sp4_dmd2_merge.py")

    def window(args, token, model, mode, workload, repeat, prompts):
        case = cases[repeat]
        path = args.work / (case["arm"] + "-" + case["id"] + ".png")
        start = perf_counter()
        row = bench.request(args.port, token, model, case["prompt"], "1024x1024", case["seed"], path)
        http_ms = (perf_counter() - start) * 1000
        post_ms = overlay(path, case["expected"]) if row["status"] == "ok" and case["arm"] == "adapted" and case["kind"] == "text" else 0
        result = {**case, "status": row["status"], "http_ms": http_ms, "post_ms": post_ms,
                  "end_to_end_ms": http_ms + post_ms, "file": path.name}
        with (args.work / "measurements.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(result, ensure_ascii=False), file=out)
        print("PILOT", arm, repeat + 1, len(cases), case["id"], row["status"], round(http_ms + post_ms), flush=True)
        import time
        stamp = row["completed_ns"]
        row.update(case=case["id"], seed=case["seed"], size="1024x1024", path=path.name,
                   latency_ms=http_ms + post_ms)
        return dict(case=case["id"], repeat=repeat, mode=mode, rate=1, burst_size=1, sizes=["1024x1024"],
                    start_ns=stamp-int(http_ms*1e6), end_ns=time.monotonic_ns(), rows=[row],
                    outcomes={row["status"]: 1}, on_time_per_minute=None,
                    success_e2e_ms=row["latency_ms"] if row["status"] == "ok" else None)

    bench.copy_service = reuse
    bench.main(modes=("single",), service_mode="vae", run_window=window,
               prompt_set=[c["prompt"] for c in cases])


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--plan"]:
        print(json.dumps(plan(sys.argv[2]), ensure_ascii=False, indent=2))
    else:
        run()
