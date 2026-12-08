"""Gateway contract verification with the inference and geometry workers stubbed."""

import json
import sys
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.modules.setdefault("cv2", types.ModuleType("cv2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import constraint_api


def upstream(prompt, mode, seed, token):
    return {"data": [{"b64_json": "stub"}], "meta": {"route": "dmd2", "seed": seed,
            "prompt_used": prompt, "timing_ms": {"total": 3}}}


class ConstraintGatewayTest(unittest.TestCase):
    def setUp(self):
        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), constraint_api.ConstraintHandler)
        self.backend.authorization = b"Bearer test"
        self.backend.upstream_token = "stub"
        self.thread = threading.Thread(target=self.backend.serve_forever, daemon=True)
        self.thread.start()
        patched = patch("constraint_api.generate", side_effect=upstream)
        self.addCleanup(patched.stop)
        self.inference = patched.start()

    def tearDown(self):
        self.backend.shutdown()
        self.backend.server_close()
        self.thread.join()

    def post(self, payload, token="test"):
        host, port = self.backend.server_address
        request = Request(f"http://{host}:{port}/v1/images/generations", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
        try:
            with urlopen(request, timeout=4) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def test_counts_group_positions_and_reject_duplicate_slots(self):
        objects = [{"name": "苹果", "count": 2, "positions": ["右上", "右下"]},
                   {"name": "梨", "count": 1}]
        code, results = self.post({"prompt": "水果静物", "objects": objects})
        self.assertEqual(code, 200)
        self.assertEqual(results["meta"]["checks"]["instance_count"], "unchecked")
        self.assertIn("右下放一件苹果", results["meta"]["prompt_used"])
        self.assertIn("左上放一件梨", results["meta"]["prompt_used"])
        objects[1]["positions"] = ["右下"]
        self.assertEqual(self.post({"prompt": "水果静物", "objects": objects})[0], 400)

    def test_exclusion_uses_positive_description_and_keeps_unverified_status(self):
        body = {"prompt": "蛋糕", "exclude": ["草莓"], "desired_appearance": "平整巧克力釉面"}
        code, results = self.post(body)
        self.assertEqual(code, 200)
        self.assertNotIn("草莓", results["meta"]["prompt_used"])
        self.assertEqual(results["meta"]["checks"]["forbidden_absence"], "unchecked")
        body["desired_appearance"] += "没有草莓"
        self.assertEqual(self.post(body)[0], 400)

    def test_label_success_and_rejection_have_distinct_payloads(self):
        body = {"prompt": "米白招牌", "text_lines": ["展览开放", "上午十点"]}
        with patch("constraint_api.render_label", return_value=("composited", {"outside_safe_pixels": 0})):
            code, results = self.post(body)
        self.assertEqual(code, 200)
        self.assertEqual(results["data"][0]["b64_json"], "composited")
        self.assertNotIn("展览开放", results["meta"]["prompt_used"])
        self.assertEqual(results["meta"]["checks"]["background_text"], "unchecked")
        with patch("constraint_api.render_label", return_value=(None, {"status": "no_reliable_label"})):
            code, results = self.post(body)
        self.assertEqual(code, 422)
        self.assertEqual(results["code"], "no_reliable_label")
        self.assertEqual(results["data"], [])

    def test_auth_and_legacy_request(self):
        self.assertEqual(self.post({"prompt": "茶杯"}, token="wrong")[0], 401)
        self.assertEqual(self.post({"prompt": "茶杯", "mode": "model"})[0], 200)
        self.assertEqual(self.inference.call_args.args[:2], ("茶杯", "model"))

    def test_count_and_position_follow_new_scene_and_quantity(self):
        prompt = next(ex["prompt"] for ex in constraint_api.ConstraintHandler.examples if ex["type"] == "count")
        edited = prompt.replace("长方盘", "圆盘").replace("两只", "三只")
        code, result = self.post({"prompt": edited})
        self.assertEqual((code, result["meta"]["route"]), (200, "dmd2_count"))
        self.assertTrue(result["meta"]["prompt_used"].startswith(edited.rstrip("。")))
        objects = result["meta"]["checks"]["recognized_constraints"]
        self.assertEqual([(r["name"], r["count"], r["position"], r["container"]) for r in objects],
                         [("黄色梨", 3, "左侧", "盘"), ("红苹果", 3, "右侧", "盘")])
        self.assertEqual(self.post({"prompt": "三个梨三个苹果"})[1]["meta"]["route"], "dmd2_count")
        self.assertEqual(self.post({"prompt": prompt, "mode": "model"})[1]["meta"]["prompt_used"], prompt)

    def test_unseen_objects_and_position_only(self):
        prompt = "胡桃木书桌，左侧放两本蓝色笔记本，右边放三支银色钢笔。"
        code, result = self.post({"prompt": prompt})
        self.assertEqual((code, result["meta"]["route"]), (200, "dmd2_count"))
        self.assertEqual([(a["name"], a["count"], a["position"])
                          for a in result["meta"]["checks"]["recognized_constraints"]],
                         [("蓝色笔记本", 2, "左侧"), ("银色钢笔", 3, "右侧")])
        _, result = self.post({"prompt": "木桌上左边摆蓝杯，右边放白瓶"})
        self.assertEqual([a["count"] for a in result["meta"]["checks"]["recognized_constraints"]], [None, None])
        self.assertNotIn("instance_count", result["meta"]["checks"])
        for prompt in ("海报只写「三个梨」", "随意拍摄松林，35mm 镜头", "蛋糕不要加三颗草莓", "山脚下至少三只羊"):
            self.assertEqual(self.post({"prompt": prompt})[1]["meta"]["route"], "dmd2", prompt)


if __name__ == "__main__":
    unittest.main()
