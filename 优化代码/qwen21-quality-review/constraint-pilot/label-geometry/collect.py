import os

import experiment


def raw_label_plan(arm):
    return [dict(case, arm=arm) for case in adapted_cases]


adapted_cases = [case for case in experiment.plan("adapted") if case["kind"] == "text"]
experiment.plan = raw_label_plan
os.environ["QWEN_PILOT_ARM"] = "raw"
experiment.run()
