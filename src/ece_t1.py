import os
os.environ.setdefault("DX_ANSWER_KEY", "1")  # parser used for the camera-ready numbers
import json, sys, numpy as np
import r14_an as A
import os
T = os.environ["THESIS"]  # root holding data/, runs/ and code/
raw = json.load(open(T + "/data/ddxplus/release_conditions.json"))
severity = {c["cond-name-eng"]: int(c["severity"]) for c in raw.values()}
match = A.Matcher(sorted(severity))
cases = {c["case_id"]: c for c in map(json.loads, open(T + "/data/ddxplus/cases_test.jsonl"))}
refs = {}
for cid, c in cases.items():
    z = sum(p for _, p in c["gt_differential"]); refs[cid] = {k: p / z for k, p in c["gt_differential"]}
for d, tags in (("ddx_qwen3_t1", ("qwen3-8b-base", "qwen3-8b")), ("pair25_t1", ("qwen25-7b-base", "qwen25-7b-it")), ("ddx_olmo_t1", ("olmo3-base", "olmo3-instruct"))):
    for tag in tags:
        R = A.load(f"{T}/runs/{d}/{tag}/samples.jsonl", cases, refs, severity, match, np.random.default_rng(0), False, {})
        conf = [x for r in R.values() for x in r["conf"]]
        print(d, tag, "pass1", round(float(np.mean([r["pass1"] for r in R.values()])), 3), "ece", round(A.ece([p for p, _ in conf], [y for _, y in conf]), 3), flush=True)
