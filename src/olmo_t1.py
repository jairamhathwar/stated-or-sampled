"""OLMo 3 7B temperature rows (same definitions as r14_an.load) and a zero-shot check of first-list recall@5."""
import os
os.environ.setdefault("DX_ANSWER_KEY", "1")  # parser used for the camera-ready numbers
import json, sys
import numpy as np
import r14_an as A
import os
T = os.environ["THESIS"]  # root holding data/, runs/ and code/
raw = json.load(open(sys.argv[1]))
severity = {c["cond-name-eng"]: int(c["severity"]) for c in raw.values()}
match = A.Matcher(sorted(severity))
cases = {c["case_id"]: c for c in map(json.loads, open(sys.argv[2]))}
refs = {}
for cid, c in cases.items():
    z = sum(p for _, p in c["gt_differential"]); refs[cid] = {k: p / z for k, p in c["gt_differential"]}
for d in ("ddx_olmo", "ddx_olmo_t1", "pair_q3"):
    for tag in (("qwen3-8b-base", "qwen3-8b") if d == "pair_q3" else ("olmo3-base", "olmo3-instruct")):
        R = A.load(f"{T}/runs/{d}/{tag}/samples.jsonl", cases, refs, severity, match, np.random.default_rng(0), False, {})
        m = {k: float(np.mean([r[k] for r in R.values() if r.get(k) is not None])) for k in ("invalid_list", "pass1", "pass32", "distinct", "vote_gain")}
        first = []
        for line in open(f"{T}/runs/{d}/{tag}/samples.jsonl"):
            rec = json.loads(line)
            v = [x for x in (A.stated_dist(A.parse_dx(s["text"]), match) for s in rec["samples"]) if x[0] is not None and x[1]]
            first.append(bool(v) and cases[rec["case_id"]]["gold"] in v[0][0])
        m["first_list5"] = float(np.mean(first))
        print(d, tag, {k: round(v, 4) for k, v in m.items()}, flush=True)
