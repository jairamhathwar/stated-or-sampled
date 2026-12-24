"""W3PHIAI response-to-reviewers extras (post hoc, stored samples, CPU): list recall@5 with worked examples (R1 Q4)
and temperature-1.0 rows for OLMo 3 7B (R2). --zs repeats the zero-shot main runs as a check against r25."""
import os
os.environ.setdefault("DX_ANSWER_KEY", "1")  # parser used for the camera-ready numbers
import json, sys
import numpy as np
import os
T = os.environ["THESIS"]  # root holding data/, runs/ and code/
sys.path.insert(0, T + "/code/src")
from ddx_names import Matcher
from parsing import parse_dx
from stated_vs_sampled import stated_dist

raw = json.load(open(T + "/data/ddxplus/release_conditions.json"))
match = Matcher(sorted(c["cond-name-eng"] for c in raw.values()))
cases = {c["case_id"]: c for c in map(json.loads, open(T + "/data/ddxplus/cases_test.jsonl"))}
gold = {k: v["gold"] for k, v in cases.items()}
conds = sorted(set(gold.values()))

def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        S = [stated_dist(parse_dx(s["text"]), match) for s in r["samples"]]
        valid = [(dd, t) for dd, t in S if dd is not None and t]
        c = r["case_id"]
        n = [t for _, t in valid]
        o = {"inv": 1 - len(valid) / len(S), "pass1": sum(t == gold[c] for t in n) / len(S), "pass32": float(gold[c] in n),
             "list5": float(bool(valid) and gold[c] in valid[0][0]),
             "listmean": float(np.mean([gold[c] in dd for dd, _ in valid])) if valid else 0.0,
             "pooled": float(any(gold[c] in dd for dd, _ in valid)),
             "distinct": len(set(n)) if n else None, "vote": 0.0, "len": len(valid[0][0]) if valid else None}
        if n:
            cnt = {}
            for t in n: cnt[t] = cnt.get(t, 0) + 1
            top = [t for t in cnt if cnt[t] == max(cnt.values())]
            o["vote"] = (gold[c] in top) / len(top)
        out[c] = o
    return out

def boot(diff, B=10000, seed=0):
    by = {g: np.array([diff[c] for c in diff if gold[c] == g]) for g in conds}
    s = np.array([by[g].sum() for g in conds]); k = np.array([len(by[g]) for g in conds])
    i = np.random.default_rng(seed).integers(0, len(conds), (B, len(conds)))
    m = s[i].sum(1) / k[i].sum(1)
    return float(np.mean(list(diff.values()))), [float(np.quantile(m, q)) for q in (0.025, 0.975)]

P = [("Qwen3-8B", "qwen3-8b-base", "qwen3-8b"), ("Qwen2.5-7B", "qwen25-7b-base", "qwen25-7b-it"),
     ("Qwen2.5-32B", "qwen25-32b-base", "qwen25-32b-it"), ("OLMo 3 7B", "olmo3-base", "olmo3-instruct"),
     ("OLMo 3.1 32B", "olmo31-32b-base", "olmo31-32b-instruct"), ("Qwen2.5-72B", "qwen25-72b-base", "qwen25-72b-it")]
res = {"fewshot": {}, "olmo_t1": {}}
for nm, b, p in P:
    d = "fewshot72_t07" if "72B" in nm else "fewshot_t07"
    R = {lab: load(f"{T}/runs/{d}/{t}/samples.jsonl") for lab, t in (("base", b), ("post", p))}
    r = {lab: {k: float(np.mean([v[k] for v in R[lab].values() if v[k] is not None])) for k in next(iter(R[lab].values()))} for lab in R}
    for k in ("list5", "listmean", "pooled"):
        r[k + "_diff"] = boot({c: R["post"][c][k] - R["base"][c][k] for c in gold})
    for lab in R:
        r[lab]["n"] = len(R[lab])
        r[lab]["list_minus_samples"] = boot({c: R[lab][c]["list5"] - R[lab][c]["pass32"] for c in gold})
    res["fewshot"][nm] = r
    print(nm, "fs list5", round(r["base"]["list5"], 3), round(r["post"]["list5"], 3), "diff", r["list5_diff"], "| pass32", round(r["base"]["pass32"], 3), round(r["post"]["pass32"], 3), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
