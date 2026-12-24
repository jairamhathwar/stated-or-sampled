"""Post hoc (2026-12-17): voting gain and agreement AUROC, fixed vs shuffled option order (W1 runs).
Definitions from consequences.py; 95% intervals resample the 49 conditions (10,000 draws, seed 0)."""
import os
os.environ.setdefault("DX_ANSWER_KEY", "1")  # parser used for the camera-ready numbers
import argparse, json
import glob
import numpy as np
from consequences import case_row, auroc, Matcher, parse_dx, stated_dist, entropy

PAIRS = [("Qwen3-8B", "pair_q3", "qwen3-8b-base", "qwen3-8b"), ("Qwen2.5-7B", "pair25_t07", "qwen25-7b-base", "qwen25-7b-it"),
         ("OLMo 3 7B", "ddx_olmo", "olmo3-base", "olmo3-instruct")]

def rows(files, match, cases):
    out = {}
    for f in files:
        for rec in map(json.loads, open(f)):
            c = cases[rec["case_id"]]; z = sum(p for _, p in c["gt_differential"])
            tops, lists = [], []
            for s in rec["samples"]:
                d, top = stated_dist(list(parse_dx(s["text"])), match)
                if d is not None and top is not None: tops.append(top); lists.append(d)
            out[rec["case_id"]] = case_row(tops, lists, c["gold"], entropy({k: p / z for k, p in c["gt_differential"]}))
    return out

def stats(R, ids):
    v = np.mean([R[i]["vote@32"] - R[i]["single"] for i in ids])
    sub = [R[i] for i in ids if R[i].get("A_correct") is not None and R[i]["consist@32"] is not None and R[i]["stated_p"] is not None]
    y = np.array([r["A_correct"] for r in sub])
    return np.array([v, auroc(np.array([r["consist@32"] for r in sub]), y), auroc(np.array([r["stated_p"] for r in sub]), y)])

def main():
    ap = argparse.ArgumentParser()
    for x in ["runs", "cases", "conditions-json", "out"]: ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    match = Matcher(sorted(c["cond-name-eng"] for c in json.load(open(a.conditions_json)).values()))
    cases = {c["case_id"]: c for c in map(json.loads, open(a.cases))}
    groups = {}
    for i, c in cases.items(): groups.setdefault(c["gold"], []).append(i)
    keys, out = sorted(groups), {}
    for nm, d, b, p in PAIRS:
        R = {}
        for lab, tag in (("base", b), ("post", p)):
            R[lab, "fixed"] = rows([f"{a.runs}/{d}/{tag}/samples.jsonl"], match, cases)
            R[lab, "shuffled"] = rows((sorted(glob.glob(f"{a.runs}/shuffled_t07/{tag}/samples.s*.jsonl")) or [f"{a.runs}/shuffled_t07/{tag}/samples.jsonl"]), match, cases)
        rng = np.random.default_rng(0)
        ids = sorted(R["base", "fixed"])
        point = {k: stats(v, ids) for k, v in R.items()}
        boot = {k: [] for k in R}
        for _ in range(a.n_boot):
            draw = [i for g in rng.integers(0, len(keys), len(keys)) for i in groups[keys[g]]]
            for k, v in R.items(): boot[k].append(stats(v, draw))
        boot = {k: np.array(v) for k, v in boot.items()}
        ci = lambda x, j: [float(x[0]), float(np.percentile(j, 2.5)), float(np.percentile(j, 97.5))]
        res = {}
        for o in ("fixed", "shuffled"):
            res[o] = {lab: {"vote_gain": ci([point[lab, o][0]], boot[lab, o][:, 0]), "auroc_agree": ci([point[lab, o][1]], boot[lab, o][:, 1]),
                            "auroc_stated": ci([point[lab, o][2]], boot[lab, o][:, 2])} for lab in ("base", "post")}
            res[o]["agree_post_minus_base"] = ci([point["post", o][1] - point["base", o][1]], boot["post", o][:, 1] - boot["base", o][:, 1])
            res[o]["post_stated_minus_agree"] = ci([point["post", o][2] - point["post", o][1]], boot["post", o][:, 2] - boot["post", o][:, 1])
        out[nm] = res
        print(nm, json.dumps({o: {k: (v if isinstance(v, list) else {m: [round(z, 3) for z in q] for m, q in v.items()}) for k, v in r.items()} for o, r in res.items()}, default=float), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

main()
