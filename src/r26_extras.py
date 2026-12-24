"""W3PHIAI camera-ready extras (DDXPlus, zero-shot, T=0.7, CPU only; post hoc, from stored samples; run once).

    PYTHONPATH=$HOME/thesis_repo/src python r26_extras.py --runs $THESIS/runs --cases $D/cases_test.jsonl \
        --conditions-json $D/release_conditions.json --union-conditions .../release_conditions_mnm_union.json --out r26.json

Per model (the five main pairs and Qwen2.5-72B, base and post-trained), reviewer items of the accepted workshop paper:
  invalid_rate      share of the 32 x 980 samples with no valid list (counted as wrong everywhere in the paper)
  list_len          mean number of conditions named per valid list
  pass1_valid, pass32_valid   pass@1 / pass@32 over valid samples only (n_valid per case, k capped at n_valid)
  mnm_*             must-not-miss union (the seven conditions of the paper): cases with a warranted member (reference
                    probability >= 0.1) and, on those cases, the share of warranted members named by one list, by the
                    32 sampled top answers (any sample) and by the union of the 32 lists
  silent_*          silent errors (first valid answer wrong, every other valid sample gives it): share of all cases,
                    and share whose repeated answer is warranted (reference probability >= 0.1) vs unwarranted
"""
import os
os.environ.setdefault("DX_ANSWER_KEY", "1")  # parser used for the camera-ready numbers
import argparse
import json
import math
from collections import defaultdict

import numpy as np

from ddx_names import Matcher
from parsing import parse_dx
from stated_vs_sampled import stated_dist

ZS = [("Qwen3-8B", "pair_q3", "qwen3-8b-base", "qwen3-8b"), ("Qwen2.5-7B", "pair25_t07", "qwen25-7b-base", "qwen25-7b-it"),
      ("Qwen2.5-32B", "big32_ddx", "qwen25-32b-base", "qwen25-32b-it"), ("OLMo 3 7B", "ddx_olmo", "olmo3-base", "olmo3-instruct"),
      ("OLMo 3.1 32B", "big32_ddx", "olmo31-32b-base", "olmo31-32b-instruct"),
      ("Qwen2.5-72B", "big72_ddx", "qwen25-72b-base", "qwen25-72b-it")]


def p_at_k(n, c, k):
    if n < 1:
        return None
    k = min(k, n)
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    for x in ["runs", "cases", "conditions-json", "union-conditions", "out"]:
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--tau", type=float, default=0.1)
    a = ap.parse_args()
    raw = json.load(open(a.conditions_json))
    severity = {c["cond-name-eng"]: int(c["severity"]) for c in raw.values()}
    union = {c["cond-name-eng"] for c in json.load(open(a.union_conditions)).values() if int(c["severity"]) <= 2}
    match = Matcher(sorted(severity))
    cases = {c["case_id"]: c for c in map(json.loads, open(a.cases))}
    gold = {c: v["gold"] for c, v in cases.items()}
    refs = {}
    for cid, c in cases.items():
        z = sum(p for _, p in c["gt_differential"])
        refs[cid] = {k: p / z for k, p in c["gt_differential"]}
    warr = {c: {k for k, p in refs[c].items() if p >= a.tau and k in union} for c in cases}
    n_mnm = sum(1 for c in cases if warr[c])
    per_cond = defaultdict(int)
    for c in cases:
        for k in warr[c]:
            per_cond[k] += 1
    rep = {"n_cases": len(cases), "union": sorted(union), "cases_with_warranted_mnm": n_mnm,
           "cases_per_condition": dict(per_cond),
           "true_in_union": sum(1 for c in cases if gold[c] in union), "models": {}}
    for nm, d, b, p in ZS:
        for lab, tag in (("base", b), ("post", p)):
            inv = tot = 0
            lens, p1, p32, one, samp, pool = [], [], [], [], [], []
            silent = wrong_first = nsc = 0
            silent_w = silent_u = wrong_w = 0
            for rec in map(json.loads, open(f"{a.runs}/{d}/{tag}/samples.jsonl")):
                cid = rec["case_id"]
                S = [stated_dist(parse_dx(s["text"]), match) for s in rec["samples"]]
                valid = [(dd, t) for dd, t in S if dd is not None and t]
                tot += len(S)
                inv += len(S) - len(valid)
                if not valid:
                    continue
                lens += [len(dd) for dd, _ in valid]
                c_ok = sum(t == gold[cid] for _, t in valid)
                p1.append(p_at_k(len(valid), c_ok, 1))
                p32.append(p_at_k(len(valid), c_ok, 32))
                W = warr[cid]
                if W:
                    one.append(np.mean([len(W & set(dd)) / len(W) for dd, _ in valid]))
                    tops = {t for _, t in valid}
                    samp.append(len(W & tops) / len(W))
                    pool.append(len(W & set().union(*[set(dd) for dd, _ in valid])) / len(W))
                A = valid[0][1]
                others = [t for _, t in valid[1:]]
                nsc += 1
                if A != gold[cid]:
                    wrong_first += 1
                    wrong_w += refs[cid].get(A, 0) >= a.tau
                    if others and all(t == A for t in others):
                        silent += 1
                        if refs[cid].get(A, 0) >= a.tau:
                            silent_w += 1
                        else:
                            silent_u += 1
            rep["models"][f"{nm}/{lab}"] = {
                "invalid_rate": inv / tot, "list_len": float(np.mean(lens)), "pass1_valid": float(np.mean(p1)),
                "pass32_valid": float(np.mean(p32)),
                "mnm_one_list": float(np.mean(one)), "mnm_samples": float(np.mean(samp)), "mnm_pooled": float(np.mean(pool)),
                "silent_share_of_cases": silent / nsc, "silent_n": silent, "silent_warranted": silent_w, "silent_unwarranted": silent_u,
                "wrong_first_n": wrong_first, "wrong_first_warranted": wrong_w}
            print(nm, lab, {k: round(v, 3) for k, v in rep["models"][f"{nm}/{lab}"].items()}, flush=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print("cases", len(cases), "with warranted mnm", n_mnm, dict(per_cond), "true in union", rep["true_in_union"])


if __name__ == "__main__":
    main()
