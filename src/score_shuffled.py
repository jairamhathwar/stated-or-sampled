"""Score Amendment W1 (shuffled condition order) against its registered predictions P1-P5. CPU only; run on Klone.

    PYTHONPATH=$THESIS/code/src python score_shuffled.py --runs $THESIS/runs --cases $D/cases_test.jsonl \
        --conditions-json $D/release_conditions.json --out w1_scored.json [--selftest]

Per model: pass@1 (invalid = wrong), pass@32, mean distinct valid answers, invalid rate, silent-error share of wrong first
answers (first valid answer wrong and every other valid sample repeats it), for fixed order (main run) and shuffled order
(runs/shuffled_t07/<tag>/samples.s0.jsonl + s1.jsonl, case shards). Then P1-P5 per pair, exactly as registered:
 P1 post distinct(shuffled) < 1.3 x distinct(fixed); P2 post pass@32 change <= +3 pts; P3 base |pass@32 change| <= 3 pts;
 P4 post-minus-base pass@32 negative under shuffling; P5 post silent share in [19,61]% (whole-number percent, as in the paper's range; fixed-order Qwen3-8B is 61.4%) and within 10 pts of fixed.
No pooled verdict: report per pair. --selftest scores fixed against fixed (must give change 0, ratio 1).
"""
import os
os.environ.setdefault("DX_ANSWER_KEY", "1")  # parser used for the camera-ready numbers
import argparse, json
import glob
import numpy as np
from ddx_names import Matcher
from parsing import parse_dx
from stated_vs_sampled import stated_dist

PAIRS = [("Qwen3-8B", "pair_q3", "qwen3-8b-base", "qwen3-8b"), ("Qwen2.5-7B", "pair25_t07", "qwen25-7b-base", "qwen25-7b-it"),
         ("OLMo 3 7B", "ddx_olmo", "olmo3-base", "olmo3-instruct")]


def score(files, match, gold):
    recs = []
    for f in files:
        recs += [json.loads(l) for l in open(f)]
    p1, p32, dist, silent, wrong, inv, tot = [], [], [], 0, 0, 0, 0
    for rec in recs:
        cid = rec["case_id"]
        S = [stated_dist(parse_dx(s["text"]), match) for s in rec["samples"]]
        valid = [t for dd, t in S if dd is not None and t]
        tot += len(S); inv += len(S) - len(valid)
        ok = [t == gold[cid] for t in valid]
        p1.append(sum(ok) / len(S)); p32.append(float(any(ok)))
        if valid:
            dist.append(len(set(valid)))
            if valid[0] != gold[cid]:
                wrong += 1
                silent += all(t == valid[0] for t in valid[1:]) and len(valid) > 1
    return {"n_cases": len(recs), "pass1": float(np.mean(p1)), "pass32": float(np.mean(p32)), "distinct": float(np.mean(dist)),
            "invalid": inv / tot, "silent_share": silent / max(wrong, 1)}


def main():
    ap = argparse.ArgumentParser()
    for x in ["runs", "cases", "conditions-json", "out"]:
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    raw = json.load(open(a.conditions_json))
    match = Matcher(sorted(c["cond-name-eng"] for c in raw.values()))
    gold = {c["case_id"]: c["gold"] for c in map(json.loads, open(a.cases))}
    out = {}
    for nm, d, b, p in PAIRS:
        r = {}
        for lab, tag in (("base", b), ("post", p)):
            fx = score([f"{a.runs}/{d}/{tag}/samples.jsonl"], match, gold)
            sh_files = [f"{a.runs}/{d}/{tag}/samples.jsonl"] if a.selftest else (sorted(glob.glob(f"{a.runs}/shuffled_t07/{tag}/samples.s*.jsonl")) or [f"{a.runs}/shuffled_t07/{tag}/samples.jsonl"])
            sh = score(sh_files, match, gold)
            r[lab] = {"fixed": fx, "shuffled": sh}
            print(nm, lab, "fixed", {k: round(v, 3) for k, v in fx.items()}, "\n   shuffled", {k: round(v, 3) for k, v in sh.items()}, flush=True)
        B, P = r["base"], r["post"]
        ver = {"P1": P["shuffled"]["distinct"] < 1.3 * P["fixed"]["distinct"],
               "P2": P["shuffled"]["pass32"] - P["fixed"]["pass32"] <= 0.03,
               "P3": abs(B["shuffled"]["pass32"] - B["fixed"]["pass32"]) <= 0.03,
               "P4": P["shuffled"]["pass32"] - B["shuffled"]["pass32"] < 0,
               "P5": 19 <= round(100 * P["shuffled"]["silent_share"]) <= 61 and abs(P["shuffled"]["silent_share"] - P["fixed"]["silent_share"]) <= 0.10}
        r["verdict"] = {k: bool(v) for k, v in ver.items()}
        r["gap_fixed"] = P["fixed"]["pass32"] - B["fixed"]["pass32"]; r["gap_shuffled"] = P["shuffled"]["pass32"] - B["shuffled"]["pass32"]
        print(nm, "P1-P5:", r["verdict"], "pass@32 gap fixed %.3f shuffled %.3f" % (r["gap_fixed"], r["gap_shuffled"]), "\n", flush=True)
        out[nm] = r
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
