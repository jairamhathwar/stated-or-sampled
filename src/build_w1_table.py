"""Appendix table for Amendment W1 from w1_scored*.json: python3 build_w1_table.py w1_scored_qwen.json > supp_w1.tex"""
import json, sys
d = json.load(open(sys.argv[1]))
rows = []
for nm, v in d.items():
    for lab, k in (("base", "base"), ("post-trained", "post")):
        f, s = v[k]["fixed"], v[k]["shuffled"]
        first = nm.replace(" ", "~", 1) if lab == "base" else ""
        rows.append(f"{first} & {lab} & {f['pass32']:.3f} / {s['pass32']:.3f} & {f['distinct']:.2f} / {s['distinct']:.2f} & {100*f['silent_share']:.0f} / {100*s['silent_share']:.0f} \\\\")
print(r"""\begin{table}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
Pair & Model & pass@32 & Distinct answers & Silent errors (\%) \\
 & & fixed / shuffled & fixed / shuffled & fixed / shuffled \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Shuffled condition order (DDXPlus, zero-shot, temperature 0.7, 980 patients, 32 samples; registered Amendment W1). In the shuffled runs the 49 conditions are listed in a new random order in each call; fixed is the main run. Silent errors: share of wrong first answers that all other valid samples repeat. Only the pairs listed were run.}
\label{tab:shuffled}
\end{table}""")

if len(sys.argv) > 2:  # second table: voting gain and error-signal AUROC (post hoc), from w1_cons.json
    c = json.load(open(sys.argv[2])); rows = []
    for nm, v in c.items():
        for lab, k in (("base", "base"), ("post-trained", "post")):
            f, s = v["fixed"][k], v["shuffled"][k]
            first = nm.replace(" ", "~", 1) if lab == "base" else ""
            rows.append(f"{first} & {lab} & {100*f['vote_gain'][0]:.1f} / {100*s['vote_gain'][0]:.1f} & {f['auroc_agree'][0]:.3f} / {s['auroc_agree'][0]:.3f} & {f['auroc_stated'][0]:.3f} / {s['auroc_stated'][0]:.3f} \\\\")
    print(r"""
\begin{table}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
Pair & Model & Voting gain (points) & AUROC, agreement & AUROC, stated prob. \\
 & & fixed / shuffled & fixed / shuffled & fixed / shuffled \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Voting and error signals with fixed and shuffled condition order (same runs as Table~\ref{tab:shuffled}; scored after that table was read, with no registered prediction). Voting gain: accuracy of the majority answer over the valid samples minus that of the first. AUROC: how well the share of other samples agreeing with the first answer, or that answer's stated probability, flags whether it is correct.}
\label{tab:shuffledvote}
\end{table}""")
