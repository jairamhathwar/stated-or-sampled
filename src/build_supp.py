"""Build supp_tables.tex for the camera-ready from r26.json (stored-sample extras) and r25.json (readout table)."""
import json
import sys

r26 = json.load(open(sys.argv[1]))
r25 = json.load(open(sys.argv[2]))
M = r26["models"]
PAIRS = [("Qwen3-8B", "Qwen3-8B/qwen3-8b-base", "Qwen3-8B/qwen3-8b"), ("Qwen2.5-7B", "Qwen2.5-7B/qwen25-7b-base", "Qwen2.5-7B/qwen25-7b-it"),
         ("Qwen2.5-32B", "Qwen2.5-32B/qwen25-32b-base", "Qwen2.5-32B/qwen25-32b-it"),
         ("OLMo~3 7B", "OLMo 3 7B/olmo3-base", "OLMo 3 7B/olmo3-instruct"),
         ("OLMo~3.1 32B", "OLMo 3.1 32B/olmo31-32b-base", "OLMo 3.1 32B/olmo31-32b-instruct"),
         ("Qwen2.5-72B", "Qwen2.5-72B/qwen25-72b-base", "Qwen2.5-72B/qwen25-72b-it")]
KEYMAP = {"Qwen3-8B": "Qwen3-8B", "Qwen2.5-7B": "Qwen2.5-7B", "Qwen2.5-32B": "Qwen2.5-32B", "OLMo~3 7B": "OLMo 3 7B",
          "OLMo~3.1 32B": "OLMo 3.1 32B", "Qwen2.5-72B": "Qwen2.5-72B"}
pct = lambda x: f"{100 * x:.1f}"
rows_v, rows_m, rows_s = [], [], []
for nm, kb, kp in PAIRS:
    k = KEYMAP[nm]
    for lab, mk, rk in (("base", f"{k}/base", kb), ("post-trained", f"{k}/post", kp)):
        m = M[mk]
        r = r25["models"][rk]
        first = nm if lab == "base" else ""
        rows_v.append(f"{first} & {lab} & {pct(m['invalid_rate'])} & {m['list_len']:.2f} & {r['pass_1']:.3f} / {m['pass1_valid']:.3f} & {r['pass_32']:.3f} / {m['pass32_valid']:.3f} \\\\")
        rows_m.append(f"{first} & {lab} & {m['mnm_one_list']:.3f} & {m['mnm_samples']:.3f} & {m['mnm_pooled']:.3f} \\\\")
        sw = m["silent_warranted"]; su = m["silent_unwarranted"]; sn = m["silent_n"]
        rows_s.append(f"{first} & {lab} & {sn} & {pct(sw / sn) if sn else '--'} & {pct(m['wrong_first_warranted'] / m['wrong_first_n'])} \\\\")

head = open("supp_headline_rows.tex").read().split("\n")
sp = [r.rstrip()[:-2].rstrip().split(" & ") for r in head if r.strip()]
HA = "\n".join(" & ".join(c[:4]) + r" & \\" for c in sp)
HB = "\n".join(" & ".join([c[0]] + c[4:]) + r" \\" for c in sp)
n, nm_ = r26["cases_with_warranted_mnm"], r26["n_cases"]
pc = r26["cases_per_condition"]
conds = "; ".join(f"{k} {v}" for k, v in sorted(pc.items(), key=lambda kv: -kv[1]))

out = r"""
\section*{Appendix: supplementary tables}
\paragraph{Pre-specified metrics.} The 14 headline metrics, fixed in advance and tested in eight settings (112 tests, Holm-corrected together), are pass@1, pass@32, distinct answers, coverage@32 (the reference mass of the distinct sampled answers), total variation (TV) of the sampled answers, TV of one stated list, the reference mass a list names, the share of warranted severe conditions a list names, list TV and sample TV with the true diagnosis removed, DDF1 (set F1 of the named conditions against the reference), the number of unwarranted severe conditions a list names, and the AUROCs of agreement and of the stated probability for flagging a wrong first answer. Table~\ref{tab:headline} shows seven of them for the eight settings.

\begin{table}[!ht]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Post-trained $-$ base & pass@32 (pts) & Distinct & TV samples & \\
\midrule
""" + HA + r"""
\midrule
Post-trained $-$ base & TV one list & DDF1 & AUROC agree & AUROC stated \\
\midrule
""" + HB + r"""
\bottomrule
\end{tabular}}
\caption{Headline tests, post-trained minus base (DDXPlus, zero-shot; 95\% intervals from a bootstrap over the 49 conditions). $^{\dagger}$: does not survive Holm correction over the 112 tests. Qwen2.5-72B, Mistral-7B and MedGemma-4B were added after the tests were fixed; they appear in Table~\ref{tab:reversal}.}
\label{tab:headline}
\end{table}

\begin{table}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
Pair & Model & Invalid (\%) & List length & \shortstack{pass@1\\as scored / valid only} & \shortstack{pass@32\\as scored / valid only} \\
\midrule
""" + "\n".join(rows_v) + r"""
\bottomrule
\end{tabular}}
\caption{Validity and list length (DDXPlus, zero-shot, temperature 0.7). \emph{Invalid}: share of the 31,360 samples whose first answer is not one of the 49 conditions (this includes lists naming none, the count in Table~\ref{tab:temp}). \emph{List length}: conditions named per valid list (the prompt asks for five). In the last two columns, \emph{as scored} counts invalid samples as wrong, as everywhere in the paper, and \emph{valid only} uses the valid samples of each case only (pass@$k$ over the valid samples, $k$ capped at their number).}
\label{tab:validity}
\end{table}

\begin{table}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
Pair & Model & One list & 32 samples & 32 lists pooled \\
\midrule
""" + "\n".join(rows_m) + r"""
\bottomrule
\end{tabular}
\caption{Must-not-miss conditions (DDXPlus, zero-shot, temperature 0.7). Of the 980 patients, """ + f"{n}" + r""" have at least one warranted member of the seven must-not-miss conditions (reference probability at least 0.1; patients per condition: """ + conds + r"""); the true diagnosis is itself a must-not-miss condition for """ + f"{r26['true_in_union']}" + r""". Share of those warranted conditions named by one list (mean over valid lists), by any of the 32 sampled first answers, and by any of the 32 lists.}
\label{tab:mnm}
\end{table}

\begin{table}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccc}
\toprule
Pair & Model & Silent errors & \shortstack{Repeated answer\\warranted (\%)} & \shortstack{All wrong first answers\\warranted (\%)} \\
\midrule
""" + "\n".join(rows_s) + r"""
\bottomrule
\end{tabular}
\caption{Silent errors split by whether the repeated wrong answer is a warranted alternative (reference probability at least 0.1) or not (DDXPlus, zero-shot, temperature 0.7; 980 patients). Silent: the first valid answer is wrong and every other valid sample repeats it.}
\label{tab:silent}
\end{table}
"""
# worked-example readouts (resp_extras.py)
X = json.load(open("resp_extras.json"))["fewshot"]
lines = []
for nm, r in X.items():
    disp = nm.replace("OLMo ", "OLMo~") + (r"$^{*}$" if "72B" in nm else "")
    for lab, key in (("base", "base"), ("post-trained", "post")):
        m = r[key]; d, (lo, hi) = m["list_minus_samples"]
        sign = lambda x: f"$-${abs(x):.1f}" if x < 0 else f"{x:.1f}"
        lines.append(f"{disp if lab == 'base' else ''} & {lab} & {m['pass32']:.3f} & {m['pooled']:.3f} & {m['list5']:.3f} & "
                     f"${100*d:+.1f}$ [{sign(100*lo)}, {sign(100*hi)}] \\\\")
ex = r"""
\begin{table}[!ht]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\toprule
Pair & Model & \shortstack{32 samples\\(top-1)} & \shortstack{32 lists\\pooled (top-5)} & \shortstack{One list\\(top-5)} & \shortstack{One list $-$ samples,\\points [95\% CI]} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{The readouts of Table~\ref{tab:reversal} with the same three worked examples in both models' prompts (DDXPlus, temperature 0.7, 980 patients; scored post hoc). Intervals resample the 49 conditions. The pass@32 changes of Table~\ref{tab:main} use these runs. With each model instead at the prompt where its own pass@32 is highest (chosen on the test cases), the changes are, raw and chance-corrected, in points: Qwen3-8B $-17.0$ and $-7.7$, Qwen2.5-7B $-16.3$ and $-10.6$, Qwen2.5-32B $-15.0$ and $-11.8$, OLMo~3 7B $-29.9$ and $-17.6$, OLMo~3.1 32B $-13.2$ and $-7.6$, Qwen2.5-72B $-12.3$ and $-8.8$. $^{*}$: added after the tests were fixed.}
\label{tab:examples}
\end{table}
"""
open("supp_tables.tex", "w").write(out + ex)
print("ok", n, nm_)
