# Stated or Sampled? — code, analysis outputs and sampled outputs

Code, analysis outputs and sampled outputs for Jairam Hathwar, *Stated or Sampled? Pass@k, Voting and Agreement
Misjudge the Differential Diagnoses of Post-Trained LLMs Answering Directly*, W3PHIAI-27 workshop at AAAI-27.
Everything needed to rerun the analyses from the released model outputs is here; rerunning the sampling needs GPUs and
the public model checkpoints listed under *Checkpoint revisions* below.

Some analysis files and scripts also cover models and data from a longer version of this study (additional medical
models, training runs and Phenopacket Store). The paper does not report them and their sampled outputs are not included.

Sampled outputs (1.8 GB): https://doi.org/10.5281/zenodo.25585013. Download `sampled_outputs.tar` there and run `unpack_outputs.sh`.

## Layout

| Path | Contents |
|---|---|
| `src/` | Sampling, grading, analysis and table/figure scripts (Python) |
| `slurm/` | Job scripts used to run them (`slurm/gpu_cluster/submit_llama.sh` lists every sampling configuration as a named mode) |
| `prompts/` | Few-shot example answers that are not derived from the reference (`fewshot_answers_q32.json`) |
| `templates/` | Chat templates given to base models that ship without one |
| `paper/refs.bib` | Bibliography |
| `analysis/` | JSON outputs of every analysis script that produced numbers in the paper (paths anonymized) |
| `outputs/` (in the archived release) | Sampled model outputs, one gzipped JSONL file per run (`<run dir>__<model tag>.jsonl.gz`); for the case reports also the judges' verdicts (`medcase_t07__judge*.jsonl.gz`) and the extracted authors' differentials (`medcase_t07__authors_ddx.jsonl.gz`; `..._clean` after `clean_authors_ddx.py`) |

Cluster paths are written as `$THESIS` (data and runs), `$OVERFLOW` (secondary runs and analyses) and `$REPO`
(this code); account and partition names are placeholders (`<account>`, `<cpu-partition>`).

## Environment

Python 3.11, vLLM 0.31.0 (sampling and judging), PyTorch with CUDA, numpy, pandas, matplotlib. Sampling ran on single
NVIDIA H200 GPUs (32B models: four shards per run; 72B models: four shards of two GPUs each, `--tp 2 --enforce-eager`); all analyses run on CPU.

## Data (not redistributed)

* **DDXPlus** (Fansi Tchango et al., 2022): download the release files, then `python src/prep_ddxplus.py` builds the
  980-patient test sample (20 per pathology), the training split used for worked examples and `conditions.json`.
* **MedCaseReasoning** (Wu et al., 2025; `zou-lab/MedCaseReasoning` on Hugging Face): `python src/prep_medcase.py`
  turns the 897-case test split into `cases_test.jsonl`; `python src/extract_medcase_ddx.py` extracts each report's
  alternative diagnoses from its reasoning notes.
* **Phenopacket Store v0.1.27** (Danis et al., 2025): `python src/prep_phenopackets.py`, then `src/make_eval_split.py`.

## Sampling

`src/sample_diagnoses.py` samples K answers per case with vLLM (resumable, shardable). Tasks: `--task ddxplus`
(closed set of 49 conditions), `casereport` (MedCaseReasoning, open-ended) and `phenopacket`. DDXPlus prompt variants:
`default`, `plain`, `cot`, `full` (probability on every condition), `fewshot` (three worked examples; `--completion`
for base models, `--fewshot-answers prompts/fewshot_answers_q32.json` for the reference-free examples) and
`mustnotmiss`. Each output line is `{case_id, model, k, temperature, samples: [{text, dx, finish}]}`.

## Analyses → paper

| Paper item | Script(s) | Analysis output |
|---|---|---|
| Sampled and stated readouts, headline tests (Tables 1, 2, clustered intervals) | `review2.py` (`--n-boot 50000` for the headline family), `stated_vs_sampled.py`, `score_ddxplus.py` | `analysis/part1/r8/review2_zs_50k.json`, `part3/` |
| Consequences: voting, agreement, stated probability | `consequences.py`, `cluster_within.py` | `analysis/part2_figures/cons/`, `part1/r11/within_zs.json` |
| Signal audit | `audit.py` | `analysis/part1/r8/audit_agree*.json` |
| Packing test, stricter packing, chance-corrected pass@32 | `packing_test.py`, `r8_controls.py`, `r11_an.py`; tables `gen_r6_tables.py`, `gen_r11b_tables.py` | `analysis/part1/r8/controls.json`, `part1/r11/` |
| Few-shot, reference-free examples, matched temperature | `review2.py`, `consequences.py`; tables `gen_fewshot_tables.py`, `gen_r4_tables.py` | `analysis/part1/r6/` |
| Greedy decoding, temperature frontier, must-not-miss prompt | `r7_analysis.py`, `robustness.py`; tables `gen_r7_tables.py`, `gen_r9_tables.py` | `analysis/part4/r7/`, `part1/r9/` |
| Must-not-miss conditions from published sources | `make_mnm_sets.py`, then `review2.py`, `r7_analysis.py`, `r8_controls.py` with the generated condition files; table `gen_r10_tables.py` | `analysis/part1/r10/` |
| Ties, list size, validity, prevalence, reference ceiling | `r12_an.py` | `analysis/part1/r12/` |
| Joint-bootstrap pooled effects, list concentration, dangerous misses, selective prediction, common cases | `r13_an.py`, `gen_r13_tables.py` | `analysis/part1/r13/r13.json` |
| Pooled effects and equivalence tests | `meta_tost.py`, `gen_meta_table.py` | `analysis/part5_pooled/meta.json` |
| Averaging stated lists | `aggregate_lists.py`; table `gen_third_tables.py` | `analysis/part1/aggregate_*.json`, `part1/third/` |
| Case reports (MedCaseReasoning) | `prep_medcase.py`, `extract_medcase_ddx.py`, `clean_authors_ddx.py` (drops category-only alternatives), `judge_medcase.py` (final diagnosis; `--ddx` for the authors' alternatives), `medcase_analysis.py`, `medcase_silver.py` (judges vs string-match silver labels); table `gen_r11_tables.py` | `analysis/part4/medcase/` |
| Appendix tables of the sampled and stated readouts, stages, 32B, medical models, Phenopacket by era (one loader, clustered intervals) | `r14_an.py`, `r14_pheno.py`; tables `gen_r14_tables.py` | `analysis/part1/r14/` |
| Seeded pick from the model's own list | `sample_diagnoses.py --prompt-variant seeded`, `seeded_an.py`; table `gen_r15_tables.py` | `analysis/part1/r15/seeded.json` |
| Free-length lists | `sample_diagnoses.py --prompt-variant freelen`, `r14_an.py --groups freelen`; table `gen_r15_tables.py` | `analysis/part1/r15/r14_freelen.json` |
| Breadth within one list vs across calls; equivalence tests; matched temperature frontier | `r16_breadth.py` (table `gen_r16_tables.py`), `tost_nulls.py`, `frontier_matched.py` | `analysis/part1/r16/` |
| Case reports with answers grouped by Mondo concept | `medcase_analysis.py --group mondo --normalizer normalizer.pkl` | `analysis/part4/medcase/medcase_mondo.json` |
| Closed-set case reports | `make_medcase_closed.py`, `sample_diagnoses.py --candidates`, `medcase_closed_an.py`; table `gen_r15_tables.py` | `analysis/part4/medcase/closed.json` |
| Qwen2.5-72B pair (zero-shot and worked examples): headline metrics, appendix readouts, chance-corrected pass@32, breadth, external must-not-miss sets | `submit_llama.sh big72`, then `slurm/r20_72b.sh` (`review2.py`, `r14_an.py --groups big72`, `r18_chance.py`, `r16_breadth.py`); tables `gen_r16_tables.py`, `gen_r18_tables.py` | `analysis/part1/r20/` |
| Single-answer prompt (one diagnosis per call), two 7–8B Qwen pairs | `sample_diagnoses.py --prompt-variant single` (`submit_llama.sh single`), then `r14_an.py --groups single`, `review2.py` | `analysis/part1/r22/` |
| One-patient example figure; samples miss but first list has the true diagnosis | `fig_example_case.py`, `miss_list_rate.py` | `analysis/part1/r21/` |
| Medical-domain pair MedGemma-4B pt/it (zero-shot and worked examples) | `submit_llama.sh medgemma` (pretrained model with `templates/medgemma_it.jinja`), then `slurm/r24_medgemma.sh` | `analysis/part1/r24/` |
| Review re-analyses: drawn pass@32 vs worked-example base, chance-corrected coverage, case reports at equal size | `r23_reanalysis.py`, `r23_medcase_eq.py` | `analysis/part1/r23/` |
| Readout reversal (first list vs 32 samples, chance-corrected), union of $k$ lists vs pass@$k$, silent errors and referral, drawn vs worked-example base with 90% intervals (TOST) | `r25_reversal.py`; table `gen_r25_tables.py`; figure `fig_reversal.py` | `analysis/part1/r25/r25.json` |
| Case reports: distinct answers after merging judge-matched paraphrases | `r25_medcase_merge.py --normalizer normalizer.pkl` | `analysis/part4/medcase/r25_merge.json` |
| Rare disease (Phenopacket Store) | `score_samples.py`, `disease_normalizer.py`, `pheno_consequences.py`, `era_table.py` | `analysis/part1/pheno/` |
| Medical models, OLMo stages, 32B, GRPO | `review2.py`, `score_ddxplus.py`, `compare_recipes.py`; training `train_grpo.py`, `rewards.py`, `merge_lora.py` | `analysis/part3/` |
| Figures | `fig_stated_sampled.py`, `fig_reversal.py`, `paper_figures.py`, `per_condition.py` | — |

Tables without a generator script were filled from the listed analysis outputs. Every DDXPlus level and difference in the
appendix comes from `review2.py`'s per-case loader; all appendix intervals are condition-clustered (Phenopacket: by disease).

## Redactions

Some base-model generations contain random web text. Strings shaped like API keys or email addresses in the sampled
outputs are replaced with `[REDACTED_KEY]` and `[REDACTED_EMAIL]`; nothing else in the text was edited apart from cluster paths.

## Shuffled option order

`src/sample_diagnoses_shuf.py` (job script `slurm/shuf.sbatch`) shuffles the order of the 49 conditions independently in
every call; `src/score_shuffled.py` scores those runs, `src/w1_cons.py` scores voting and agreement, and `src/build_w1_table.py` makes the tables from
`analysis/shuffled/`. `src/r26_extras.py` and `src/build_supp.py` produce the supplementary tables added for the
camera-ready. `src/resp_extras.py` scores the stated lists with worked examples, `src/olmo_t1.py` and `src/ece_t1.py`
give the temperature-1.0 rows and calibration values (all three read `$THESIS`). The min-p runs
(`outputs/minp10_t10__*`, `minp10_t15__*`) are summarized in `analysis/minp/minp.json`.

**Parser versions.** The main tables were scored with a parser that reads only a `diagnosis` field; the camera-ready
scripts also accept `answer` (they set `DX_ANSWER_KEY=1` themselves). The two differ by at most 0.002 on a few base-model
figures.

## Reproducing a table from the released outputs

```bash
# example: headline base-vs-post tests for the zero-shot pairs at T=0.7
python src/review2.py --runs RUNS --cases cases_test.jsonl --conditions-json release_conditions.json \
    --pairs "pair_q3:qwen3-8b-base>qwen3-8b pair25_t07:qwen25-7b-base>qwen25-7b-it" --out review2.json
```

`RUNS/<run dir>/<model tag>/samples.jsonl` is obtained by decompressing `outputs/<run dir>__<model tag>.jsonl.gz`;
`bash unpack_outputs.sh outputs RUNS` does this for every file.

## Checkpoint revisions

Hugging Face revisions (`refs/main` of the cache used for sampling, read Dec 14 2026; the cache holds one snapshot per model).

```
Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 | Qwen3-8B-Base 49e3418fbbbca6ecbdf9608b4d22e5a407081db4
Qwen2.5-7B d149729398750b98c0af14eb82c78cfe92750796 | Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28
Qwen2.5-72B efba10c8e54e91e0d9570ab5f7b51a958474d4cb | Qwen2.5-72B-Instruct 495f39366efef23836d0cfae4fbe635880d2be31
Olmo-3-1025-7B a81bae42db3975be1671e27b9c9a56da1a9f980f | Olmo-3-7B-Instruct 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc
Olmo-3-1125-32B (base of OLMo 3.1 32B) c2b61dae89a1ad10e4ad5653d0e46b590902607b | Olmo-3.1-32B-Instruct ac0587e4a7744a551c059d8cd17ba220bc940dae
Qwen2.5-32B 1818d35814b8319459f4bd55ed1ac8709630f003 | Qwen2.5-32B-Instruct 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
Mistral-7B-v0.3 caa1feb0e54d415e2df31207e5f4e273e33509b1 | Mistral-7B-Instruct-v0.3 c170c708c41dac9275d15a8fff4eca08d52bab71
medgemma-4b-pt 1b7b4a7e462da7ab2bc40591ec86ca449edc388a | medgemma-4b-it 290cda5eeccbee130f987c4ad74a59ae6f196408
Judges: Mistral-Small-24B-Instruct-2501 8f4e4ef338fcc155464a42e15580e27a3bc91dd9 | phi-4 2db69c1c3e91a05d2c64a3185acfbaf36f744e25
Caveat: these are the cache's current refs/main, not proof of the revision at sampling time; the cache holds one snapshot per model, so a re-download would have replaced it. Check against run logs if any exist.
```

## License

The code (`src/`, `slurm/`, `templates/`, `unpack_outputs.sh`) is released under the MIT License (`LICENSE`). The sampled
outputs, judge verdicts and analysis JSONs are released under CC BY 4.0, subject to the licenses of the models that
generated them.

The datasets remain under their own licenses and should be cited: DDXPlus (Fansi Tchango et al., 2022; CC BY) and
MedCaseReasoning (Wu et al., 2025; labelled MIT on its Hugging Face card and CC BY 4.0 in its GitHub README; derived
from the PubMed Central Open Access Subset, whose articles carry their own licenses). Files under `medcase_t07` and
`medcase_closed` are model outputs and diagnoses extracted from those case reports.
