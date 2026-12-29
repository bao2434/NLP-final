# Running the CLAIMS experiments on Kaggle

> **Members:** the short how-to-run version is `docs/member_guide.md`. This file is the full
> reference (lead setup, log details, merge).

Everything runs from one notebook, `notebooks/kaggle_run.ipynb`, and one private dataset, `claimsqa`
(code + data). The scope is the reduced one of `docs/experiment-scope.md`: 300 questions per
dataset, 1 answer ordering, Experiments 2–4 on MMLU only with P0 and P, Exp 4 = the latency
experiment (100 MMLU questions, one at a time).

**Status (2026-12-12):** the setup check and the data preparation are done. `claimsqa-prepared`
holds the indexes, the 500-question samples and the PubMed results for all sampled questions. The
runs use the first 300 of each sample (PubMedQA: a fixed random 300), so `claimsqa-prepared` stays
as it is. The plans are now **`team4-v4`**; the earlier test sessions are not continued.

### Start here (2026-12-12)

1. **Lead:** on your computer run `python scripts/package_kaggle.py`, then on Kaggle open the
   `claimsqa` dataset → **New Version** → upload `dist/claimsqa-kaggle.zip`. Check that the sharing
   with the other three members is still on.
2. **Everyone:** import the notebook again from the new zip (**File → Import Notebook** →
   `notebooks/kaggle_run.ipynb`), or in your existing notebook make sure the input panel shows the
   newest `claimsqa` version (Kaggle does not update an attached dataset by itself).
3. **Everyone:** `MEMBER = "memberN"`, **no `claimsqa-memberN-s…` input attached** for a first session (member1 attaches
   `claimsqa-member1-s1`, the team4-v4 session of 2026-12-12), every switch off. Commit (Part 2).
4. **Everyone, after ~1 hour:** send the lead the plan lines at the top of the log and the first
   progress lines (see *What to send the lead*).
5. Continue with new sessions (Part 3) until the plan cell prints `exit code 0`.

## Overview: the order of sessions

| # | Who | Session | Notebook setting | Time | Produces |
|---|---|---|---|---|---|
| 1 | lead | upload code + data | – | – | dataset `claimsqa` (new version 2026-12-12) |
| 2 | lead | setup check | `CHECK_ONLY = True` | ~10 min | – (done ✔) |
| 3 | lead | prepare data | `PREPARE = True` | ~1.5 h build + ~2 h prefetch | dataset `claimsqa-prepared` (done ✔) |
| 4 | lead | optional: models | `DOWNLOAD_MODELS = "..."` | ~30 min each | datasets `claimsqa-models-*` |
| 5 | each member | run your plan | `MEMBER = "memberN"` | 12 h per session, 3 sessions | dataset `claimsqa-memberN-sK` |
| 6 | lead | merge + report | `MERGE = True` | < 1 h | the reports |

Members can only start once step 3 is done. Use **one switch per session**: the notebook prints
`this session: ...` at the top so you can check what it is about to do.

## Who runs what

Corpus: only the MedQA textbooks and PubMed are searched (Simple Wikipedia and StatPearls stay in
`claimsqa-prepared` but are not used). Nothing has to be rebuilt.

Four plans in `plans/` (plan id `team4-v4`). Positions are positions in each dataset's question
list (the first 300 of the sample; Exp 4 the first 100 MMLU). Each member runs exactly their plan:
every (experiment, dataset, question) belongs to one member only, and the lead's merge refuses
duplicates.

| Member | Plan | Work, in this order | GPU hours (est.) |
|---|---|---|---|
| member1 | `plans/member1.json` | Exp 1 on MedQA 0–299 | ~30 |
| member2 | `plans/member2.json` | Exp 1 on PubMedQA 0–299 | ~30 |
| member3 | `plans/member3.json` | Exp 1, then Exp 3, then Exp 2 on MMLU 100–299 | ~29 |
| member4 | `plans/member4.json` | **Exp 4 on MMLU 0–99 first**, then Exp 1, 3, 2 on MMLU 0–99 | ~26 + team reserve |

- Exp 1 runs B0, B1, B2, P0 and P; Exp 2, 3 and 4 run P0 and P only. k = 10 except in Exp 4
  (k = 5 and 10).
- Exp 2 and 3 on a question reuse that question's Exp 1 work (same member), so they are short.
- **member4:** Exp 4 measures latency. It runs **one question at a time** (about 12 minutes per
  question, ~20 hours for the 100: k = 10 and k = 5 are each computed from scratch). It loads and
  warms up all models first, generates each question's search query again to time it, and keeps
  its own cache (`runs/cache-exp4_roots`), which must start empty. Do not add `--parallel` to the
  plan cell, do not change the plan order, and resume only from your own sessions. After Exp 4,
  member4's Exp 1–3 on the same questions reuse Exp 4's work and go fast; member4 is then the
  team reserve for anyone who falls behind.

Sessions per member (a session stops starting new questions after 645 min ≈ 10.75 h; the weekly quota is ~30 h, so at most
two sessions per week):

| Member | Session 1 | Session 2 | Session 3 |
|---|---|---|---|
| member1, member2 | Exp 1, ~110 questions | ~110 more | the rest (~80) |
| member3 | Exp 1, ~110 questions | rest of Exp 1, start of Exp 3 | Exp 3, Exp 2 |
| member4 | Exp 4, ~55 questions | rest of Exp 4, then Exp 1 | Exp 1 (fast), Exp 3, Exp 2; then reserve |

These are estimates; the progress lines tell the real pace. If a member falls far behind, tell the
lead: the remaining questions can be moved to member4.

## Kaggle basics you need

- **Account:** a Kaggle account with a verified phone number (required for GPU and internet).
- **GPU quota:** about 30 hours per week (*Settings → Quota*, or the top of the notebook editor).
- **Long runs must be committed:** **Save Version → Save & Run All (Commit)**. That runs the whole
  notebook in the background for up to 12 hours, even if you close the browser, and keeps its
  output. An interactive session stops when you leave and loses its output.
- **Output:** everything in `/kaggle/working` is kept as the version's output (20 GB max). A
  version's output can be turned into a dataset (**Output → New Dataset**) and attached later.
- **Paths:** attached datasets appear under `/kaggle/input/datasets/<owner>/<dataset>/...`. The
  notebook finds the code, data, models and the members' output datasets by itself; no paths
  to copy.
- **Python:** Kaggle's Python is 3.13; claimsqa needs older package versions, so cell 1 builds a
  separate Python 3.11 environment (about 2 minutes with internet on). Nothing to do for you.
- **Notebook settings** are all in the second cell. Each session: **Accelerator → GPU T4 x2**,
  **Internet → on**, the secrets switched on (below).

## Part 1: one-time setup (lead)

### 1.1 Build and upload the dataset

On your computer, in the project folder:

1. The 18 English MedQA textbooks must be in `data/MedQA-textbooks/data_clean/textbooks/en/`.
2. **Also put the original MedQA US test file back**, e.g.
   `data/MedQA-textbooks/data_clean/questions/US/4_options/phrases_no_exclude_test.jsonl` (from the
   same MedQA download as the textbooks). It holds each question's USMLE step, used to stratify the
   MedQA sample. Without it MedQA is sampled at random. Add it now: adding it after step 3 changes
   the sample and wastes the prefetching and any runs.
3. Run `python scripts/package_kaggle.py`. It writes `dist/claimsqa-kaggle.zip` (~30 MB).
4. On Kaggle: **Datasets → New Dataset** (or, if it exists, the `claimsqa` page → **New Version**),
   upload the zip, name **`claimsqa`**, **Private**. The textbooks and the paper PDF are not ours to
   redistribute, so never make it public.
5. Share it: dataset → **Settings → Sharing** → add the other three members.

The notebook also comes from this zip: **File → Import Notebook** → `notebooks/kaggle_run.ipynb`.
After a new `claimsqa` version, import the notebook again too (your Kaggle copy does not update by
itself), and check that the input panel shows the newest `claimsqa` version.

### 1.2 Secrets (every member, in their own account)

Notebook editor: **Add-ons → Secrets**, add, then switch on the toggle for this notebook:

| Secret name | Value | Needed by |
|---|---|---|
| `HF_TOKEN` | your Hugging Face access token (read access) | everyone (model downloads) |
| `GLKB_API_KEY` | the GLKB API key | the lead's prepare session; members only if PubMed results are missing |

Secret values are never printed or saved by the code; the log only says `kaggle-secret` or `none`.

### 1.3 Setup check (done)

`CHECK_ONLY = True`, commit. The log of cell 1 ends with
`python 3.11.x | torch 2.4.0+cu121 cuda True x2 ['Tesla T4', 'Tesla T4'] | ... | vllm 0.6.3.post1`
and `all imports OK`. Repeat it only if the install changes.

### 1.4 Prepare the data (lead, once) — done

Done on 2026-12-11 in two sessions: the first built everything but stopped at the start of the
prefetch (a model without a chat template, since fixed); the second reused the indexes and fetched
all 1,500 questions in 114 minutes. Only repeat this section if the data must be rebuilt.

It downloads the question sets, draws the 500-question samples, downloads Simple Wikipedia and
StatPearls, builds the search indexes, and fetches the PubMed results for the 1,500 sampled
questions in advance (so members' runs don't need GLKB).

1. Inputs: `claimsqa`. GPU T4 x2, internet on, both secrets on.
2. Second cell: `PREPARE = True` (keep `PREFETCH = True`). Everything else off.
3. **Save Version → Save & Run All (Commit)**.
4. While it runs, the log shows the progress of each step; the prefetch prints
   `prefetch N/1500 (x%) | ok …, failed … | … min elapsed, ETA … min` after every 32 questions.
5. When it finishes, check the log:
   - `sample medqa: 500 questions, strata usmle_step ...` and `sample mmlu: 500 questions, strata
     subject ...`, **no WARNING line** (a WARNING means the MedQA file of 1.1 step 2 was not found:
     fix that and start this step again from scratch);
   - `probe-pubmed`: GLKB reachable and the key accepted;
   - `build-corpus`: a line for `wiki_simple`, `textbooks` and `statpearls`;
   - `prefetch exit code 0` (done) or `3` (ran out of time, see below); a few `failed` are fine.
6. Output → **New Dataset** → **`claimsqa-prepared`**, private, shared with the team. If Kaggle
   cannot turn the output into a dataset, do it by hand (below).

**`claimsqa-prepared` by hand.** Download the output with the Kaggle CLI
(`kaggle kernels output <you>/<notebook> -p D:\kaggle-out`). Keep only the folder
`claimsqa\data` with these parts; the rest of the output is an old copy of the code and must not be
uploaded:

```
claimsqa\data\
  corpora\             indexes (corpus_manifest.json, statpearls\, textbooks\, wiki_simple\)
  datasets\            questions, and samples\medqa-n500-s2026.txt, samples\mmlu-n500-s2026.txt
  pubmed_store.jsonl   the prefetched PubMed results (3,000 lines: 2 per question)
```

`raw\` and `MedQA-textbooks\` are not needed for the runs (the samples and indexes are already
built from them). Zip with `tar -a -c -f claimsqa-prepared.zip claimsqa` in the folder above it
(not with *Compress-Archive* or *Send to → Compressed folder*, which fail on files over 2 GB) and
upload the zip as the dataset, or as **New Version** with the old files removed. Uploading single
files on the website puts them at the top level, where the runs don't look.

VS Code may mark lines of `pubmed_store.jsonl` as errors: it is JSON *Lines* (one object per line,
some 30,000+ characters long), not one JSON document. The file is fine.

If the prefetch stopped with exit code 3 (or 1 after a fix): run the notebook again with
`claimsqa-prepared` attached as well and the same settings. The log says `prepare: starting from
/kaggle/input/...`; finished indexes are not rebuilt (`... already built; skipping`) and the
prefetch continues where it stopped. Publish the output as a **new version** of
`claimsqa-prepared`.

If the StatPearls download fails (its address is not yet confirmed): download the StatPearls
`.tar.gz` from the NCBI Bookshelf, upload it as a dataset, and in cell 1a add
`"--input", "statpearls=/kaggle/input/datasets/<you>/<dataset>/<file>.tar.gz"` to the
`build-corpus` line.

### 1.5 Optional: models as datasets

Without this, every session downloads the models from Hugging Face (several GB, a few minutes,
needs internet and `HF_TOKEN`). That works fine; this step only saves time. Output is limited to
20 GB, so two sessions:

1. `DOWNLOAD_MODELS = "mistral-7b-instruct-v0.1,bge-large-en-v1.5,bge-reranker-v2-gemma"`, commit →
   dataset **`claimsqa-models-main`**.
2. `DOWNLOAD_MODELS = "biomistral-7b"`, commit → dataset **`claimsqa-models-exp2`** (members 3 and
   4 only).

Share both. Sessions that attach them load the models from disk.

(`PACK_ENV = True` similarly saves the Python environment as `claimsqa-env`; only worth it for
sessions with internet off, since the install takes ~2 minutes.)

## Part 2: every member, first session

**Lead first:** share both `claimsqa` (the newest version) and `claimsqa-prepared` with the other
three members (dataset → **Share** → add their Kaggle usernames; keep both private). Member1 is the
lead's own plan.

1. Import the notebook (**File → Import Notebook** → `notebooks/kaggle_run.ipynb` from the zip),
   or open the lead's and click **Copy & Edit**.
2. **Add Input**: `claimsqa`, `claimsqa-prepared`, and the model datasets if they exist
   (`claimsqa-models-main`; members 3 and 4 also `claimsqa-models-exp2`).
3. **Accelerator**: *GPU T4 x2*. **Internet**: on. **Secrets**: `HF_TOKEN` on. The GLKB key is
   not needed: all PubMed results are already in `claimsqa-prepared`.
4. Second cell: `MEMBER = "member1"` (2, 3 or 4), every switch off, no `claimsqa-memberN-s…` input. The
   first output line must say `this session: run plan member1`.
5. **Save Version → Save & Run All (Commit)**.

The notebook builds the environment (~2 min), checks the GPUs, loads the models and runs your plan.
It stops starting new questions after 645 minutes (≈ 10.75 h; `TIME_BUDGET` in the settings cell), finishes the ones in progress, and ends
before Kaggle's 12-hour limit.

Want to see that it starts before committing? Run the cells interactively until the first
`progress` line appears, then stop and commit. Don't do the real run interactively: it stops when
the tab closes or the computer sleeps, and its output is lost.

### Watching progress

Open the running version (*Your Work* → the notebook → the running version) and look at its
**Logs** tab; it updates while the session runs. The run first prints your plan:

```
plan team4-v4 for member4: 4 items (estimate 25.7 GPU hours)
  1. exp4 mmlu positions [0,100): 100 questions, methods P0, P (one question at a time, strict latency) -> run …
  2. exp1 mmlu positions [0,100): 100 questions, methods B0, B1, B2, P0, P (parallel) -> run …
```

Check that it is yours. Exp 1–3 work on **3 questions at once** and
merges their LLM calls into shared GPU batches (one batch takes about as long as its longest
answer, whatever its size), so it first prints `processing 3 questions at a time`. After every
question the run prints:

```
run exp1_overall-… | progress 37/300 (12.3%) | medqa:0123/0 18min | avg 6min/unit | ETA 26.3h | budget left 7.6h | ~76 more this session | acc B0 52% B1 58% B2 55% P0 57% P 61% (n=37)
```

- `progress`: questions done / total of this run, including earlier sessions;
- `medqa:0123/0 18min`: the question just finished and how long it was in progress (3 run at once,
  so this is about 3 times `avg`);
- `avg`, `ETA`: time between finished questions this session (the real cost per question), and
  time to finish this run;
- `budget left`, `~N more this session`: what still fits before the session stops itself;
- `acc`: running accuracy per method (a rough monitor; the final report computes the real numbers);
- `time …` (at the end): where this question's time went, e.g. `time prep 3s retrieval 2s B1 4s
  B2 1min P0 5min P 3min qa 1min`. The first method that needs claims also pays for the shared
  claim extraction. The first question of a session also loads the models, so `avg` leaves it out.
  With 3 questions at once these are wall-clock times shared with the other two questions.
- `P0: step 2/5: …` lines: P0's and P's layer-by-layer summaries while they run.

While a question runs, P0 and P print a line after each stage, and every other method one line
when its context is ready. Each line starts with experiment, method, question, setting (if any)
and worker (`w0`–`w2`, numbered from 0, when several questions run at once):

```
exp1 mmlu:0123/0 [w2]: query prep 3s, retrieval 2s
exp1 P0 mmlu:0123/0 [w2]: claim extraction 1min
exp1 P0 mmlu:0123/0 [w2]: relevance 20s
exp1 P0 mmlu:0123/0 [w2]: triple extraction 45s
exp1 P0 mmlu:0123/0 [w2]: graph 2s
exp1 P0 mmlu:0123/0 [w2]: root selection 1min
exp1 P0 mmlu:0123/0 [w2]: summarization 3min
exp1 P0 mmlu:0123/0 [w2]: final compression 10s
exp1 P0 mmlu:0123/0 [w2]: attribution 0s
exp1 P0 mmlu:0123/0 [w2]: context built in 6min | 160 claims, 10 roots, …
exp1 P mmlu:0123/0 [w2]: claim extraction (reused) 1min
exp1 P0 mmlu:0123/0 [w2]: qa 20s, answer extraction 5s -> C
exp1 mmlu:0123/0 [w2]: answered B0, B1, B2, P0, P in 40s
```

`(reused)`: computed earlier for another method or experiment, charged at its measured time.

**Exp 4 (member4)** looks different: no `processing 3 questions at a time`, no worker tag, k = 10
before k = 5, and a QA line per method and k:

```
strict latency: own cache /kaggle/working/runs/cache-exp4_roots (one question at a time, models warmed up first, waiting excluded)
run exp4_roots-…: 100 units, 0 already done, 100 to do
strict latency: models and indexes loaded and warmed up in 3min
exp4 mmlu:0000/0: query prep 25s, retrieval 3s
exp4 P0 mmlu:0000/0 [k=10]: claim extraction 1min
…
exp4 P0 mmlu:0000/0 [k=10]: context built in 5min | …
exp4 P mmlu:0000/0 [k=10]: claim extraction (reused) 1min
…
exp4 P0 mmlu:0000/0 [k=5]: claim extraction (reused) 1min
exp4 P0 mmlu:0000/0 [k=5]: root selection 1min
…
exp4 P0 mmlu:0000/0 [k=10]: qa 15s, answer extraction 2s -> B
exp4 P mmlu:0000/0 [k=10]: qa 14s, answer extraction 2s -> B
exp4 P0 mmlu:0000/0 [k=5]: qa 13s, answer extraction 2s -> B
exp4 P mmlu:0000/0 [k=5]: qa 13s, answer extraction 2s -> C
exp4 mmlu:0000/0: answered P0, P in 1min
run exp4_roots-… | progress 1/100 (1.0%) | … | acc P0@k=10 100% P@k=10 100% P0@k=5 100% P@k=5 0% (n=1)
```

Claim extraction, relevance, triples and graph are computed once per question and shown as
`(reused)` for the other method and k; everything from root selection on is computed for each
method and k. An occasional `regenerated query differs from the stored one` line is harmless (the
query is generated again only to time it).

Members 3 and 4 see one run after the other (the order of the plan). Exp 2 and 3 reuse cached
work and go faster; Exp 2 prints `[biomistral-7b]: answered P0, P in …` per question. The same
lines are saved in `runs/logs/<run id>.log` in the output.

Times in Exp 1–3 are shared with the other questions running at the same time: use them to see
progress, not as latency results. Latency results come from Exp 4 only.

**Stop and send the log** if: no progress line appears within ~30 minutes of the start (Exp 4:
~40 minutes); Exp 1 shows `avg` above ~10 min/unit or Exp 4 above ~20 min/unit after the first 10
questions; or `acc` stays near 25% (chance) for every method.

### What to send the lead

After about an hour, and at the end of every session (copy from the Logs tab):

1. the plan lines at the top (`plan team4-v4 for memberN: …` and the numbered items);
2. the latest progress line (`progress …/… | … | avg …/unit | …`);
3. at the end: the `exit code` line, the `status` table, and the name of the output dataset you
   made (`claimsqa-memberN-sK`).

### Reading the result

At the end, the plan cell prints `exit code N` and a `status` table of done/remaining questions:

| Exit code | Meaning | What to do |
|---|---|---|
| 0 | your plan is complete | publish the output (Part 3, step 1) and tell the lead |
| 3 | time budget reached, nothing lost | continue in a new session (Part 3) |
| 2 | setup problem: config, plan, hardware or a model failed to load | read the error above it; usually the wrong accelerator, a missing input, or no internet and no model datasets |
| 1 | unexpected error | send the log |

## Part 3: continuing in the next session

Each session's output contains the results of all earlier sessions, so you always continue from the
most recent one.

1. Open the finished version → **Output** → **New Dataset**: `claimsqa-member1-s1` (s2, s3, ...
   later). Private.
2. In the notebook editor, **Add Input** → that dataset.
3. Nothing to change in the notebook: it continues from the newest attached
   `claimsqa-<MEMBER>-sK` by itself (boxed `RESUMING from …` line), ignores other members' outputs,
   and starts fresh (`FRESH START`) when none is attached. Remove older `-s…` inputs so only the
   newest is attached. `RESUME_OVERRIDE` in the settings cell forces a specific dataset (lead only).
4. Commit again. Questions already done are skipped; a question interrupted mid-way is redone.
   The cache comes along, so work done in earlier sessions (including member4's Exp 4 cache) is
   reused, not recomputed.

Don't change `MEMBER`, the plan files or the configs between sessions, and resume only from your
own latest output. The run checks this and stops with exit code 2 if the settings no longer match
the earlier sessions. If a new `claimsqa` version comes out mid-way, the lead says whether to
switch to it; by default keep the version you started with.

## Part 4: merge and report (lead, at the end)

When all four members finished with exit code 0:

1. Each member shares their **final** session dataset (e.g. `claimsqa-member2-s4`) with the lead
   (dataset → **Share**).
2. The lead attaches `claimsqa`, `claimsqa-prepared` and the four final datasets. Remove older
   `claimsqa-member1-s…` inputs if you can; if one stays attached, the notebook uses the newest
   session of each member anyway.
3. Second cell: leave `MEMBER` and every other switch as they are, set `MERGE = True`, commit.
4. Check the log:
   - a box listing the dataset picked for each member (`member1: claimsqa-member1-s4`, …);
   - `progress per member`: every item should read `N/N units started`. If one doesn't, that
     member's dataset is not their final one: attach the right one and commit again;
   - `merge exit code 0`, then one `report …: exit code 0` per experiment, then `DONE`.
5. `merge` checks that the four plans cover every sampled question exactly once and that everyone
   used the same settings, and stops if not (`STOP: the merge was refused`, with the reasons
   above it). The results are in the version's Output under `merged/<run>/`, one folder per
   experiment: `summary.md` (start here), `accuracy.csv`, `latency.csv`, the win/loss tables and
   `report.json`. Exp 4's folder also has `latency_stages.csv` (mean, median and 90th percentile
   per method, k and stage): these are the latency results. The latency tables of Exp 1–3 are
   marked "not comparable" (several questions shared GPU batches).

A report before everyone is done: set `MERGE = "partial"` instead. It merges whatever is attached
(members with nothing attached are left out), and each folder gets `covered_qids.txt` listing
the questions included. Use `MERGE = True` for the final report.

If the automatic choice is ever wrong, `MERGE_INPUTS = ["<member1 runs path>", …, "<member4 runs
path>"]` (in member order, paths from the *Input* panel) forces the four folders.

## Common problems

| Problem | Likely cause |
|---|---|
| `attach the claimsqa dataset` | `claimsqa` not added as input |
| `no built data/ found` | `claimsqa-prepared` not attached (or still the old notebook: import it again) |
| first line is not `this session: run plan memberN` | a switch from a lead session is still on |
| `IMPORT PROBLEMS` after the install | the environment build failed: check internet is on and send the log |
| exit code 2 with "hardware" in the message | the accelerator is not *GPU T4 x2* |
| CUDA out-of-memory, or a crash right after `processing 3 questions at a time` | too much at once for the GPU: in the plan cell add `"--parallel", "2"` (or `"1"`) to `argv`, commit again with your newest output attached, and tell the lead (Exp 4 ignores this: it always runs one at a time) |
| exit code 2, `cache-exp4_roots already holds cached work of …` | Exp 4's cache is not its own: `RESUME_OVERRIDE` points at someone else's output or an old run. Clear it and attach only your own newest output (or none, to start fresh) |
| the first lines show `plan team4-v3` or 500-question ranges | an old `claimsqa` version is attached: attach the newest one and import the notebook again |
| exit code 2 when loading a model | no internet and the model datasets are not attached, or `HF_TOKEN` is off |
| `WARNING: MedQA sampled without USMLE-step strata` | the original MedQA US test file is missing (1.1 step 2) |
| Output → New Dataset does not work | build `claimsqa-prepared` by hand (1.4) |
| VS Code shows errors in `pubmed_store.jsonl` | not real: it is JSON Lines (1.4) |
| `429 Too Many Requests` lines during the prefetch | NCBI rate limit; the request is retried and normally succeeds a second later |
| PubMed questions marked `failed_retrieval` in the report | the prefetched results don't cover them: switch on `GLKB_API_KEY` and internet, or ask the lead to rerun the prefetch |
| out of GPU quota | wait for the weekly reset; the run resumes from the last saved session |
