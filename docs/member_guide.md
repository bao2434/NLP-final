# Member guide: running your part on Kaggle

You run one notebook, `kaggle_run.ipynb`, once per session until your plan is complete. You change
only **one line** in it: `MEMBER`. The notebook continues from your latest output dataset by itself
if it is attached, and starts fresh if none is. Everything else is already set up.

| Member | Your work | Sessions (about) |
|---|---|---|
| member1 (Bảo) | Exp 1 on MedQA | 4 |
| member2 (Trang) | Exp 1 on PubMedQA | 3–4 |
| member3 (An) | Exp 1, Exp 3, Exp 2 on MMLU | 3–4 |
| member4 (Huy) | Exp 4 on MMLU first, then Exp 1, 3, 2 on MMLU | 3–4 |

A session takes about 11 hours and stops by itself. Kaggle gives about 30 GPU hours per week, so
you can run **at most 2 sessions per week**. Start the next session soon after the previous one
ends.

## Once, before your first session

1. **Kaggle account** with a verified phone number (needed for GPU and internet).
2. **Hugging Face token:** create one (see *Hugging Face token* below).
3. **Get the notebook:** on Kaggle, **Create → New Notebook**, then **File → Import Notebook** →
   upload `notebooks/kaggle_run.ipynb` (the lead sends it, or take it from the shared `claimsqa`
   dataset).
4. **Add the token to the notebook** as the secret `HF_TOKEN` (see *Hugging Face token* below).
5. **Add the inputs:** right panel → **Add Input** → search your shared datasets and add
   `claimsqa` and `claimsqa-prepared`. Add `claimsqa-models-…` too if the lead shared any.
6. **Settings** (right panel → *Session options*): **Accelerator: GPU T4 x2**, **Internet: on**.

### Hugging Face token

The notebook downloads the models from Hugging Face. It uses your token for that: downloads with a
token are faster and are not cut off by the anonymous rate limit.

**Create the token (on huggingface.co):**

1. Sign up or log in at <https://huggingface.co> (free).
2. Click your picture (top right) → **Settings** → **Access Tokens** → **+ Create new token**.
3. Token type: **Read**. Name: e.g. `kaggle`. Click **Create token**.
4. Copy the token, which starts with `hf_`. It is shown only once. If you lose it, delete it and
   create a new one.

**Add it to the notebook (on Kaggle):**

1. Open your notebook in the editor → top menu **Add-ons** → **Secrets**.
2. **+ Add Secret**: Label **`HF_TOKEN`** (exactly this, capital letters), Value: paste your token.
   Save.
3. In the secrets list, switch the toggle next to `HF_TOKEN` **on** for this notebook. A secret
   that exists but is switched off is not visible to the notebook.

**Check it** in the log of your first session. Near the top it must say:

```
Hugging Face token: kaggle-secret
GLKB API key: not attached - fine, not needed (PubMed results come from claimsqa-prepared)
```

If it says `Hugging Face token: none`, the secret is missing, has another label, or is switched off.
The run may still work but downloads can fail or be slow, so fix it before the next session.

You do **not** need a GLKB API key. Only the lead's data preparation uses it. If you see an older
message like `Kaggle secret 'GLKB_API_KEY' … not available`, ignore it.

The token works like a password: never paste it into a notebook cell, a dataset or a chat. It
belongs only in *Secrets*, and the notebook never prints it.

## Every session

### 1. Set your member and the inputs

At the top of the second cell, once:

```python
MEMBER = "member1"     # your member number
```

Then check the inputs in the right panel:

**Before each new session: remove your old `claimsqa-memberN-s…` input and add the newest one
(the dataset you made at the end of the previous session), if you have one.**

| Session | Inputs to have attached |
|---|---|
| 1st | `claimsqa`, `claimsqa-prepared` |
| 2nd | `claimsqa`, `claimsqa-prepared`, `claimsqa-memberN-s1` |
| 3rd | `claimsqa`, `claimsqa-prepared`, `claimsqa-memberN-s2` (s1 removed) |
| … | always only your **newest** `claimsqa-memberN-sK` |

The notebook finds your newest attached output and continues from it. If none is attached, it starts
your plan from the beginning. **So forgetting to attach your newest dataset wastes a whole session:
always check the `RESUMING from` line (step 3).** Attaching only your own datasets matters too:
another member's output is ignored.

### 1b. Less than 12 GPU hours left this week? Lower `TIME_BUDGET`

The notebook assumes a full 12-hour session: `TIME_BUDGET = 645` minutes. When that runs out, it stops
starting new questions, finishes the ones in progress and saves the output (exit code 3). If your
weekly GPU quota runs out first, Kaggle kills the session instead. The output of that session may not
be saved, and its questions would have to be done again. Your earlier `claimsqa-memberN-sK`
datasets stay safe either way.

So before you commit, check how many GPU hours you have left this week. If you have less than
12, set `TIME_BUDGET` in the settings cell to fit. It is the one line below *Lead only* that you
may change:

```python
TIME_BUDGET = 360            # this session only: ~7 h quota left
```

**Rule: `TIME_BUDGET` = (hours left × 60) − 60, rounded down, and never more than 645.** The
60 minutes cover the setup at the start (about 10 min) and the questions still in progress
when the budget runs out (up to 3 at a time, 10–20 min each). It also covers saving the output.

| GPU hours left | `TIME_BUDGET` | about how many questions (at ~7 min each) |
|---|---|---|
| 12 or more | 645 (the default) | ~90 |
| 10 | 540 | ~75 |
| 8 | 420 | ~60 |
| 7 | 360 | ~50 |
| 6 | 300 | ~40 |
| 5 | 240 | ~35 |
| 4 | 180 | ~25 |
| under 3 | don't start; wait for the weekly reset | |

- A short session is saved and resumed exactly like a full one. Use the name it prints,
  `claimsqa-memberN-sK`.
- **Set it back to `645`** for the first session after your quota resets.
- In the first progress line, `budget left` should match what you set, minus a few minutes.
- member4 during Exp 4: questions run one at a time and take up to 20 min. Use the same rule.

### 2. Start it

**Save Version → Save & Run All (Commit) → Save.** The session now runs in the background, and you
can close the browser. Never do the real run by running cells by hand: it stops when the tab
closes, and the output is lost.

### 3. Check that it started correctly (after about 30–40 minutes)

*Your Work* → the notebook → the running version → **Logs** tab. Near the top you should see:

```
this session: run plan member1 (resume is decided in the plan cell)
...
================================================================================
RESUMING from /kaggle/input/.../claimsqa-member1-s1/runs
================================================================================
plan team4-v4 for member1: 1 items (estimate ... GPU hours)
```

In the 1st session the boxed line says `FRESH START: …` instead. **From the 2nd session on it must
say `RESUMING from` with your newest dataset.** If it says `FRESH START`, cancel the run (*Cancel
run* on the running version), attach your newest dataset and commit again. The first progress line
of a resumed session already counts your earlier questions, for example `progress 81/300`. Then a progress line appears
after every question:

```
run exp1_overall-… | progress 37/300 (12.3%) | … | avg 9min/unit | … | budget left 6.2h | ~39 more this session | acc …
```

**Send the lead** the `plan …` lines and the first progress line.

### 4. When the session ends

The last lines of the log tell you what to do next:

```
exit code 3 (0 = plan complete, 3 = save output and continue in a new session)
...
NEXT: open this version -> Output -> New Dataset, name it claimsqa-member1-s1 (private).
Then in the notebook remove the old claimsqa-member1-s... input, Add Input -> claimsqa-member1-s1, and commit again.
```

1. Open the finished version → **Output** tab → **New Dataset**. Use exactly the name it printed
   (`claimsqa-memberN-sK`) and keep it **Private**.
2. **Back in the notebook editor: remove your old `claimsqa-memberN-s…` input and Add Input → the
   new dataset.** Nothing in the code changes.
3. Start the next session (step 2) and check the `RESUMING from` line (step 3).

### If **Output → New Dataset** does not work

Make the same dataset by hand: download the session's output, then upload it as a new dataset. Use
either way below. The dataset must still be **named exactly `claimsqa-memberN-sK`** (the name the
log printed) and be **Private**.

**Way A: in the browser**

1. Open the finished version → **Output** tab → the **Download** button for the whole output. You
   get one zip file. It can be several GB, so use a good connection.
2. Don't unzip it. Go to **Datasets → + New Dataset**, drag the zip in, and set the title to
   `claimsqa-memberN-sK`. Check that the URL shown below the title ends in `claimsqa-memberN-sK`,
   keep it **Private**, and click **Create**. Kaggle unpacks the zip itself.
3. Wait until the dataset page shows its files. A `runs` folder must be among them, possibly inside
   another folder. That's fine: the notebook finds it.

**Way B: with the Kaggle command-line tool** (good for large outputs or a slow browser)

1. Install it, on any computer with Python 3:

   ```bash
   pip install kaggle
   ```

2. Get your API token: kaggle.com → your picture → **Settings** → **API** → **Create New Token**.
   This downloads `kaggle.json`. Put it here:
   - Windows: `C:\Users\<you>\.kaggle\kaggle.json`
   - macOS / Linux: `~/.kaggle/kaggle.json`, then run `chmod 600 ~/.kaggle/kaggle.json`

   The token is a password for your account: never share it or put it in a notebook or dataset.
3. Download the output of the notebook's latest version. `<user>/<notebook>` is the end of the
   notebook's URL, for example `kaggle.com/code/alice/claimsqa-run` → `alice/claimsqa-run`.

   ```bash
   kaggle kernels output <user>/<notebook> -p claimsqa-member1-s1
   ```

   Check that the folder `claimsqa-member1-s1` now contains `runs`.
4. Create the dataset from that folder:

   ```bash
   kaggle datasets init -p claimsqa-member1-s1
   ```

   Open the new `claimsqa-member1-s1/dataset-metadata.json` and set both names:

   ```json
   {"title": "claimsqa-member1-s1", "id": "<user>/claimsqa-member1-s1", "licenses": [{"name": "unknown"}]}
   ```

   Then upload it, including its folders (it stays private unless you add `--public`, so don't):

   ```bash
   kaggle datasets create -p claimsqa-member1-s1 --dir-mode zip
   ```

5. Open the dataset on kaggle.com and wait until it shows a `runs` folder.

Then continue as usual: **remove your old `claimsqa-memberN-s…` input and add this new dataset**,
commit, and check that the log says `RESUMING from …claimsqa-memberN-sK…`.

**Send the lead** the last progress line, the `exit code` line, the status table and the name of
the dataset you made.

| Exit code | Meaning | What to do |
|---|---|---|
| 3 | the session's time is up, nothing lost | make the dataset and start the next session |
| 0 | your plan is complete | make the dataset and share it with the lead (dataset → **Share**) |
| 2 or 1 | a problem | don't start again; send the lead the last ~50 lines of the log |

## When to stop and tell the lead

- No progress line within about 40 minutes of the start.
- The log stops with an error before the first progress line.
- `avg` is above about 15 min/unit after the first 10 questions (member4's Exp 4: above about
  20 min/unit).
- `acc` stays near 25% for every method after 20 questions.

Some lines look alarming but are normal: `WARNING … preempted … KV cache`, `FutureWarning …`,
`regenerated query differs from the stored one` and `DEBUG bm25s …`.

## Common problems

| The notebook stops with | Fix |
|---|---|
| `attach the claimsqa dataset` | add `claimsqa` as input |
| `no built data/ found` | add `claimsqa-prepared` as input |
| `FRESH START` from the 2nd session on | your newest `claimsqa-memberN-sK` is not attached, or it has a different name: cancel, attach it, commit again |
| `RESUMING from` an older session | an old dataset is attached instead of the newest: remove it, add the newest |
| `note: ignoring other members' outputs` | someone else's dataset is attached: remove it (it is not used) |
| `exit code 2` and "hardware" | the accelerator is not *GPU T4 x2* |
| `exit code 2` when loading a model | Internet is off, or the `HF_TOKEN` secret is missing or switched off (see *Hugging Face token*) |
| `Hugging Face token: none` | add the `HF_TOKEN` secret and switch it on (see *Hugging Face token*) |
| **Output → New Dataset** fails or never finishes | make the dataset by hand (*If Output → New Dataset does not work*, in step 4) |
| GPU quota used up | wait for the weekly reset, then continue as usual (newest dataset attached). Next time, with less than 12 h left, lower `TIME_BUDGET` first (step 1b) |

## member4 only

Your first item, Exp 4, measures speed, so it runs **one question at a time** (about 12–20
minutes each). Don't change anything to speed it up. Resume only from your own sessions:
Exp 4 refuses to continue from another member's output. After Exp 4, your Exp 1–3 reuse its work
and go fast.

## Rules

- Keep every dataset **private**. The data includes material we may not redistribute.
- Never paste your Hugging Face token into the notebook or the chat. It goes only in *Secrets*.
- Run only your own `MEMBER`, and attach only your own newest output dataset.
