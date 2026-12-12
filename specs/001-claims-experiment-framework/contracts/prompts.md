# Contract: Prompt catalogue (`prompts/v1`)

Source: Guan, Huang & Liu (ACL 2026), `docs/2026.acl-long.743.pdf`, Appendix A–E, Prompts 1–8.
Prompts marked **PAPER** are transcribed verbatim (only PDF-extraction artifacts fixed: spacing
around punctuation such as `CLAIM :` → `CLAIM:`, `self - contained` → `self-contained`,
`kg/ m` → `kg/m²`). Prompts marked **AUTHORED** are not published in the paper and are
project-written; they are a recorded deviation (constitution I) and versioned like the others.

Implementation rules:

- Each prompt is a file `src/claimsqa/prompts/v1/<name>.txt` shipped as **package data** (loaded
  with `importlib.resources`), so it works from the Kaggle code dataset with no access to the PDF.
- Placeholders use `{name}`; rendering uses `str.format_map` with strict missing-key errors.
- Every prompt is sent as a single user turn through the model's own chat template
  (`tokenizer.apply_chat_template`), per paper App. E ("each model's provided chat templates").
  Mistral-7B-Instruct-v0.1 has no system role, so no system prompt is used for any model.
- The cache key includes `prompts_version` and the SHA-256 of the prompt file.
- A unit test checks every PAPER prompt file against a stored hash so accidental edits fail CI.

| File | Step | Origin | Placeholders | Output parsing |
|---|---|---|---|---|
| `rewrite_question.txt` | query prep: question rewriting | AUTHORED | `question`, `answer_options` | whole output, stripped, first paragraph |
| `hyde.txt` | query prep: HyDE candidate answer | PAPER Prompt 3 | `question`, `answer_options` | free text = explanation; chosen letter parsed by regex (logged only) |
| `claim_extract.txt` | claim extraction pass 1 | PAPER Prompt 1 | `text` | lines matching `^\s*CLAIM\s*:\s*(.+)` |
| `claim_verify.txt` | claim extraction pass 2 | PAPER Prompt 2 | `claims`, `text` | same; `NO_ADDITIONAL_CLAIMS` ⇒ none |
| `triple_extract.txt` | triple extraction | PAPER Prompt 6 | `claim` | `SUBJECT:`/`PREDICATE:`/`OBJECT:` lines, all non-empty |
| `triple_repair.txt` | fallback 1 | AUTHORED | `claim`, `previous_output`, `problem` | same as above |
| `entity_pair.txt` | fallback 2a | AUTHORED | `claim` | `ENTITY:` lines, first two distinct |
| `relation.txt` | fallback 2b | AUTHORED | `claim`, `entity1`, `entity2` | `RELATION:` line |
| `claim_of_interest.txt` | P_0 test summary | PAPER Prompt 4 | `question`, `claim`, `unique_contexts` | whole output |
| `layerwise_summary.txt` | layerwise + compression | PAPER Prompt 5 | `context_summaries`, `claims` | text after optional `Summary:` |
| `qa.txt` | final QA (all arms with context) | PAPER Prompt 7 | `context_claims`, `question`, `answer_choices` | free text |
| `qa_no_context.txt` | final QA, B0 | PAPER Prompt 7 minus `Contexts:` line | `question`, `answer_choices` | free text |
| `answer_extract.txt` | answer extraction | PAPER Prompt 8 | `provided_answer`, `answer_choices` | JSON `{"answer": "<lowercase letter>"}` enforced by lm-format-enforcer (enum of valid letters) |

Formatting of inserted values:

- `answer_options` / `answer_choices` in prompts 3, 7: one per line, `A. <text>` (for the current
  ordering). In prompt 8, `answer_choices` is the letter list, e.g. `(A), (B), (C), or (D)`.
- `claims` in prompt 2: existing claims, one per line as `CLAIM: ...`.
- `unique_contexts` in prompt 4: deduplicated one-hop neighbor claims, one per line, `- ...`.
- `context_summaries` in prompt 5: outer-layer summaries, one per line `- ...` (empty string if
  none); `claims`: the claim(s) being summarized, one per line.
- Compression (paper App. A.5 gives no prompt): each K-Means cluster is summarized with
  `layerwise_summary.txt`, cluster members as `claims`, empty `context_summaries` (reuses the paper
  prompt instead of authoring a new one).
- `context_claims` in prompt 7: root summaries in final root order, separated by blank lines (CLAIMS);
  `[i] (source: title) text` chunks (B1); `- claim` bullets (B2).

---

## PAPER prompts (verbatim)

### `claim_extract.txt` — Prompt 1

```text
Extract ALL claims from this medical text as independent statements. For each claim:
1. Make it atomic - break apart any grouped findings/measurements into individual claims, even if they were presented together in the text (e.g., if text says 'measurements A, B and C showed improvement', create three separate claims)
2. Make it standalone by including ALL necessary context within each claim:
- Study type and time period
- Population characteristics and sample size
- Study setting
- Relevant conditions
- Statistical Significance if noted
3. Structure each claim as a complete sentence that:
- Avoids phrases like 'the study found' or 'results showed'
- Includes full technical terms with abbreviations
- Could be understood without any other context
- Contains all qualifying information
Example transformations:
BAD claims (missing context, ambiguous source, or incomplete):
CLAIM: Blood pressure and heart rate improved.
CLAIM: The study found improvements in vital signs.
CLAIM: 30% of patients showed positive outcomes.
CLAIM: This randomized trial demonstrated efficacy.
CLAIM: In this study, BMI decreased significantly.
CLAIM: The present analysis showed improved outcomes..
GOOD claims:
CLAIM: The 2010-2015 Mayo Clinic randomized controlled trial of 100 hypertensive patients aged 45-65 demonstrated systolic blood pressure decreases of 15 mmHg (95% CI: 10-20 mmHg, p<0.001) after 6 weeks of treatment.
CLAIM: The 2010-2015 Mayo Clinic randomized controlled trial of 100 hypertensive patients aged 45-65 showed resting heart rate decreases of 8 bpm (95% CI: 5-11 bpm, p<0.001) after 6 weeks of treatment.
CLAIM: The 2018-2020 Cleveland Clinic prospective cohort study of 250 diabetic patients aged 30-50 demonstrated hemoglobin A1C level decreases of 1.2% (95% CI: 0.8-1.6%, p<0.01) in the intervention group receiving intensive lifestyle modification.
CLAIM: The 2015-2017 Johns Hopkins Hospital double-blind placebo-controlled trial of 180 arthritis patients aged 50-75 showed morning stiffness duration decreases of 45 minutes (95% CI: 30-60 minutes, p<0.005) in patients receiving the experimental treatment.
CLAIM: The 2012-2014 Stanford Medical Center retrospective analysis of 300 obesity clinic patients aged 18-40 demonstrated body mass index decreases of 2.5 kg/m² (95% CI: 1.8-3.2 kg/m², p<0.001) after 12 months of structured weight management.
Format each claim starting with 'CLAIM:' on a new line. Include every finding mentioned in the text, no matter how minor.
Text: {text}
```

### `claim_verify.txt` — Prompt 2

```text
Given these existing claims, find any ADDITIONAL claims from the text that weren't already captured.
Do NOT modify or restate the existing claims - only add new ones.
If all claims have already been captured, respond with 'NO_ADDITIONAL_CLAIMS'.
Each new claim must be self-contained and decontextualized with:
- All relevant entities and background information
- Study conditions, populations, and timeframes
- Statistical significance where mentioned
- All context needed for independent understanding
- Clear, single statements (not paragraphs)
- Be a standalone, self-contained statement that does not reference or depend on any other claims, the original text, or any external context
Existing claims:
{claims}
Text: {text}
List only NEW claims, starting each with 'CLAIM:' (or respond with 'NO_ADDITIONAL_CLAIMS')
```

### `hyde.txt` — Prompt 3

```text
Consider the following question and answer options. Choose the correct response and explain your decision.
Question: {question}
Answer Options: {answer_options}
Answer:
```

### `claim_of_interest.txt` — Prompt 4

```text
Question: {question}
Main Claim: {claim}
Related Claims from Local Community:
{unique_contexts}
Please provide a comprehensive analysis of how the main claim relates to the question, considering the context from related claims.
```

### `layerwise_summary.txt` — Prompt 5

```text
You are tasked with enriching and contextualizing claims using related information. Your goal is to create a comprehensive summary that:
1. Preserves ALL important information from the original claims
2. Integrates relevant context from related claims
3. Makes implicit relationships explicit
4. Filters out redundant or irrelevant information
The following summaries provide relevant context. Each represents a claim that leads to or supports the above claims:
{context_summaries}
The claims to contextualize are:
{claims}
Produce a summary that:
- MUST preserve the complete meaning and all key details of the original claims
- Incorporate relevant context that helps understand or validate the claims
- Make implicit connections explicit (e.g., if context suggests a cause-effect relationship not directly stated)
- Filter out redundant or tangential information from the context
- Use clear, precise language
- Maintain factual accuracy without speculation
Focus on enriching the claims while ensuring NO important information is lost. When in doubt, include information rather than exclude it.
Summary:
```

### `triple_extract.txt` — Prompt 6

```text
The following will be several examples of claims, and their extraction into subject-predicate-object triples.
Extract only the single most important relationship from each claim. For research results, focus on the main finding. For factual claims, focus on the central relationship.
Claim: A correlation exists between histologic chorioamnionitis and the usage of antibiotics.
SUBJECT: histologic chorioamnionitis
PREDICATE: correlation
OBJECT: usage of antibiotics
Claim: Early cast-related complaints predicted the development of complex regional pain syndrome.
SUBJECT: early cast-related complaints
PREDICATE: predict
OBJECT: development of complex regional pain syndrome
Given the following claim, identify the single most important relationship.
List exactly one triple using "SUBJECT", "PREDICATE", and "OBJECT" on separate lines.
All fields must contain content from the claim.
Claim: {claim}
```

### `qa.txt` — Prompt 7

```text
Contexts: {context_claims}
Question: {question}
Answer Options: {answer_choices}
```

`qa_no_context.txt` (B0) = Prompt 7 without the first line.

### `answer_extract.txt` — Prompt 8

```text
You are an evaluation machine. Look at the following answer without considering the given explanation: [BEGIN PROVIDED ANSWER] {provided_answer} [END PROVIDED ANSWER] Looking at the answer, was the FINAL answer it gave {answer_choices}? Only give the final answer the answer explicitly returned in the provided answer text, do not do any additional reasoning. That is, at the very end of the answer text it should have explicitly mentioned that its final answer was one of the options {answer_choices}. Return that answer, and ignore all of the caveats the answer mentioned. Do not reason about the answer, simply return what the model explicitly put as its final answer. The answer should be in a json object, with only the letter corresponding to the answer under the key "answer", so if the answer as (A) the output should be {{"answer" : "a"}}
```
(`{{`/`}}` are literal braces under `str.format_map`.)

---

## AUTHORED prompts (deviation — not in paper)

### `rewrite_question.txt` (paper cites Ma et al., 2023 but gives no prompt)

```text
Rewrite the following biomedical question into a clear, self-contained search query for retrieving relevant medical literature. Keep all clinically relevant details (patient characteristics, findings, conditions) and key terms. Do not answer the question.
Question: {question}
Answer Options: {answer_options}
Rewritten query:
```

### `triple_repair.txt` (paper App. A.3 fallback 1, described but not given)

```text
The following output was supposed to contain exactly one triple extracted from the claim, but it is {problem}.
Claim: {claim}
Previous output:
{previous_output}
Return the corrected triple using "SUBJECT", "PREDICATE", and "OBJECT" on separate lines. All fields must be non-empty and contain content from the claim.
```
`problem` ∈ {`missing the SUBJECT field`, `missing the PREDICATE field`, `missing the OBJECT field`, `malformed`}.

### `entity_pair.txt` (fallback 2a)

```text
Identify the two most important entities in the following claim. List each on its own line starting with 'ENTITY:'.
Claim: {claim}
```

### `relation.txt` (fallback 2b)

```text
Describe the relationship between the two entities in the following claim in a short phrase (a few words). Respond with one line starting with 'RELATION:'.
Claim: {claim}
Entity 1: {entity1}
Entity 2: {entity2}
```
