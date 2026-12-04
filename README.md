# Student Academic Intelligence System

This project answers numerical advising questions using five CSV tables and five written policies. For example, it can check whether a readerâ€™s attendance calculation credited late labs correctly, or count students in a batch who meet the red-alert criteria. Python computes the figures. A local question router or an optional Groq tool-calling agent selects the calculation.

## Try one question

From the repository root, run this with Python 3.10 or later. The default CLI uses only the standard library.

```sh
python advising.py ask "Does student STU0498 meet the 75% minimum attendance requirement?"
```

The [attendance policy](Policy%20Documents/attendance_policy.md) gives labs a weight of 1.5 and late attendance half credit. The example has 20.5 weighted credits across 26 weighted sessions. That gives **78.8462%**, above the 75% threshold.

| Output field | Example | Meaning here |
|---|---:|---|
| `answerable` | 1 | The records and policy support the calculation |
| `lookup_value` | 78.8462 | Weighted attendance percentage |
| `rule_value` | 75 | Minimum required percentage |
| `final_answer` | 1 | Meets the requirement |

The meaning of the three numeric fields depends on the question. A direct lookup repeats the value in the final field. A comparison returns the measured value, the threshold, and the outcome.

## Run the notebook

Create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run:

```sh
python -m pip install -r requirements.txt
python -m notebook starter_notebook.ipynb
```

Run the cells in order. They load the data, answer the attendance example, evaluate the training queries, and produce a new prediction file. The other notebook, `NOTEBOOK.ipynb`, is the original empty scratchpad.

## Data and workflow

The [dataset description](Dataset/metadata.md) documents the keys and source columns. The snapshot includes 800 students, 20 courses, 30 mentors, 14,072 assessments, and 18,000 attendance records. The repository supplies the data and policies. Their original collection and redistribution terms are undocumented.

1. `academics.py` joins each student to their enrolled course, assessments, and attendance. Grades use pooled points for each component. A missing component contributes zero. Scores already include late deductions.
2. `policy_search.py` retrieves Markdown sections using BM25. The default router in `advising_tools.py` recognizes supported question types and calls the corresponding calculation. Retrieved sections provide context and references. Changes to written formulas also require updating the code and tests.
3. The tools cover student metrics, course and cohort summaries, threshold comparisons, progress, and alert priority. Pacing uses the policy reference date of **January 15, 2025**. The benchmark expresses required component scores on a 0â€“100 scale, so a capped result of 100 can represent an unattainable target.
4. `advising.py` returns four numeric fields and policy references for an individual answer. Batch runs keep the competition CSV schema.

## Optional hosted routing and semantic search

Install `requirements-hosted.txt` to enable either option. The default notebook and CLI need no account. Configure provider keys through environment variables or attached Kaggle secrets.

| Option | Configuration | Behavior |
|---|---|---|
| `--hosted` | `GROQ_API_KEY` or `GROQ_API_KEY_1`; optional `LLM_MODEL` | Groq selects policy retrieval and calculation tools within four model turns. Python returns the numeric result. |
| `--semantic` | `GOOGLE_API_KEY`; optional `EMBED_MODEL` | Gemini embeds policy sections and search text. An in-memory FAISS index ranks normalized vectors. |

The two options can run together. Defaults are `openai/gpt-oss-120b` for Groq and `gemini-embedding-001` for Google. Model access depends on the provider account. Hosted mode sends question text and retrieved policies to Groq. Semantic mode sends policy text and retrieval queries to Google. Known roster names and record IDs are masked before question text leaves the local calculation path. Other free text can still be sent. [Groq tool-calling documentation](https://console.groq.com/docs/tool-use/local-tool-calling) Â· [Gemini embeddings documentation](https://ai.google.dev/gemini-api/docs/embeddings)

## Evaluation and predictions

```sh
python -m unittest -v
python advising.py evaluate
python advising.py predict
```

On the **100 labeled development queries**, the offline router completed 100, including 14 out-of-scope answers. Every row matched all four reference fields within **0.011**. RMSE over all 400 numeric fields was **0.00153136**. The router was developed against these question families. This measures development-set fit. Generalization to new phrasing and live provider accuracy remain unmeasured.

The bundled test file has 50 queries and no labels. The offline run produced 50 predictions, including 11 out-of-scope answers. Each run writes to a new directory under `runs/`. A completed prediction run produces `submission.csv`. Failed requests appear in `report.json` with their query IDs. An incomplete run writes only successful rows to `predictions.csv` and returns a nonzero exit code. Known requests for unavailable data receive the benchmark sentinel `(0, -1, -1, -1)`. Unrecognized requests produce an error for review.

Three submission files predate this implementation. [Primary submission](submission.csv) · [First checkpoint](submission_1.csv) · [Second checkpoint](submission_2.csv). No verified leaderboard score accompanies them. More varied, independently labeled questions would help assess the router beyond these templates.

Maintained by [Chanikya L](https://github.com/chanu08). The original README identifies MIT as the source-code license. The repository contains no standalone license file.
