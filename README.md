# secdocs-rag

Question answering over the **OWASP Cheat Sheet Series** (137 security documents) using retrieval-augmented generation (RAG), with a **measured** comparison of keyword, semantic and hybrid retrieval, and checks on whether answers are grounded, cited and willing to say "I don't know".

Runs fully locally with [Ollama](https://ollama.com) (free), or against any OpenAI-compatible API by changing one setting.

```
$ secdocs ask "What work factor should I use for bcrypt, and is there a limit on password length?"
For bcrypt, the work factor should be as large as verification server performance
will allow, with a minimum of 10 [2]. Most implementations have a maximum input
length of 72 bytes, so you should enforce a maximum password length of 72 bytes
(or less if the bcrypt implementation in use has smaller limits) [1].

Sources:
 *[1] Password Storage Cheat Sheet > Password Hashing Algorithms > bcrypt > Input Limits of bcrypt
 *[2] Password Storage Cheat Sheet > Password Hashing Algorithms > bcrypt
```
*(Answer text from the evaluation run with `qwen2.5:7b-instruct`; source headers illustrative.)*

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Retriever}
    subgraph Index["Index (built once)"]
        D[OWASP cheat sheets] --> C[Heading-aware chunking]
        C --> B[BM25 inverted index]
        C --> E[Embeddings]
    end
    B --> R
    E --> R
    R -->|top-k chunks| P[Prompt with numbered sources]
    P --> L[LLM]
    L --> A[Answer + citations or refusal]
```

1. **Chunking** splits each document at its markdown headings and keeps the heading path ("Password Storage > Password Hashing Algorithms > bcrypt") with every chunk. Code blocks are never cut in half.
2. **Retrieval**, three options:
   - **BM25**: keyword scoring, implemented from scratch in `retrieval.py`, with Snowball stemming so "storing", "stored" and "store" match.
   - **Dense**: cosine similarity between embeddings (`nomic-embed-text` by default).
   - **Hybrid** (default): both, merged with Reciprocal Rank Fusion.
3. **Generation**: the LLM gets the top-k chunks as numbered sources and must cite them (`[1]`). If the sources don't contain the answer, it must reply with a fixed refusal sentence.
4. **Evaluation**: 50 answerable questions with known source documents and 8 out-of-scope questions, scored for retrieval quality and answer behaviour.

## Results

**Evaluation set:** 50 answerable questions, each labelled with the cheat sheet(s) that answer it, plus 8 out-of-scope questions (Microsoft revenue, ibuprofen dosage, the World Cup…). The answerable questions fall into three groups:

| Group | Questions | What it tests |
|---|---|---|
| Exact wording | 36 (q01–q40 minus the four below) | Question uses the document's own technical term ("bcrypt", "HSTS", "cryptoperiod") |
| Partly paraphrased | 4 (q05, q11, q13, q17) | Topic is clear but the key term is missing ("iframe" without "clickjacking") |
| Fully paraphrased | 10 (q41–q50) | Problem described in everyday words, as a real user would ("people put code into their profile bio that runs in other visitors' browsers" = stored XSS) |

One question is worth 2 percentage points, so **differences under about 4 points are within noise**.

### Retrieval (document level)

| Retriever | Chunk size (words) | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| BM25 | 100 | 0.76 | 0.90 | 0.94 | **1.00** | 0.839 |
| BM25 | 300 | 0.74 | 0.88 | 0.92 | **1.00** | 0.824 |
| BM25 | 600 | 0.72 | 0.88 | 0.94 | **1.00** | 0.815 |
| Dense | 100 | 0.78 | 0.92 | 0.94 | 0.96 | 0.847 |
| Dense | 300 | 0.78 | 0.94 | 0.94 | 0.96 | 0.863 |
| Dense | 600 | 0.80 | 0.94 | 0.94 | 0.96 | 0.873 |
| **Hybrid** | 100 | 0.82 | 0.92 | 0.96 | 0.98 | 0.880 |
| **Hybrid** | 300 | 0.84 | **0.96** | 0.96 | 0.98 | 0.897 |
| **Hybrid** | 600 | **0.86** | **0.96** | 0.96 | 0.98 | **0.907** |

*hit@k: share of questions where a correct document is among the top k distinct documents. MRR@10: mean of 1/rank of the first correct document.*

**By question group** (chunk size 300, MRR@10, with hit@5 for the fully paraphrased group):

| Retriever | Exact wording (36) | Partly paraphrased (4) | Fully paraphrased (10): hit@5 / MRR |
|---|---|---|---|
| BM25 | 0.954 | 0.461 | 0.70 / 0.503 |
| Dense | 0.944 | 0.750 | 0.70 / 0.613 |
| Hybrid | **0.968** | **0.750** | **0.80 / 0.700** |

**Findings:**
- **Hybrid is the best retriever at every chunk size** (MRR 0.88 to 0.91, against 0.82 to 0.84 for BM25 and 0.85 to 0.87 for dense). Each method covers the other's failures, and Reciprocal Rank Fusion combines them without needing to put BM25 scores and cosine similarities on the same scale.
- **Keyword search is near-perfect when the words match and weak when they don't.** On exact-wording questions BM25 has MRR 0.95; on partly paraphrased ones it drops to 0.46. Dense retrieval is clearly better there (0.75), which is exactly the gap it is meant to close.
- **The two methods fail differently.** BM25 ranks the right document lower on paraphrases but always finds it somewhere in the top 10 (hit@10 = 1.00 at every chunk size). Dense retrieval ranks well when it finds the document but misses two paraphrased questions completely (q45 stored XSS, q48 SSRF). Hybrid inherits the good ranks of dense and most of the coverage of BM25.
- **Chunk size matters little, but the trend goes in opposite directions.** From 100 to 600 words, dense and hybrid MRR rise by about 3 points while BM25 falls by about 2. Both changes are within noise (one or two questions). A plausible reason: longer chunks give the embedding more context, while for BM25 a longer chunk dilutes the query terms (length normalisation). OWASP sections are short , so heading-based splitting already produces small chunks and the size limit only affects long sections. 300 words is used for the answer evaluation: it sits within noise of the best setting and keeps the prompt shorter.
- **Hardest questions are the fully paraphrased ones**, and all four are about attack types the question never names: q48 (a backend fetching customer links and leaking cloud credentials, i.e. SSRF) is missed by hybrid entirely; q45 (stored XSS) ranks 6th, q46 (CSRF) 3rd and q42 (guessing order numbers, i.e. IDOR) 2nd. Unrelated cheat sheets that share surface words ("cloud", "credentials", "token", "forms") outrank the right one.

### Answers (hybrid retrieval, chunk size 300, k = 5, `qwen2.5:7b-instruct`)

| Metric | Value | Meaning |
|---|---|---|
| Abstention on out-of-scope questions | **8 / 8 (100%)** | Refused every question the documents can't answer |
| False refusals on answerable questions | **0 / 50 (0%)** | Never refused a question the documents can answer |
| Citation validity | 100% | No citation pointed to a source that doesn't exist |
| Answers with a citation | 100% | Every non-refusal cited at least one source |
| Gold citation rate | 90% (45 / 50) | The answer cited a chunk from a correct cheat sheet |
| Faithfulness (LLM judge) | 90% (45 / 50) | Judge found every claim supported by the sources |
| Median generation time | 3.6 s | Local RTX 4060 Laptop GPU; the first request also loads the model |

**What the error analysis showed**:
- **The judge is not ground truth, and it errs in both directions.**
  - *Too strict:* it rejected q47 (inactivity timeout of 2 to 5 minutes for high-value apps, 15 to 30 for low-risk ones), which matches the Session Management cheat sheet exactly, giving the irrelevant reason that "absolute timeout" isn't mentioned. It also rejected q03 (SHA-256 is too fast for password storage), a correct and supported answer. q05 (clickjacking) is a borderline case: the advice is right and the right cheat sheet is cited, but only once at the end of a long answer with example headers, so the judge's complaint is partly fair.
  - *Too lenient:* it accepted q48 and q46, which are wrong answers. For q48 (SSRF) retrieval returned nothing relevant, so the model stitched together advice from four unrelated cheat sheets (cross-origin headers, OIDC tokens, dependency patching). For q46 (CSRF) it recommended restricting where forms submit instead of CSRF tokens. Both are "faithful" to the retrieved text, which is exactly why faithfulness alone is not enough.
- **Retrieval errors flow into generation.** Every wrong answer comes from a fully paraphrased question where the right cheat sheet was missing from, or low in, the top 5 (q42, q45, q46, q48). With the wrong context the model does not refuse; it answers from whatever it got. For q42 it took advice about unpredictable URL tokens from the XS-Leaks cheat sheet (where it defends against cache probing) and presented it as protection against guessing order numbers, which needs access control checks.
- **Some "misses" are label problems.** q13 (what a password reset page should say) is answered correctly with the standard "If that email address is in our database..." wording, but cited from the Authentication cheat sheet, which contains the same advice, rather than the gold Forgot Password cheat sheet. The relevance labels are slightly too narrow.
- **Good refusal behaviour, honest limits.** The model refused all 8 out-of-scope questions and none of the answerable ones, but it does not refuse when the retrieved context is relevant-looking yet wrong (q48). Detecting weak retrieval (for example a score threshold before generation) would be the next safeguard.

## Quick start

### 1. Install

```bash
git clone https://github.com/D4V1TT/secdocs-rag.git
cd secdocs-rag
uv sync                     # or: python -m venv .venv && pip install -e . pytest
```

### 2. Get the models (local, free)

Install [Ollama](https://ollama.com/download), then:

```bash
ollama pull nomic-embed-text        # embeddings, ~270 MB
ollama pull qwen2.5:7b-instruct     # answers, ~4.7 GB, fits an 8 GB GPU
```

Settings are read from `SECDOCS_*` environment variables . To use an API instead of Ollama, set `SECDOCS_LLM_PROVIDER=openai` with your key and model.

### 3. Build the index and ask

```bash
uv run secdocs-rag download                 # pinned OWASP commit, 137 cheat sheets
uv run secdocs-rag index --chunk-size 300   # chunks + embeddings, takes a few minutes
uv run secdocs-rag ask "How do I prevent clickjacking?"
```

### 4. Reproduce the evaluation

```bash
uv run secdocs-rag eval-retrieval --out-dir reports           # 3 retrievers x 3 chunk sizes
uv run secdocs-rag eval-answers --judge --out-dir reports     # answer metrics
```

Each run writes a summary CSV and one JSONL file per configuration with the top 5 documents and scores for every question.

### 5. Run the API

```bash
uv run uvicorn secdocs_rag.api:app --port 8000
# open http://localhost:8000/docs, or:
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What does HSTS do?"}'
```

With Docker (Ollama running on the host, index already built in `data/`):

```bash
docker build -t secdocs-rag .
docker run -p 8000:8000 -v "$(pwd)/data:/app/data" secdocs-rag
```

### 6. Tests

```bash
uv run pytest          # offline, using fake embedding and LLM clients
```

## Project structure

```
src/secdocs_rag/
├── config.py       settings from SECDOCS_* environment variables
├── corpus.py       download (pinned commit) and clean the cheat sheets
├── chunking.py     heading-aware chunking with overlap
├── embeddings.py   Ollama / OpenAI-compatible embedding clients
├── retrieval.py    BM25 with stemming (from scratch), dense, hybrid (RRF)
├── index.py        save/load chunks + embeddings
├── llm.py          Ollama / OpenAI-compatible chat clients
├── generation.py   prompt, citations, refusal detection
├── pipeline.py     retrieve -> generate, with timings
├── evaluation.py   retrieval and answer metrics, LLM-as-judge
├── api.py          FastAPI service
└── cli.py          `secdocs` command
data/eval/questions.jsonl     evaluation set (58 questions)
reports/                      evaluation outputs (CSV summaries + per-question JSONL)
```

## Design decisions

- **Plain HTTP clients instead of LangChain or vendor SDKs.** Every request is visible in a few lines of code, and switching providers is a config change.
- **NumPy instead of a vector database.** About 3,000 chunks fit in memory, and search is one matrix multiplication (milliseconds). A vector database (FAISS, Qdrant, pgvector) becomes worth it at hundreds of thousands of chunks.
- **BM25 index rebuilt at startup, embeddings cached on disk.** Building the BM25 statistics takes about 0.2 s; computing embeddings takes minutes of model calls.
- **Pinned corpus commit.** OWASP updates the cheat sheets often; evaluation numbers are only comparable on the same text.
- **Document-level relevance labels.** One set of labels stays valid across all chunk sizes, because chunk IDs change with chunk size and document IDs don't.
- **Fixed refusal sentence.** It makes "I don't know" measurable automatically.
- **Temperature 0.** Answers are (nearly) deterministic, so changes in the metrics come from code changes, not sampling luck.
- **Sources are treated as data, not instructions.** The system prompt tells the model to ignore instructions inside retrieved text, a basic defence against indirect prompt injection . It is one layer of defence, not a guarantee.

## Limitations

- **Evaluation set bias:** 36 of 50 questions use the documents' exact terms, which favours BM25. Real users more often describe problems without the technical term, so per-group results are reported.
- **Small evaluation set:** 50 answerable questions, so differences under about 4 points are noise. Each configuration was run once.
- **Document-level relevance:** a hit means the right cheat sheet was retrieved, not necessarily the paragraph with the answer, so retrieval quality is somewhat overstated, and the labels can be too narrow when two cheat sheets cover the same advice (q13). Passage-level labels (an evidence quote per question) would be the next step.
- **LLM-as-judge is imperfect:** it makes mistakes in both directions (see the error analysis) and only checks grounding, not completeness.
- **Citation checks are structural:** the code verifies that cited sources exist, not that they support the sentence that cites them.

## Data and licence

The corpus is the [OWASP Cheat Sheet Series](https://github.com/OWASP/CheatSheetSeries), pinned to commit `ca7f2af5e2f963ac97abc9d3f41b140c2f3f2f07`. The cheat sheets are © OWASP contributors and licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They are downloaded at runtime and are not redistributed in this repository;
