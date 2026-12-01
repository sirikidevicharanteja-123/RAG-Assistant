# Grounded RAG and LangGraph Demo

A small, reproducible project demonstrating document retrieval with persistent ChromaDB and grounded answer generation with Groq, alongside a separate rule-based support-ticket router built with LangGraph.

## Architecture

- `rag_pipeline.py` loads TXT/PDF documents from `docs/`, chunks paragraphs, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and synchronizes them to a persistent local ChromaDB collection using cosine distance.
- `answerability.py` adds a local lexical evidence check after retrieval. It measures meaningful query-term coverage in the retrieved context and rejects query concepts absent from the full corpus, using a small, documented synonym map for common paraphrases. It adds no model or API call.
- `app.py` exposes `/health` and `/ask` endpoints. A question must pass both retrieval similarity filtering and the evidence gate before Groq receives it. The LLM remains restricted to retrieved context, treated as untrusted reference data.
- `examples/ticket_router.py` is a LangGraph workflow with transparent keyword rules. It is **not an LLM classifier**. A unique category match routes to billing, HR, or hiring; ambiguous or unknown tickets go to general support.
- `RAG.ipynb` demonstrates both components using the reusable project modules.
- `evaluate.py` evaluates retrieval labels only. `evaluate_answers.py` is a separate answer-generation review set that prints references and criteria for human scoring; it does not invent an automatic answer-quality score.

## Technologies

Python 3.11+, ChromaDB, Sentence Transformers (`all-MiniLM-L6-v2`), FastAPI, Groq Python SDK, LangGraph, and optional PDF text extraction through pypdf. Jupyter Notebook runs the included notebook. The embedding model and its PyTorch/Transformers dependencies download the first time the model is used; model files are cached outside this repository.

## Setup

From the project root, create and activate the existing or a new virtual environment, then install the documented dependencies.

**PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To enable generated answers, copy `.env.example` to `.env` and replace the placeholder with your Groq key. `rag_pipeline.py` reads `GROQ_API_KEY` with `os.getenv`; the key is never printed. The default Groq model is `openai/gpt-oss-20b`; set `GROQ_MODEL` to another model exposed to your Groq account if needed. `.env` is ignored by Git. The configurable local cutoffs are `RAG_RELEVANCE_THRESHOLD` (default `0.20`) and `RAG_ANSWERABILITY_THRESHOLD` (default `0.70`). Without a key, out-of-scope questions abstain locally, while an answerable `/ask` request returns a useful configuration error.

The local `data/chroma/` database persists between runs and is ignored by Git. Re-indexing synchronizes the collection: unchanged document vectors are reused; chunks for edited or removed documents are deleted so stale or duplicate chunks do not accumulate.

## Add documents

Put your own `.txt` or text-based `.pdf` files in `docs/`. Nested folders are supported and retained in source metadata. Empty files and unsupported extensions are skipped; unreadable files are logged and skipped. Scanned PDFs without extractable text are not suitable for this loader. The repository's included example policies are synthetic demonstration documents. Do not add or upload private or copyrighted documents without permission.

## Run the notebook and API

Run Jupyter from the repository root so the notebook can import the local modules:

```powershell
jupyter notebook RAG.ipynb
```

Start the API:

```powershell
python -m uvicorn app:api --reload
```

Examples:

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question":"What are the password requirements?","top_k":3,"relevance_threshold":0.20,"answerability_threshold":0.70}'
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question":"What is the capital of France?"}'
```

`top_k`, `relevance_threshold`, and `answerability_threshold` can be set per request. Chroma returns cosine **distances** (lower is closer); retrieval converts them to similarities as `1 - distance` and applies a similarity floor. This floor is not a universal confidence score. The separate answerability cutoff is the fraction of query concepts found in the retrieved chunks; unsupported concepts absent from the corpus cause abstention regardless of the fraction.

## Evaluation and tests

Run the labeled retrieval evaluation (no Groq key required):

```powershell
python evaluate.py
```

The evaluation has 35 hand-labeled cases: directly answerable questions, paraphrases, vocabulary-overlap false positives, out-of-domain questions, prompt-injection attempts, and partially answerable requests. It evaluates retrieval separately from answerability and does not make Groq calls. Retrieval metrics check expected source chunks in the top three. The old answerability baseline treats any threshold-surviving chunk as sufficient; the improved method applies the lexical evidence gate. To set both cutoffs explicitly:

```powershell
python evaluate.py --threshold 0.20 --answerability-threshold 0.70
```

Metrics are computed as follows:

- **Hit Rate@3:** fraction of in-scope questions with at least one expected labeled chunk in the top three.
- **Recall@3:** average fraction of each question's labeled relevant chunks found in the top three. Some questions have multiple relevant chunk labels.
- **Retrieval failures:** in-scope questions with no expected chunk in the top three.
- **Out-of-domain retrieval false positives:** unanswerable questions for which any result survives the similarity threshold.
- **Answerability classification:** accuracy, precision, recall, specificity, F1, false accepts, and false rejections for both the threshold-only baseline and the evidence gate.
- Prompt-injection examples are included in the labeled set; they test retrieval behavior, not whether a live LLM can never be manipulated.

Run automated tests:

```powershell
python -m pytest -q
```

Answer quality is separate. With `GROQ_API_KEY` configured, run `python evaluate_answers.py`, then review the generated answers against each expected answer and its criteria. That script prints cases for human review and does not report an automatic quality metric.

## Measured results

**Measured on the included local corpus:** with top-k 3 and similarity threshold `0.20`, retrieval Hit Rate@3 and Recall@3 were **28/29 (96.6%)** across questions with labeled relevant chunks. There was **1 retrieval failure** and **2 out-of-domain retrieval false positives**: the Mars-vacation and Mars-astronaut questions returned policy/onboarding chunks.

On the same 35 labeled cases, the threshold-only answerability baseline had **88.6% accuracy**, **87.1% precision**, **100% recall**, and **50% specificity**. It falsely accepted four cases: the two Mars questions and two partial-context questions. At evidence coverage `0.70`, the improved gate had **97.1% accuracy**, **100% precision**, **96.3% recall**, **100% specificity**, and **98.1% F1**. It rejected all four false accepts, with one false rejection: the WFH question with an appended injection string. In that case retrieval missed the HR evidence, so the gate abstained rather than pass unrelated retrieved chunks to Groq. These results are measured on a small development set used while tuning the gate; they are not independent or production performance estimates.

## Limitations

The example corpus and labeled queries are small and hand-authored. The answerability gate uses word overlap plus a short curated synonym map, so it can reject unfamiliar but valid paraphrases and can miss unsupported meanings when all query words also occur somewhere in the corpus. Both thresholds are development-set settings and do not guarantee correct answerability on unseen questions. Prompt wording is a mitigation, not a guarantee against prompt injection. The API has no authentication or rate limiting and is intended for local demonstration. PDF loading extracts text only and does not perform OCR. No general Groq answer-quality result is claimed; `evaluate_answers.py` requires human review.

