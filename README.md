# ResolveAI

ResolveAI is a portfolio-grade RAG customer support agent built for **Haven Home**, a fictional home-appliance store. It answers product and policy questions from uploaded PDF documents with source citations, refuses when the documents do not support an answer, looks up mock orders through REST tools, and drafts support tickets that only become real tickets after explicit human approval.

The app ships with a lightweight built-in web UI served by FastAPI.

![ResolveAI chat](docs/screenshots/chat.png)

## What it demonstrates

- **Grounded RAG**: product manuals, FAQs, and policy PDFs are chunked, embedded with `sentence-transformers/all-MiniLM-L6-v2`, and retrieved from ChromaDB.
- **Citations and refusal**: answers include source citations; unsupported questions return a clear refusal instead of a guess.
- **Agent tool use over REST**: the agent can look up an order and create a ticket draft by calling FastAPI endpoints as tools.
- **Human-in-the-loop safety**: ticket drafts are stored separately from tickets. A person must approve a draft before a real ticket is created; approval is never exposed as an agent tool.
- **Evaluation harness**: 45-question suite (34 answerable, 11 unanswerable) measures retrieval, answer quality, refusal accuracy, citation faithfulness, hallucinations, and latency, with prompt v1/v2 comparison.
- **Local-first demo**: runs without a paid API key using the built-in offline extractive engine; Gemini and local Hugging Face models are optional.

## Demo screenshots

| Chat with citations | Order lookup / draft flow |
|---|---|
| ![Chat](docs/screenshots/chat-order.png) | ![Tickets](docs/screenshots/tickets.png) |

| Documents | Evaluation |
|---|---|
| ![Documents](docs/screenshots/documents.png) | ![Evaluation](docs/screenshots/evaluation.png) |

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Web UI]
    UI --> API[FastAPI]
    API --> AGENT[Agent]
    AGENT --> RAG[RAG Service]
    AGENT --> TOOLS[REST Tools]
    RAG --> CHROMA[(ChromaDB)]
    RAG --> DOCS[PDF / TXT / MD]
    RAG --> LLM[Answer Engine]
    TOOLS --> ORDERS[GET /orders/:id]
    TOOLS --> DRAFTS[POST /tickets/drafts]
    ORDERS --> DB[(SQLite)]
    DRAFTS --> DB
    APPROVE[Human Approve] --> TICKETS[POST /tickets/drafts/:id/approve]
    TICKETS --> DB
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

Install the CPU PyTorch build first (keeps the install small and avoids CUDA wheels), then the project requirements:

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

The default `LLM_PROVIDER=auto` uses Gemini when `GEMINI_API_KEY` is set, otherwise falls back to the offline extractive engine.

### 4. Run

Windows:

```powershell
./scripts/start.ps1
```

macOS/Linux:

```bash
./scripts/start.sh
```

Or run manually:

```bash
uvicorn app.main:app --reload --port 8000
```

- App/UI: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs

### Docker

```bash
docker compose up --build
```

Docker uses the same code with a CPU PyTorch install. Persistent state is stored in the `resolveai_state` volume (`/state` for ChromaDB and SQLite).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto`, `gemini`, `hf`, or `offline` |
| `GEMINI_API_KEY` | empty | Enables Gemini generation |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model name |
| `HF_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Local Hugging Face model for optional experiments |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHROMA_DIR` | `data/chroma` | Chroma persistence directory |
| `SQLITE_PATH` | `data/resolveai.db` | SQLite database path |
| `DOCUMENTS_DIR` | `data/documents` | Seed/upload document directory |
| `RETRIEVAL_K` | `5` | Top-k retrieval |
| `MIN_RELEVANCE` | `0.2` | Minimum retrieval score |
| `PROMPT_VERSION` | `v2` | Default prompt (`v1` or `v2`) |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |
| `SEED_DOCUMENTS` | `true` | Seed sample Haven Home PDFs on startup |

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health/config summary |
| `GET` | `/documents` | List indexed documents |
| `POST` | `/documents` | Upload and index a PDF/TXT/MD document |
| `DELETE` | `/documents/{doc_id}` | Delete a document and its vectors |
| `POST` | `/chat` | Answer a question (RAG or agent mode) |
| `GET` | `/orders/{order_id}` | Mock order lookup (agent tool backend) |
| `POST` | `/tickets/drafts` | Create a ticket draft (agent tool backend) |
| `GET` | `/tickets/drafts` | List ticket drafts |
| `POST` | `/tickets/drafts/{draft_id}/approve` | Human approval; creates a real ticket |
| `POST` | `/tickets/drafts/{draft_id}/reject` | Human rejection; no ticket created |
| `GET` | `/tickets` | List approved tickets |
| `GET` | `/evaluations/latest` | Latest evaluation comparison JSON |

## Agent tools and human approval

The agent has two tools, both backed by REST APIs:

- `get_order_status(order_id)` -> `GET /orders/{order_id}`
- `create_ticket_draft(...)` -> `POST /tickets/drafts`

The agent **cannot** approve tickets. Approval is a separate human action in the UI or via `POST /tickets/drafts/{draft_id}/approve`. Approved drafts create a row in the `tickets` table; rejected drafts never create tickets. Draft approval is idempotent and conflicting review actions return HTTP 409.

## Evaluation

The evaluation suite lives in `data/eval/questions.json` (45 questions: 34 answerable, 11 unanswerable). It runs the same questions through prompt v1 and v2 and reports retrieval hit rate/MRR/recall, answer rate, correct refusals, full correctness, citation faithfulness, hallucination rate, fallback usage, and latency.

Run:

```bash
python scripts/run_eval.py --providers offline --prompts v1 v2
```

Optional local HF comparison:

```bash
python scripts/run_eval.py --providers hf --prompts v1 v2
```

Gemini (requires `GEMINI_API_KEY`):

```bash
python scripts/run_eval.py --providers gemini --prompts v1 v2
```

Reports are written to `data/eval/results/` and [docs/EVALUATION.md](docs/EVALUATION.md).

### Latest measured results

| Engine | Prompt | Hit@k | MRR | Answer rate | Correct refusals | Fully correct | Faithfulness | Hallucinations | p50 latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| offline extractive | v1 | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 25 ms |
| offline extractive | v2 | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 24 ms |
| hf:Qwen/Qwen2.5-0.5B-Instruct | v1 | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 7747 ms |
| hf:Qwen/Qwen2.5-0.5B-Instruct | v2 | 100.0% | 1.000 | 91.2% | 100.0% | 91.2% | 100.0% | 0 | 8706 ms |

**Important caveats (documented honestly):**

- The offline engine is deterministic and extractive by design, so offline v1/v2 produce identical final numbers. It is included as a no-key, reproducible baseline and CI-safe demo mode.
- The HF run uses a very small local model (`Qwen2.5-0.5B-Instruct`) on CPU. Its raw answers were mostly uncited/unsupported (raw citation adherence 2.2% for v1, 0.0% for v2), so the final guardrail fell back to grounded extraction; this is why final hallucinations are 0 despite weak raw model behavior.
- Gemini integration is implemented (`LLM_PROVIDER=gemini`, `GEMINI_API_KEY`) but was not benchmarked in this environment because no Gemini key was available.

## Project structure

```text
app/            FastAPI app, RAG, agent, DB, evaluation, prompts
ui/             Built-in web UI (served by FastAPI)
data/documents/ Haven Home sample PDFs
data/eval/      45-question evaluation dataset and saved results
scripts/        doc generation, evaluation runner, start scripts
tests/          pytest suite
docs/           architecture, evaluation report, screenshots
```

## Testing

```bash
python -m pytest -q
```

Current suite: **107 passing tests**.

GitHub Actions CI (`.github/workflows/ci.yml`) installs CPU PyTorch + requirements and runs the same pytest suite on Python 3.12.

## Limitations

- Mock orders/tickets are SQLite-backed demo data, not a real OMS/ticketing integration.
- Gemini path is implemented but not live-benchmarked in this environment.
- The offline engine is extractive; it is safe and reproducible, but not a substitute for a strong hosted LLM.
- Retrieval is tuned for the included small document set; larger corpora would need stronger chunking/indexing and reranking.

## License

MIT. See [LICENSE](LICENSE).
