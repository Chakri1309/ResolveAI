# ResolveAI Architecture

ResolveAI is a retrieval-augmented customer support agent for the fictional home-appliance store **Haven Home**. It answers product, policy and warranty questions from uploaded documents with numbered citations, refuses when the documents do not contain evidence, looks up orders through a REST tool, and drafts support tickets that only a human reviewer can approve.

The codebase is deliberately small: one FastAPI application, one Streamlit client, a SQLite metadata store, a Chroma vector collection and a single-file evaluation harness.

## System overview

```mermaid
flowchart LR
    subgraph Client
        UI["Streamlit UI<br/>ui/streamlit_app.py"]
        APIClient["HTTP clients / Swagger"]
    end

    subgraph API["FastAPI · app/main.py"]
        Ask["POST /api/ask"]
        Chat["POST /api/chat"]
        Docs["/api/documents"]
        Orders["GET /api/orders/{id}"]
        Drafts["/api/tickets/drafts"]
        Tickets["/api/tickets"]
    end

    subgraph Core
        RAG["RAGService · app/rag.py"]
        Agent["AgentService · app/agent.py"]
        Engine["LLM engine · app/llm.py<br/>Gemini / HF / offline extractive"]
        Prompts["Prompt versions · app/prompts.py<br/>v1, v2, agent system prompt"]
        Guard["Citation & numeric guardrail<br/>finalize_generated"]
        Eval["Evaluation harness · app/evaluation.py"]
    end

    subgraph Storage
        Chroma[("ChromaDB<br/>resolveai_docs · cosine")]
        SQLite[("SQLite<br/>documents · ticket_drafts · tickets")]
        Files["data/documents/*.pdf<br/>data/orders.json"]
    end

    UI --> API
    APIClient --> API
    Ask --> RAG
    Chat --> Agent
    Docs --> RAG
    RAG --> Chroma
    RAG --> SQLite
    RAG --> Engine
    Engine --> Prompts
    RAG --> Guard
    Agent --> RAG
    Agent --> Guard
    Agent -->|"REST tool: get_order_status"| Orders
    Agent -->|"REST tool: create_ticket_draft"| Drafts
    Orders --> Files
    Drafts --> SQLite
    Tickets --> SQLite
    Drafts --> SQLite
    Eval --> RAG
```

## Request flows

### 1. Document ingestion

1. `POST /api/documents/upload` accepts a PDF, TXT or Markdown file (up to 15 MB by default).
2. `parse_document` extracts text per page. For PDFs it drops repeated boilerplate (page numbers, header/footer lines, the file name).
3. FAQ pages whose lines start with `Q:` are split into one chunk per question so each FAQ pair is retrievable on its own. Everything else is split with LangChain's `RecursiveCharacterTextSplitter` (1000 characters, 150 overlap).
4. Chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and written to the Chroma collection `resolveai_docs` (cosine space). Metadata stored per chunk: `doc_id`, `source`, `page`, `title`, `chunk_index`.
5. Document metadata is stored in SQLite. Uploading a file whose name already exists replaces the old document and its vectors.
6. On startup, if the document table is empty and `SEED_DOCUMENTS=true`, the six sample PDFs in `data/documents/` are ingested automatically.

### 2. Grounded question answering (`POST /api/ask` or `RAGService.answer`)

1. **Retrieve** the top `RETRIEVAL_K` (5) chunks by embedding similarity. Chunks scoring below `MIN_RELEVANCE` (0.28) are discarded. No contexts means an immediate refusal.
2. **Generate** a raw answer from the selected prompt version (`v1` or `v2`):
   - `gemini`: `ChatGoogleGenerativeAI` (default `gemini-2.5-flash`, temperature 0) using the versioned prompt in `app/prompts.py`.
   - `hf`: a local Hugging Face chat model (`Qwen/Qwen2.5-0.5B-Instruct` by default) used for offline prompt comparison.
   - `offline`: a deterministic extractive engine used when no API key is configured and when `LLM_PROVIDER=offline`.
3. **Validate** the raw answer with `finalize_generated`:
   - the answer must contain at least one valid citation index into the retrieved contexts;
   - every cited sentence must pass a lexical support check (at least 50% of its content tokens appear in the cited chunk);
   - every number in a cited sentence must appear in the cited chunk (`numeric_support`).
4. If validation fails, the answer is either replaced with an extracted grounded sentence from the best supporting context or replaced by the standard refusal. The response sets `fallback_used=true` so callers can see the guardrail acted.
5. The API returns the answer, refusal flag, numbered citations (source, page, chunk index, score, snippet), provider, prompt version and latency.

### 3. Agent chat (`POST /api/chat`)

`AgentService` exposes exactly two LangChain tools, both of which call the public REST API over HTTP using `API_BASE_URL`:

| Tool | HTTP call | Notes |
|---|---|---|
| `get_order_status(order_id)` | `GET /api/orders/{order_id}` | Returns the order record or a structured error (`order_not_found`, `order_api_unreachable`, ...). |
| `create_ticket_draft(subject, description, order_id?, priority?, customer_email?)` | `POST /api/tickets/drafts` | Creates a **draft** only. There is no tool for approval. |

With Gemini, the agent runs a bounded tool-calling loop (at most 5 model turns) with `AGENT_SYSTEM_PROMPT`. With the offline/HF providers, tool routing is deterministic: an `ORD-…` ID triggers an order lookup, explicit ticket/escalation phrasing triggers a draft, and anything else is answered by the RAG pipeline without tools.

Safety behaviour shared by all providers:

- An unknown order ID blocks draft creation, so the agent never drafts a ticket against a non-existent order.
- A draft is always returned with `status="pending_approval"` and the answer tells the customer it is awaiting human review.
- Draft answers go through the same citation/numeric guardrail. If a model-written draft reply is unsupported, the reply falls back to a grounded extractive sentence plus a deterministic draft summary.
- The order record is attached to the draft description (status, payment, carrier, tracking, expected delivery) so the human reviewer has full context.

### 4. Human approval workflow

```mermaid
stateDiagram-v2
    [*] --> pending_approval: agent or REST creates draft
    pending_approval --> approved: POST .../approve (reviewer)
    pending_approval --> rejected: POST .../reject (reviewer, reason?)
    approved --> approved: repeat approve → same ticket (idempotent)
    rejected --> rejected: repeat reject → unchanged
    approved --> [*]: reject returns 409
    rejected --> [*]: approve returns 409
```

- Drafts live in `ticket_drafts`; real tickets live in `tickets`. A row in `tickets` is only ever inserted inside `Database.approve_draft`.
- Approval runs in a `BEGIN IMMEDIATE` transaction: it checks the draft state, inserts the ticket, marks the draft `approved` and stores `ticket_id`. Repeating approval returns the original ticket instead of creating a second one.
- A rejected draft can never be approved, and an approved draft can never be rejected (HTTP 409).
- Approval is not exposed as an agent tool and cannot be triggered from `/api/chat`; it requires an explicit human action with a reviewer name.

## Data model

SQLite (`data/resolveai.db` by default):

| Table | Purpose | Key columns |
|---|---|---|
| `documents` | Uploaded/seed document registry | `id`, `filename` (unique), `title`, `file_type`, `pages`, `chunks`, `size_bytes`, `uploaded_at` |
| `ticket_drafts` | Proposed tickets awaiting or after review | `id`, `subject`, `description`, `order_id`, `priority`, `customer_email`, `status`, `created_at`, `reviewed_at`, `reviewed_by`, `rejection_reason`, `ticket_id` |
| `tickets` | Real tickets created by human approval | `id`, `draft_id` (unique), same ticket payload, `status='open'`, `created_at`, `approved_by` |

ChromaDB persists vectors and chunk metadata under `data/chroma/`. Order records are read-only sample data in `data/orders.json` (six orders, `ORD-1001` to `ORD-1006`).

## API surface

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service banner and docs link |
| GET | `/health` | Provider, embedding model, prompt version, document and chunk counts |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/documents/upload` | Upload and index a PDF, TXT or Markdown file (multipart `file`, optional `title`) |
| DELETE | `/api/documents/{doc_id}` | Delete a document and its vectors |
| POST | `/api/ask` | Cited RAG answer (`question`, optional `prompt_version`) |
| POST | `/api/chat` | Agent answer with order lookup and ticket drafting (`question`, optional `prompt_version`) |
| GET | `/api/orders/{order_id}` | Order lookup used by the `get_order_status` tool |
| POST | `/api/tickets/drafts` | Create a draft ticket directly |
| GET | `/api/tickets/drafts` | List drafts |
| GET | `/api/tickets/drafts/{draft_id}` | Get one draft |
| POST | `/api/tickets/drafts/{draft_id}/approve` | Human approval; creates and returns the ticket |
| POST | `/api/tickets/drafts/{draft_id}/reject` | Human rejection with optional reason |
| GET | `/api/tickets` | List real tickets |
| GET | `/api/tickets/{ticket_id}` | Get one ticket |

Interactive OpenAPI documentation is served at `/docs`.

## Providers and fallback design

| `LLM_PROVIDER` | Behaviour |
|---|---|
| `auto` (default) | Uses Gemini when `GEMINI_API_KEY` is set, otherwise the offline extractive engine. |
| `gemini` | Requires `GEMINI_API_KEY`; raises on startup if missing. |
| `hf` | Runs a local Hugging Face chat model; intended for reproducible prompt comparisons without an API key. |
| `offline` | Deterministic extractive engine. Forces `auto` behaviour to stay key-free. |

The offline engine is intentionally conservative: it parses FAQ chunks as `Q:` units, filters out contexts about the other product when a product is named, ranks sentences by lexical overlap with the question, and refuses unless every content token of the question appears in the retrieved context. It reads no prompt text, which is why its v1 and v2 evaluation results are identical; it is a guardrail and fallback, not a stand-in for an LLM.

## Evaluation design

`scripts/run_eval.py` runs the agent's RAG path directly (`engine.generate` → `finalize_generated`) on the 45-question dataset in `data/eval/questions.json`:

- 34 answerable questions across product manuals, warranty and policy categories, each with expected source files and required fact groups (keywords or accepted alternatives).
- 11 unanswerable questions (pricing, ozone, Wi-Fi, unsupported payment methods, etc.) that must be refused.

The harness records both the **raw model output** (before guardrails) and the **final system answer** so a prompt change can be judged on model behaviour and on end-to-end safety separately. Metrics include retrieval hit rate/MRR/recall, answer rate, correct refusal rate, full-correct rate, keyword recall, faithfulness, citation coverage, hallucination counts, guardrail fallback rate and latency percentiles. Results are written to `data/eval/results/{provider}_{prompt}.json`, merged into `comparison.json`, and rendered to `docs/EVALUATION.md`. See that report for definitions and current numbers.

## Trade-offs and limitations

- **Lexical faithfulness**: support is checked with content-token overlap and number matching rather than an NLI model. It is deterministic, fast and dependency-free, but a correct paraphrase with new vocabulary may be rejected and fall back.
- **Read-only mock orders**: orders come from a JSON file; there is no authentication or order-mutation API.
- **Single-process SQLite + Chroma**: appropriate for a demo and local use. A production deployment would add authentication, per-tenant collections, background ingestion and a transactional ticket system.
- **Model-dependent tool loop**: Gemini performs genuine tool selection; offline and HF providers use deterministic regex routing. Both call the same REST tools.
- **Offline evaluation ceiling**: the 45-question set was written from the six sample PDFs and the offline engine requires full token coverage, so offline scores are near-perfect by construction. Realistic prompt sensitivity shows up in the HF/Gemini raw diagnostics and final metrics.

## Repository layout

```text
app/
  main.py        FastAPI routes, lifespan, service wiring
  rag.py         parsing, chunking, Chroma retrieval, answer pipeline
  llm.py         offline / Gemini / HF engines, citations, guardrails
  agent.py       REST tools, agent loops, draft handling
  evaluation.py  metrics, raw/final diagnostics, markdown report
  prompts.py     prompt v1, prompt v2, agent system prompt
  db.py          SQLite schema and ticket state transitions
  schemas.py     Pydantic request/response models
  config.py      environment-driven settings
ui/
  streamlit_app.py  Chat, Documents, Tickets, Evaluation pages
scripts/
  run_eval.py    prompt comparison CLI
  generate_sample_docs.py  sample PDF generator (ReportLab)
data/
  documents/     six seed PDFs
  orders.json    mock orders
  eval/          questions and saved results
docs/
  ARCHITECTURE.md, EVALUATION.md, screenshots/
tests/           pytest suite (unit + live-server integration)
```
