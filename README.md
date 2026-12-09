# Knowledge Base AI Assistant

A code-first IT helpdesk assistant developed as a proof of concept for a hiring assignment. It answers questions about fictional company IT procedures and current public GitHub service status, provides sources for its answers, and declines to answer when verification fails.

**Start here:** [Architecture and design](docs/design.md) explains the proposed solution, the reasons behind its design, and how it could be extended for use in a bank. The prototype supports that proposal.

## Quick start

Requirements: Python 3.11 and [Ollama](https://docs.ollama.com/windows) running locally at `127.0.0.1:11434`.

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull llama3.2:3b
python -m helpdesk.index
python -m helpdesk.assistant
```

The repository includes the source documents and chunk manifest. The first index build downloads the MiniLM embedding files if needed and creates a local ChromaDB database. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of `python`.

Example questions (restart the assistant for each):

- What VPN gateway should I enter in Grove Connect?
- What is the current status of GitHub Actions?
- How do I contact IT, and is GitHub currently down?
- What is the company's annual revenue? (Outside scope.)

## Architecture

```mermaid
flowchart TD
    MD[Markdown documents] --> CH[Section chunks]
    CH --> DB[MiniLM embeddings in ChromaDB]
    Q[Question] --> R[Qwen3 routing]
    R -->|Internal or both| DB
    R -->|External or both| GH[GitHub Status API]
    R -->|Out of scope| STOP[Abstain]
    DB --> E[Validated evidence]
    GH --> E
    E --> A[Qwen3 structured claims]
    A --> C[Citation validation]
    C --> J[Llama groundedness check]
    J -->|All claims pass| OUT[Answer with sources]
    C -->|Invalid citations| STOP
    J -->|Unsupported claim or error| STOP
```

| Component | Implementation |
| --- | --- |
| Document ingestion | LangChain Markdown syntax splitter, with original source lines preserved |
| Retrieval | MiniLM embeddings and persistent ChromaDB storage; top three matches |
| Routing | Qwen3 8B identifies required sources; Python decides the route |
| External data | HTTPX, fixed read-only GitHub Status endpoint |
| Answer generation | Qwen3 8B returns claims with evidence IDs |
| Verification | Python validates citations; Llama 3.2 3B checks each claim against its cited evidence |

Both LLMs run locally through Ollama. Model defaults are defined in [`helpdesk/llm.py`](helpdesk/llm.py). `HELPDESK_MODEL` overrides the router and answer model (and the judge default); `HELPDESK_JUDGE_MODEL` overrides the judge explicitly.

## Update the knowledge base

Edit the Markdown files in `knowledge_base/`. Each section becomes a chunk, and its title and text must fit MiniLM's 256-token limit. Split oversized sections at meaningful headings.

Preview changes in a separate database:

```powershell
python -m helpdesk.chunk
$previewDb = Join-Path ([IO.Path]::GetTempPath()) ('helpdesk-preview-' + [guid]::NewGuid())
python -m helpdesk.index --json-path data/knowledge_base_chunks.auto.json --db-path $previewDb
python -m helpdesk.retrieve --db-path $previewDb
```

After reviewing, update the active index:

```powershell
python -m helpdesk.chunk --output data/knowledge_base_chunks.json
python -m helpdesk.index
```

Indexing updates current records and deletes absent ones. An empty manifest clears the selected collection. Run only one indexer per collection at a time; if interrupted, rerun with the same manifest. Keep the original Markdown available for citation checks.

## Tests and evaluation

```powershell
python -m unittest -v
python -m evaluations.evaluate_routing
```

Use `python -m helpdesk.retrieve` to inspect retrieval results independently.

The regression tests cover ingestion, routing, external API failures, citations and abstention. The routing evaluator checks the current router on 24 original cases. The [evaluation guide](evaluations/README.md) contains the detailed comparisons, historical results and groundedness evaluation instructions.

## Security and limitations

Inference runs locally. The GitHub request sends no user questions, internal content or credentials; its endpoint is fixed, with redirects disabled, a five-second network timeout and a one-megabyte response limit.

This is a single-user prototype with five fictional documents, not a production service. Retrieval, routing and the groundedness judge can make mistakes. Authentication, document-level permissions, production monitoring and larger-scale evaluation are proposed in the [design document](docs/design.md), not implemented.

## Repository layout

```text
helpdesk/          Application modules
knowledge_base/    Source Markdown documents
data/              Chunk manifest; ignored local database
tests/             Regression tests
evaluations/       Evaluation scripts, datasets and results
  results/         Historical reports
  runs/            Ignored local evaluation reports
docs/              Architecture and design
requirements.txt   Pinned Python dependencies
```
