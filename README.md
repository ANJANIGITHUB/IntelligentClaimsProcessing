# IntelligentClaimsProcessing

## Objective
Build an explainable, SOP-grounded healthcare claims decision-support solution using Generative AI, Agentic AI, and retrieval-augmented generation (RAG). The solution retrieves claim data, finds applicable versioned SOP rules, validates available evidence, and produces a recommendation for human review rather than making an autonomous final adjudication.

## Architecture
1. **SOP ingestion:** Load PDF/DOCX SOPs and extract text and available page references.
2. **Document hierarchy:** Identify document headers, sections, and subsections using heading detection; retain source page numbers (DOCX page numbers may be `0`).
3. **Metadata persistence:** Store document versions, section text, subsection text, and chunk relationships in SQLite.
4. **Chunking:** Apply subsection-aware, semantic and size-constrained chunking, with overlap when splitting long content.
5. **Embedding and indexing:** Generate OpenAI embeddings and upsert chunks and metadata to Pinecone.
6. **Claim retrieval:** Read structured claims and evidence references from PostgreSQL.
7. **Agent orchestration:** Google ADK invokes claim retrieval and SOP-based recommendation tools.
8. **Decision support:** Return a recommendation with applicable SOP version, evidence, rationale, and manual-review fallback when information is insufficient.

## Technology stack
- Python
- Google Agent Development Kit (ADK) for agent orchestration
- OpenAI models for embeddings and reasoning
- LangChain loaders/document processing
- Pinecone for vector search
- SQLite for SOP hierarchy and indexing metadata
- PostgreSQL for claim records
- `tiktoken` for token counting

## Project structure (proposed; verify against your local repository)

```text
IntelligentClaimsProcessing/
├── README.md
├── requirements.txt                 # Python dependencies
├── .gitignore
├── scripts/
│   ├── __init__.py
│   ├── .env                         # Local secrets; never commit
│   ├── sopprocessor.py              # SOP extraction, hierarchy, chunking, indexing
│   ├── retrieval_generation.py      # Retrieve the Chunks and Generate the recommendation
│   └── claims_database_tool.py      # Retrieve claim details from PostgreSQL
├── claims_agent/
│   ├── __init__.py
│   ├── agent.py                      # Google ADK root agent and tool registration
├── data/
│   ├── sops/                         # Versioned source SOP PDF/DOCX files
│   
└── sop_metadata.db                   # SQLite DB created during ingestion
└── api                               # FastAPI Implemention
 ├── __init__.py
 ├── main.py                          # FastAPI to call the multi agent system
```

> **Note:** The tree above is a suggested organization based on the components discussed, not a verified inventory of the repository. Align filenames and imports with your actual code. In particular, your ADK entrypoint may be named `agents.py` instead of `agent.py`, and your `.env` was previously placed in `scripts/`.

## Steps followed to build the solution

### 1. Define the claims and SOP data model
- Identify claim ID, edit code, SOP version, procedure code, clinical-note status, evidence record IDs, and document-request status.
- Create a PostgreSQL `claims` table and populate **synthetic** test claims with different edit codes and expected outcomes.
- Keep the SOP version explicit so retrieval does not silently mix rules from different releases.

### 2. Configure Python and environment
Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# On Windows: .venv\Scripts\activate
pip install google-adk openai langchain langchain-community pinecone tiktoken python-dotenv psycopg2-binary pypdf docx2txt
```

Place credentials and connection settings in `scripts/.env` (or adapt the path in your loader):

```dotenv
OPENAI_API_KEY=your_key
PINECONE_API_KEY=your_key
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=your_database
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password
```

Do not commit `.env` or real patient/claim data. Load the file explicitly if it is not in the process working directory:

```python
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")
```

### 3. Initialize storage
- **SQLite:** Create `documents`, `parent_sections`, `subsections`, and `chunks` tables with `CREATE TABLE IF NOT EXISTS`.
- **Pinecone:** Create an index (if absent) with cosine similarity and an embedding dimension matching the model output. Wait until the index reports `ready` before upserting.
- **PostgreSQL:** Create claim tables and load synthetic examples for evaluation.

### 4. Ingest and parse SOPs
- Load PDF pages or DOCX content with LangChain-compatible loaders.
- Extract document identifiers, version, edit code, effective date, title, file path, and file hash.
- Use `build_hierarchy(page_documents, metadata)` to create document-header, section, and subsection objects.
- Retain `(line, page_number)` pairs; heading detection determines section/subsection boundaries.

### 5. Chunk the SOP text
Example configuration discussed:

```python
EMBEDDING_DIMENSION = 1536
MAX_CHUNK_TOKENS = 400
CHUNK_OVERLAP = 50
SEMANTIC_THRESHOLD = 85
SEMANTIC_TRIGGER_TOKENS = 400
tokenizer = tiktoken.get_encoding("o200k_base")
```

- Preserve section/subsection boundaries where possible.
- Trigger semantic chunking only for subsections exceeding 400 tokens.
- Apply a maximum 400-token target to final chunks and 50-token overlap when fixed-size splitting is needed.
- `SEMANTIC_THRESHOLD = 85` is implementation-dependent; for percentile-based semantic breakpoints, it means the 85th percentile of distances, **not** 85% similarity.
- Generate stable chunk IDs and link each chunk to its document, section, and subsection.

### 6. Generate embeddings and index in Pinecone
- Use `text-embedding-3-small` with its default 1,536-dimensional output if that is the configured embedding model.
- Use `cl100k_base` to count tokens for that model.
- Upsert vectors with metadata such as `document_key`, `edit_code`, `sop_version`, `parent_id`, `subsection_id`, and chunk text.
- Reuse the same chunk ID in SQLite and Pinecone to support traceability.
- Use metadata filters to retrieve only the applicable edit code and SOP version.

### 7. Build retrieval and recommendation tools
- Implement `get_claim_details(claim_id)` to retrieve claim data from PostgreSQL.
- Implement SOP retrieval with semantic similarity plus metadata filters.
- Optionally expand retrieved chunks into their full subsection or parent-section context from SQLite.
- Implement `recommend_claim(...)` as an agent-callable tool that evaluates claim facts and evidence against retrieved SOP rules.
- Return a structured recommendation, rationale, supporting citations, and missing-evidence notes; use manual review when required fields or SOP evidence are missing.

### 8. Connect tools to Google ADK
- Define the root agent in `claims_agent/agent.py` (or your actual `agents.py`).
- Register claim lookup and recommendation functions as tools.
- Instruct the agent to fetch claim data first, retrieve the applicable SOP, then generate a recommendation without inventing evidence.
- Run locally through the ADK web interface, using the correct module/package layout and import paths.

### 9. Test end-to-end
Use synthetic claims to cover:
- Approval when all SOP conditions and required evidence are met.
- Missing clinical notes or incomplete document requests.
- Different edit codes (for example `EDIT101` and `EDIT102`).
- SOP version mismatch, missing claim ID, and unavailable evidence.
- Retrieval accuracy, citations, and fallback/manual-review behavior.

Example agent prompt:

```text
Evaluate claim CLM2001 using edit code EDIT102 and SOP version 1.0.
Retrieve claim details from PostgreSQL, find the applicable SOP criteria,
check available evidence, and provide a recommendation with rationale.
If information is insufficient, request manual review.
```

## Data responsibilities
| Store | Contents | Role |
|---|---|---|
| PostgreSQL | Claims and structured evidence references | Operational claim facts |
| SQLite `documents` | SOP ID, version, edit code, dates, path, hash | Document registry, **not** complete SOP text |
| SQLite `parent_sections` | Parent-section text and page range | Broader SOP context |
| SQLite `subsections` | Subsection text and page range | Detailed SOP context |
| SQLite `chunks` | Chunk IDs, hierarchy links, token counts | Retrieval traceability |
| Pinecone | Embeddings, chunk text/metadata | Semantic retrieval |
| Original PDF/DOCX | Full source SOP | Authoritative document |

## Operational checks and cautions
- Confirm `detect_heading()` correctly identifies numbered and unnumbered SOP headings.
- Verify that all source paragraphs, tables, and exceptions survive extraction and chunking.
- Use stable IDs across re-indexing; prevent duplicate or stale vectors after SOP updates.
- Never mix versions of the same SOP in a single adjudication recommendation.
- Validate Pinecone readiness and fail clearly after the configured polling timeout (`90` attempts × `2` seconds is roughly three minutes, plus API time).
- Keep a human-in-the-loop for consequential claim decisions; recommendations are not final adjudications.

## Current Implementation Status

The solution has been designed around an end-to-end SOP-grounded claims evaluation workflow. The documented components include:

- SOP ingestion from PDF/DOCX and document metadata extraction.
- Document → section → subsection hierarchy construction with page references.
- SQLite tables for documents, parent sections, subsections, and chunk relationships.
- Token-aware and semantic chunking, OpenAI embeddings, and Pinecone vector indexing.
- Pinecone index readiness polling and version-aware SOP retrieval.
- PostgreSQL-backed claim details and synthetic test cases.
- Google ADK agent orchestration with claim retrieval and recommendation tools.
- **Local functional testing through `adk web`**, including tool traces, SOP evidence validation, approval/document-request/manual-review paths, and negative cases.

**Validation status:** The above describes the intended implementation and test procedure based on the project discussions. Actual end-to-end test execution and pass/fail results have not been independently verified here. Before deployment, reconcile this README with the repository's exact filenames, entrypoints, environment settings, and observed test results. ADK Web should be used for development/testing only.
