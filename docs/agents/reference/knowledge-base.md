# Knowledge base

Part of the reference `CLAUDE.md` lists. A section named here in quotes that isn't on this page is on another: `grep -rn "^#.*<name>" docs/agents/reference`.

## Knowledge Base (RAG)

Upload documents and attach them to agents for retrieval-augmented generation. Three retrieval modes:

### Retrieval Modes

| Mode | Behavior | Best For |
|------|----------|----------|
| `prompt` | Full document text injected into system prompt at call/chat start | Small docs (<5KB): FAQs, company info |
| `auto` | Per-turn semantic search via pgvector, context injected before LLM | Product catalogs, policies (always-relevant) |
| `tool` | LLM calls `query_knowledge` tool when it decides to search | Large tech docs, archives (selective retrieval) |

### Architecture

```
Document Upload → Extract + Clean (PDF/TXT/DOCX) → Chunk (token-based) → Contextual Enrichment (LLM, best-effort) → Embed (OpenAI) → Store (pgvector + tsvector)

Retrieval: hybrid — vector KNN + Postgres full-text, RRF rank fusion (ADR-0012).
Auto-mode query = previous user turn + last agent reply + current utterance.
Auto on voice acts on the LLMContextFrame the user aggregator hands on (pipecat 1.12
consumes transcriptions): this turn's passages go right before the turn, the previous
turn's come out, and the context is re-read after the search so nothing an
aggregator added meanwhile is lost.
Tool mode adds KNOWLEDGE_TOOL_HINT ("search before saying no") to the prompt, voice and text —
not when an agent tool of its own keeps the name `query_knowledge` (`knowledge_hints(tool_names=)`).
Eval: scripts/eval_retrieval.py + scripts/rag_golden.yaml (hit@k, MRR).

Voice call: transport.input → STT → user_agg → [KnowledgeRetrievalProcessor] → LLM → TTS → transport.output
Chat/SMS:   inbound message → session → [KB retrieval] → LLM completion → reply
```

### API

```
POST   /v1/knowledge-bases                              # Create KB
GET    /v1/knowledge-bases                              # List KBs
GET    /v1/knowledge-bases/{kb_id}                      # Get KB
PUT    /v1/knowledge-bases/{kb_id}                      # Update KB
DELETE /v1/knowledge-bases/{kb_id}                      # Delete KB + its files (blocked if agents depend on it)

POST   /v1/knowledge-bases/{kb_id}/documents            # Upload document (multipart)
GET    /v1/knowledge-bases/{kb_id}/documents            # List documents
GET    /v1/knowledge-bases/{kb_id}/documents/{doc_id}   # Get document
DELETE /v1/knowledge-bases/{kb_id}/documents/{doc_id}   # Delete document + chunks + stored file

POST   /v1/knowledge-bases/{kb_id}/search               # Test search (debug)

POST   /v1/agents/{agent_id}/knowledge-bases            # Link KB to agent
GET    /v1/agents/{agent_id}/knowledge-bases            # List agent's KBs
DELETE /v1/agents/{agent_id}/knowledge-bases/{kb_id}    # Unlink KB from agent
```

### Supported File Types

PDF, TXT, Markdown, DOCX, CSV, JSON, YAML, XML, TSV

### Key Files

- `services/document_ingestion.py` — Upload, extract, chunk, embed pipeline
- `services/retrieval.py` — Query embedding + pgvector search + formatting
- `orchestrator/knowledge_processor.py` — Pipecat FrameProcessor (auto mode) + tool handler (tool mode)
- `orchestrator/turn_message.py` — `replace_turn_message(context, marker, make)` (#441): the one per-turn `developer` message before the caller's turn, the previous turn's taken out, the context re-read after `make`. Auto mode's passages ride on it; each user has its own marker (the text the message starts with), so two never take out each other's
- `storage/repositories/knowledge_repo.py` — KB, document, chunk, link CRUD
- `api/v1/knowledge.py` — REST endpoints
- `adapters/storage/` — Local filesystem and S3 storage adapters

### S2S agents

`prompt` and `tool` work on every S2S provider (#254): the preamble leads the
instructions, and `query_knowledge` is one more tool — on the realtime service,
or on gpt-live-1's delegate (every failover member), counting as a tool for the
client-mode default and `missing_keys`. `auto` has no per-turn point ahead of a
realtime model: `pipeline_builder` drops it **before** the preamble (its
awareness hint would claim a KB the model cannot read) with a warning, and the
agent read says the same — `config_warnings.knowledge_mode_warning` is the one
rule both use. The links live outside the config, so the agent endpoints load
their modes (`knowledge_repo.kb_modes_by_agent`, one query per page).

### Skills

A skill's own KBs (#429) apply only once it is loaded: `prompt` text in its
prompt section, `tool` through the same `query_knowledge`, `auto` warned and
skipped. See "Skills".

### Inline agents

An agent with no row — call-init `agent`, an eval `inline` target — names its
KBs in `config.knowledge_bases` (#260); see "An inline agent has no agent row".
On a stored agent that field is a 422 naming the link endpoint.

### Configuration

Embedding model configurable per knowledge base (default: `text-embedding-3-small`, 1536 dims).
Chunk size and overlap configurable per KB. Agent attachment specifies mode, top_k, similarity_threshold.

Requires PostgreSQL with `pgvector` extension (`CREATE EXTENSION IF NOT EXISTS vector`).
