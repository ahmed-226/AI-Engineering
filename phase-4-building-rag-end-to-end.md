# Phase 4: Building RAG End-to-End (No Framework)

## Table of Contents

1. [Learning Objectives](#1-learning-objectives)
2. [What RAG Is and Why It Exists](#2-what-rag-is-and-why-it-exists)
3. [Architecture Overview](#3-architecture-overview)
4. [Project Setup](#4-project-setup)
5. [Step 1: Ingestion (Load and Chunk)](#5-step-1-ingestion-load-and-chunk)
6. [Step 2: Embed and Index](#6-step-2-embed-and-index)
7. [Step 3: Retrieval](#7-step-3-retrieval)
8. [Step 4: Prompt Construction (Context Injection)](#8-step-4-prompt-construction-context-injection)
9. [Step 5: Generation](#9-step-5-generation)
10. [Step 6: Putting the Full Loop Together](#10-step-6-putting-the-full-loop-together)
11. [Evaluation: Is Retrieval Actually Working?](#11-evaluation-is-retrieval-actually-working)
12. [Generation Evaluation](#12-generation-evaluation)
13. [Experiments to Run](#13-experiments-to-run)
14. [Common Failure Modes and Fixes](#14-common-failure-modes-and-fixes)
15. [Exercises and Mini-Project](#15-exercises-and-mini-project)
16. [Self-Check Checklist](#16-self-check-checklist)

---

## 1. Learning Objectives

By the end of this phase you will be able to:

- Explain every stage of a RAG pipeline and what can go wrong at each one.
- Build a working RAG system **from scratch** with Chroma, `gemini-embedding-2`, and a Gemini model.
- Chunk documents with sensible size and overlap, and attach useful metadata.
- Build a prompt that grounds Gemini in retrieved context and reduces hallucination.
- Create a **golden evaluation dataset** and compute **Hit Rate@k, Recall@k, Precision@k, and MRR**.
- Evaluate the *generation* step with a Gemini LLM-as-judge and structured output.
- Run controlled experiments (chunk size, `k`, overlap, embedding dimension) and justify decisions with numbers.

These objectives fall into two halves. The first four are about *building*: you assemble a pipeline out of ordinary Python, a vector store, and a Gemini API call, and you understand every seam between the pieces. The last three are about *measuring*: you build a dataset that tells you whether the pipeline works at all, and you run experiments that let you defend your choices with numbers. The second half is what turns the first half from a demo into engineering. A chat interface that answers three questions correctly proves very little; a measured recall curve and a recorded failure analysis prove something you can hand to a reviewer.

> **Why no framework yet?** If you only ever use a framework's `RetrievalQA` or `as_retriever()`, you cannot debug it when answers are wrong. Everything in Phase 5 will be a thin wrapper around what you build here.

Read that note as a warning about *where your knowledge lives*. A framework gives you a working pipeline in ten lines, but those ten lines hide the decisions that determine answer quality: how documents were split, which embedding model produced the vectors, whether the filter was applied before or after the search, what text was actually injected into the prompt, and what the model was told to do when the context was empty. When an answer is wrong, you need to locate which of those decisions caused it. Building the loop by hand once gives you a mental map of the whole system, so that in Phase 5 a framework call is a shortcut you choose deliberately rather than a black box you depend on.

### What "RAG" means in this phase

Here, RAG means a specific, inspectable loop: **retrieve first, then generate, with the retrieved text placed explicitly in the prompt**. It is not a model, not a framework, and not a database feature. It is a control flow you write yourself. This phase uses Gemini for both the embedding and the generation call, but Gemini is only the engine; the loop is still yours.

Concretely, the term covers three commitments:

- The context comes from *your* documents at *query time*, not from the model's weights. Update the documents and the answers change without retraining.
- The model is instructed to treat that context as its only source of truth, including an explicit instruction for what to say when the context is insufficient.
- The retrieved chunk IDs travel all the way to the answer, so a claim can be traced back to the text that supported it.

Notice what the definition does *not* promise. RAG does not make a model reason better, does not guarantee the right chunk was found, and does not remove the need for evaluation. It moves the burden from "what did the model memorise?" to "what did we put in front of it?" — and the second question is one you can measure.

### How to study this phase

- **Build the two pipelines separately first.** Get ingestion writing chunks into Chroma, then get retrieval printing chunks for a question. Only then connect Gemini. Debugging one pipeline at a time is much easier than debugging both at once.
- **Print everything.** Print the chunks, their IDs, their scores, and the exact prompt string before you call the API. Most "the model is dumb" complaints are really "the context was wrong" complaints, and printing settles it in seconds.
- **Write your golden set while the documents are fresh in your mind.** Twenty honest questions with known answers will teach you more than a hundred random ones.
- **Change one variable per experiment.** Chunk size, overlap, `k`, and embedding dimension all move the metrics. Change one, re-run, and record the result before touching the next.
- **Keep a failure notebook.** Every time an answer is wrong, write down which stage failed. Over a dozen examples you will see your own personal pattern — and that pattern is what the fixes in §14 are for.
- **Resist adding a framework until the end.** If you cannot explain what `build_user_prompt()` does, you are not ready for `as_retriever()`.

---

## 2. What RAG Is and Why It Exists

**Retrieval-Augmented Generation (RAG)** gives an LLM relevant information at query time instead of relying on what it memorised during training.

Unpack the phrase in order. *Generation* is the LLM producing an answer. *Augmented* means that answer is conditioned on something extra that you supply alongside the question. *Retrieval* is how that extra thing is chosen: a search over your own documents, performed for each question as it arrives. So a RAG system is not a different kind of model — it is the same model, handed better inputs at the moment it needs them.

That timing is the important part. Training bakes facts into weights, which are expensive to change and impossible to inspect directly. Retrieval leaves the facts in ordinary files that you can edit, version-control, delete, and audit. When a policy changes, you update one document and re-index; you do not retrain. This is why RAG is the default pattern for "chat with our docs" systems.

LLMs alone have limits:

| Problem | How RAG helps |
|---|---|
| Knowledge cutoff (doesn't know your new docs) | Retrieve from an up-to-date store |
| No access to private data (company wiki, contracts) | Index your own documents |
| Hallucination | Force answers to be grounded in provided text, with citations |
| Context windows are finite and expensive | Send only the few most relevant chunks |

Each row describes a real constraint rather than a nice-to-have. A model trained last year cannot know a document you wrote this morning, and it has no way to read your company wiki on its own. Even when it *does* know a fact, grounding the answer in retrieved text lets you attach a citation, which is what makes the output checkable. And since every token you send costs money and occupies the context window, retrieving only the few useful chunks is both cheaper and more accurate than pasting in an entire manual. The last row is easy to overlook: a bigger context window is not a substitute for retrieval, because more text in the prompt makes it harder for the model to find the relevant part. Gemini 4 models have a 1M-token context window, but stuffing all your docs into it would still be slower, costlier, and less accurate than retrieving four good chunks.

**RAG vs fine-tuning (interview favourite):** RAG injects *knowledge* at runtime and is easy to update; fine-tuning changes *behaviour/style* and is poor at adding facts. Most enterprise "chat with our docs" systems start with RAG.

The distinction to remember is *knowledge versus behaviour*. Fine-tuning is good for teaching a model to answer in a particular tone, follow a house style, or emit a fixed format — it changes how the model responds. It is a poor way to add a changing set of facts, because those facts get smeared across weights, cannot be cited, and require another training run to update. RAG keeps the facts outside the model, where they remain inspectable and refreshable. The two are complementary rather than exclusive: a production system might fine-tune for tone *and* use RAG for content. If you are asked which to reach for first, the honest answer is RAG — it is faster to build, easier to debug, and directly measurable with the techniques in §11.

> **Gemini-native alternative:** Google also offers a managed [File Search](https://aistudio.google.com/docs/file-search) tool that handles chunking, embedding, and retrieval for you. It is a good production shortcut, but it hides exactly the seams this phase teaches. Build the manual loop first; then File Search is a choice you understand.

---

## 3. Architecture Overview

There are two pipelines. Keep them mentally separate.

Confusing these two is the most common source of early bugs. Indexing is a batch job: it reads many documents, does expensive work once, and writes a persistent store. Querying is an online request: it does a small amount of work for one question and must be fast. They share the embedding model and the vector store, but they run at different times, with different inputs, and with different definitions of success. Indexing succeeds when the store faithfully represents the documents. Querying succeeds when the right text reaches the prompt.

```
INDEXING (offline, run once or on document change)
  Documents ➔ Clean ➔ Chunk ➔ Embed (gemini-embedding-2) ➔ Chroma (vectors + text + metadata)

QUERYING (online, run per user question)
  User Query ➔ Embed query (same model) ➔ Chroma vector search (top-k)
            ➔ Build Prompt (inject context) ➔ Gemini (Interactions API) ➔ Answer + Sources
```

Trace the arrows in the diagram and notice where information is lost at each step. Cleaning can drop relevant text or keep irrelevant boilerplate. Chunking can split an answer across a boundary. Embedding can blur two different topics into one vector. Search can rank the right chunk below the cut-off. Prompt construction can bury it under noise. Generation can ignore it. Every arrow is a place to look when an answer is wrong, and each one has its own fix — which is why §14 is organised by failure stage rather than by symptom alone.

**Where quality is won or lost:** most RAG failures are *retrieval* failures, not LLM failures. If the right chunk never reaches the prompt, no model can save you. That is why this phase spends so much time on evaluation.

This claim is worth internalising because it changes what you do when something breaks. The tempting reaction to a bad answer is to edit the system prompt, add more instructions, or switch to a larger model. Those changes only help if the correct text was already in the prompt. If retrieval missed it, a better prompt is polishing an empty stage. The discipline this phase teaches is to inspect retrieval output first, measure it with a golden set, and only then touch generation. Later, when generation evaluation shows a separate problem, you will have the measurements to prove it is separate.

---

## 4. Project Setup

### 4.1 Folder structure

The layout mirrors the two pipelines from §3. `data/` and `eval/` are the raw material and the measuring stick. `src/` holds the reusable machinery, with one file per stage so you can test or replace a stage in isolation. `scripts/` holds the two thin entry points that actually run the offline and online paths. Keeping configuration, chunking, embeddings, storage, retrieval, prompting, and generation in separate modules is not ceremony: when you later swap Chroma for Qdrant, the change stays inside `vector_store.py`.

```
rag-from-scratch/
├── data/
│   └── docs/                # your .md / .txt source files
├── eval/
│   └── golden_set.json      # questions + expected sources
├── src/
│   ├── config.py
│   ├── chunking.py
│   ├── embeddings.py        # gemini-embedding-2 via client.models.embed_content
│   ├── vector_store.py      # Chroma
│   ├── retriever.py
│   ├── prompts.py
│   ├── generator.py         # Gemini Interactions API
│   ├── rag.py
│   ├── evaluate.py
│   └── judge.py             # Gemini structured output
├── scripts/
│   ├── ingest.py
│   └── ask.py
├── .env
├── .gitignore
└── requirements.txt
```

Two details deserve attention. `golden_set.json` lives next to the documents because it belongs to the project, not to a one-off experiment — you will version-control it and grow it. And `chroma_db/` is a generated artefact, which is why it is listed in `.gitignore` below: the store is rebuilt from the source documents, so it should never be committed. If you accidentally commit a vector store, you commit a stale copy of your data that will drift away from the documents.

### 4.2 Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
pip install "google-genai==3.6.1" chromadb python-dotenv numpy pydantic
pip freeze > requirements.txt
```

> **Gemini-only note:** use the official `google-genai` package. The older `google-generativeai` package is deprecated and its object names (`GenerativeModel`, `generate_content`, `embed_content` on the model object) do **not** match the code in this phase. Everything here uses `genai.Client()`, `client.interactions.create()`, and `client.models.embed_content()`. Docs: https://aistudio.google.com/docs (append `.md` to any page for clean Markdown).

The version is pinned because this phase relies on behaviour from `google-genai` 3.6.1: the Interactions API, `response_format`, and the v1beta endpoint. Local Chroma keeps the vector search free and offline; only embedding and generation need the Gemini API key. `pydantic` is used for the judge's structured output. Pinning exact versions makes your recorded experiment results reproducible, which matters once you start comparing metrics across runs. If a library call signature differs from what is shown, trust the current official docs and keep the surrounding structure unchanged.

> **Four Gemini gotchas used throughout this phase**
>
> 1. **Use v1beta explicitly:** `genai.Client(http_options={"api_version": "v1beta"})`. Recent SDK releases default to `v1`, and some v1 deployments reject system instructions with `Developer instruction is not enabled for api version v1`.
> 2. **Use the Interactions API for generation:** `client.interactions.create(...)`, then read `interaction.output_text`. `generate_content` still works but is legacy.
> 3. **One `types.Content` per embedding input:** `contents=[types.Content(parts=[types.Part(text=t)]) for t in texts]`. With `gemini-embedding-2`, a bare `list[str]` is aggregated into **one** embedding, not one per string. This is documented aggregation behaviour, and it silently breaks retrieval; wrap and assert counts.
> 4. **Prefix task instructions yourself:** `gemini-embedding-2` does not support the `task_type` setting (that is for `gemini-embedding-001`). Use `task: search result | query: ...` for queries and `title: ... | text: ...` for documents.

### 4.3 Configuration

`.env`
```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-4-hydrogen
EMBEDDING_MODEL=gemini-embedding-2
```

`.gitignore`
```
.venv/
.env
chroma_db/
__pycache__/
```

`src/config.py`

This file collects every decision you might want to change. Reading it top to bottom tells you the whole system: which key and model generate answers, which model produces vectors, what dimension those vectors have, where the store lives, and the numbers that dominate quality. The model IDs below are real Gemini IDs from the official docs; swap `gemini-4-hydrogen` for another Gemini model if your account has access to it. The dimension is a sanity check: if a store suddenly contains vectors of a different length, the embedding configuration changed without the index being rebuilt.

```python
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIM = 768              # 768 / 1536 / 3072 are recommended for gemini-embedding-2

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "docs"

CHUNK_SIZE = 800        # characters
CHUNK_OVERLAP = 150     # characters
TOP_K = 4
MAX_OUTPUT_TOKENS = 800 # answer cap; 300 is enough for the judge
```

> **Best practice:** keep every tunable number in one config file. You will change `CHUNK_SIZE`, `TOP_K`, `EMBEDDING_DIM` etc. during evaluation, and you want one place to do it.

Note the units: `CHUNK_SIZE` and `CHUNK_OVERLAP` are *characters*, not tokens, for this implementation. That is a perfectly reasonable choice for a first pipeline because it makes the chunking code easy to read, but it means a chunk of 800 characters may be roughly 150–250 tokens depending on the text. Gemini's embedding input limit is 8,192 tokens, so an 800-character chunk is comfortably inside it. `TOP_K = 4` is a starting guess, not a recommendation — §13 will show you how to choose it from data. Changing `EMBEDDING_MODEL` or `EMBEDDING_DIM` means rebuilding the index, because every stored vector was produced with the old settings.

### 4.4 Sample data

Create 5–10 documents in `data/docs/`. Good choices: markdown docs of an open-source library (e.g. FastAPI docs pages), a company-style FAQ you write yourself, or product manuals. Use content where **you can write 20+ questions with known answers**. You'll need that for evaluation.

That last sentence is the real selection criterion. A document that is hard to write questions about is also hard to evaluate, and a corpus you do not understand is a corpus whose failures you cannot diagnose. Prefer prose with clear headings and self-contained paragraphs; avoid scanned PDFs, dense tables, and code-heavy pages for now, because those need parsing work that belongs to a later phase. Choose a topic you can answer questions about without looking — that is what makes you a reliable judge of whether the system's answer is correct.

---

## 5. Step 1: Ingestion (Load and Chunk)

### 5.1 Why chunk?

Chunking is the first place where quality is decided, and it is mostly a translation problem: a document is written for a human reading top to bottom, while retrieval needs small, self-contained units that can be compared independently. You are converting one long narrative into many little answers-to-questions, without destroying the context that makes each one meaningful.

- Embedding models have input limits, and one vector for a 20-page document is a blurry average of everything in it.
- Smaller, focused chunks produce sharper embeddings and cheaper prompts.
- But chunks that are too small lose context ("it" and "this" with no antecedent).

The third bullet is the one beginners miss. A single sentence like "It expires after 30 days" is a perfectly retrievable vector but a useless answer, because "it" points outside the chunk. Overlap is the cheap fix: by letting neighbouring chunks share a tail and a head, a sentence that straddles a boundary appears whole in at least one of them. Chunk size is therefore a balance between *focus* (small chunks embed sharply and fit in the prompt) and *coherence* (large chunks carry their own context). There is no universally correct value, which is exactly why §13 treats it as an experiment.

### 5.2 Chunking strategies (know all of these)

| Strategy | How | Pros | Cons |
|---|---|---|---|
| Fixed-size | Every N chars/tokens | Simple | Cuts mid-sentence |
| Fixed + overlap | Same, with shared tail | Preserves boundary context | Some duplication |
| Recursive / structure-aware | Split on paragraphs, then sentences | Respects meaning | Slightly more code |
| Semantic | Split where embeddings shift | Topic-coherent | Slow, more complex |
| Markdown/heading-based | Split by headings | Great for docs | Needs well-structured input |

Read the table as a spectrum of increasing sophistication. Fixed-size is the fastest to write and usually the worst to read. Adding overlap fixes most of its boundary problems for a few extra lines. Recursive splitting respects the author's structure, which is why it is the usual production default. Semantic splitting and heading-based splitting are better still for the right input, but each adds a dependency or an assumption about formatting. For a first pipeline, paragraph-aware packing with overlap is the sweet spot: it respects the blank lines an author already wrote, needs no extra model, and is easy to inspect.

We'll build **paragraph-aware chunking with overlap**, which is a strong baseline. Nothing in this step calls Gemini — it is pure Python, which makes it easy to test and change.

### 5.3 Implementation

`src/chunking.py`
```python
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    """Fallback for a single paragraph longer than `size`."""
    step = max(size - overlap, 1)
    return [text[i : i + size] for i in range(0, len(text), step)]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Greedy paragraph packing with character overlap between chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # flush current, then hard-split the oversized paragraph
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(para, chunk_size, overlap))
            continue

        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}" if tail else para

    if current:
        chunks.append(current)
    return chunks


def load_and_chunk_directory(
    directory: str, chunk_size: int = 800, overlap: int = 150
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for path in sorted(Path(directory).rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        for i, piece in enumerate(chunk_text(text, chunk_size, overlap)):
            all_chunks.append(
                Chunk(
                    id=f"{path.name}::{i}",   # stable, deterministic ID
                    text=piece,
                    metadata={"source": path.name, "chunk_index": i},
                )
            )
    return all_chunks
```

Here is what the code is actually doing, top to bottom:

- `Chunk` is a three-field record: the ID is the primary key the vector store will use for upserts, the text is what gets embedded and shown, and the metadata is the extra information you will filter and cite with. `field(default_factory=dict)` gives each instance its *own* empty dictionary; writing `metadata={}` as a plain default would share one mutable dictionary across every chunk, a classic Python trap.
- `_hard_split()` is the fallback for the awkward case where a single paragraph is longer than the whole chunk size. `step = max(size - overlap, 1)` advances by `size - overlap`, so consecutive windows share `overlap` characters — the `max(..., 1)` prevents an infinite loop if someone configures an overlap larger than the size. It is a blunt instrument that can still cut mid-sentence, which is why it is only a fallback.
- `chunk_text()` first splits on blank lines (`"\n\n"`), treating each paragraph as an indivisible unit when it fits. Stripping and filtering empty strings removes the blank items that `split()` leaves behind.
- The main loop packs paragraphs greedily. `len(current) + len(para) + 2 <= chunk_size` checks whether the next paragraph fits, with `+2` accounting for the two newline characters that will join them. If it fits, it is appended; if not, the current chunk is flushed.
- On a flush, `tail = current[-overlap:] if overlap else ""` carries the last `overlap` characters of the old chunk into the new one. That is the entire overlap mechanism, and it is why a boundary-crossing sentence survives in one of the two chunks.
- `load_and_chunk_directory()` wraps the text-level logic in file-level plumbing. `rglob("*")` walks subdirectories too, `sorted()` makes the output order deterministic, and the suffix check ignores anything that is not a `.md` or `.txt` file. Reading with `encoding="utf-8"` avoids platform-dependent decoding.
- The ID is built as `f"{path.name}::{i}"`, so chunk 3 of `refund_policy.md` is `refund_policy.md::3`. That string will later appear in citations, in evaluation output, and as the database key — three uses that all benefit from it being stable.

**Key design decisions to notice:**

- **Deterministic IDs** (`filename::index`). Re-running ingestion *updates* instead of duplicating (we use `upsert` later).
- **Metadata** (`source`, `chunk_index`) enables citations, filtering, and evaluation. `source` also becomes the `title:` in the Gemini document prefix in §6.
- **Overlap** keeps sentences split across a boundary retrievable from either chunk.

There is one limitation to know about: the ID uses `path.name`, not the full relative path. If two subdirectories contain files with the same name, their chunks will collide and the later file will overwrite the earlier one in the store. For the flat `data/docs/` layout shown here this cannot happen. If you later organise documents into nested folders, switch the ID to use `path.relative_to(directory)` so the key stays unique. Catching that now is much cheaper than debugging mysteriously missing documents after an ingestion run.

### 5.4 Sanity-check your chunks

Never trust chunking blindly. Print some:

```python
from src.chunking import load_and_chunk_directory

chunks = load_and_chunk_directory("data/docs")
print(f"{len(chunks)} chunks")
for c in chunks[:3]:
    print("-" * 60, c.id, len(c.text))
    print(c.text)
```

Look for: chunks that start mid-sentence, tiny chunks (<100 chars), chunks that are only headings. These are quality bugs.

Why each one matters: a chunk that starts mid-sentence usually means the overlap is too small or a paragraph was split by the hard-split fallback. A tiny chunk often comes from a short standalone heading or a nearly empty paragraph; those produce vectors with very little signal and can crowd useful chunks out of the top-k. A chunk that is only a heading is worse than useless, because it looks relevant to a query about that topic but contains no answer. If you see any of these, fix the chunker or clean the source document *before* you embed anything — changing chunking after indexing means re-embedding the corpus, and you want to do that as rarely as possible.

---

## 6. Step 2: Embed and Index

This step converts the chunks from §5 into vectors with `gemini-embedding-2` and writes them into Chroma alongside their text and metadata. It is the offline half of the system: nothing here runs when a user asks a question. That separation is useful because embedding a corpus is comparatively slow and billable, and you want to pay that cost once, when documents change, rather than on every request.

`src/embeddings.py`
```python
from google import genai
from google.genai import types

from src import config

client = genai.Client(http_options={"api_version": "v1beta"})


def prepare_query(query: str) -> str:
    """Asymmetric retrieval format recommended for gemini-embedding-2."""
    return f"task: search result | query: {query}"


def prepare_document(text: str, title: str | None = None) -> str:
    """Documents use a title header; Embedding 2 does not support task_type."""
    return f"title: {title or 'none'} | text: {text}"


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed already-prepared strings. One Content per text, one vector per text."""
    result = client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=[types.Content(parts=[types.Part(text=t)]) for t in texts],
        config=types.EmbedContentConfig(output_dimensionality=config.EMBEDDING_DIM),
    )
    if len(result.embeddings) != len(texts):
        raise RuntimeError(
            f"Expected {len(texts)} embeddings, got {len(result.embeddings)}. "
            "Check that every input is wrapped in its own types.Content."
        )
    return [e.values for e in result.embeddings]


def embed_query(query: str) -> list[float]:
    return embed_texts([prepare_query(query)])[0]
```

> **Critical rule:** you must embed documents and queries with the **same model** and the **same task format**. Mixing models or forgetting the prefix gives meaningless similarity scores. If you change the model or dimension, you must re-index everything.

Four details in this small file carry weight:

- `client = genai.Client(http_options={"api_version": "v1beta"})` is created once at import, so the key and connection setup are handled a single time. The explicit v1beta matters for the Interactions API later; using the same client everywhere keeps the project consistent.
- The list comprehension is the fix for the aggregation trap. With `gemini-embedding-2`, `contents=texts` (a plain `list[str]`) produces **one aggregated embedding**. Wrapping each string in `types.Content` produces separate embeddings in input order. A count assertion turns a silent retrieval bug into a loud, immediate error.
- `output_dimensionality` is set through `types.EmbedContentConfig`. Although that config class also has a `task_type` field for older models, **`gemini-embedding-2` does not support it** — the task instruction lives in the text itself via `prepare_query()` and `prepare_document()`. Google recommends 768, 1536, or 3072; 768 is fast and usually enough for a small corpus.
- `embed_query()` delegates to `embed_texts([prepare_query(query)])[0]`, which guarantees the query gets the same wrapping, model, dimension, and request settings as the documents. `gemini-embedding-2` auto-normalises truncated dimensions, so cosine distance works out of the box; with `gemini-embedding-001` you would need to normalise non-3072 vectors yourself.

`src/vector_store.py`
```python
import chromadb

from src import config
from src.chunking import Chunk
from src.embeddings import embed_texts, prepare_document


def get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # distance = 1 - cosine similarity
    )


def index_chunks(chunks: list[Chunk], batch_size: int = 32) -> None:
    collection = get_collection()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        prepared = [prepare_document(c.text, c.metadata["source"]) for c in batch]
        vectors = embed_texts(prepared)
        if len(vectors[0]) != config.EMBEDDING_DIM:
            raise RuntimeError(f"Unexpected embedding dimension: {len(vectors[0])}")
        collection.upsert(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],   # original text, not the prefixed string
            embeddings=vectors,
            metadatas=[c.metadata for c in batch],
        )
    print(f"Indexed {len(chunks)} chunks. Collection size: {collection.count()}")
```

Walking through `vector_store.py`:

- `PersistentClient(path=CHROMA_PATH)` opens (or creates) a store on disk, so the index survives process restarts. Using an in-memory client here would make all your work vanish when the script exits — fine for a test, useless for a real pipeline.
- `get_or_create_collection()` is idempotent: the first ingestion run creates the collection, later runs reuse it. That idempotence is what makes repeated ingestion safe.
- `metadata={"hnsw:space": "cosine"}` tells Chroma how to measure distance. With cosine space, a stored distance of 0 means identical direction and 1 means unrelated, which maps neatly onto the `score = 1 - dist` conversion in §7. The embeddings are normalised by the model, so this is consistent.
- `index_chunks()` processes chunks in batches of 32. Batching bounds request size and memory; a single huge embedding request is slower and more likely to hit a limit.
- We store the **original** chunk text as the Chroma document, but embed the **prefixed** string. That is deliberate: prefixes are an embedding-model instruction, not something you want to inject into the prompt later.
- The dimension check fails fast if the model or config changes silently. If you switch `EMBEDDING_DIM`, delete the old collection and re-ingest; mixing dimensions in one collection will break search.
- The four parallel lists passed to `upsert()` — `ids`, `documents`, `embeddings`, `metadatas` — are matched by position. Their lengths must agree, and `ids` is the join key: an ID that already exists gets its text, vector, and metadata *updated* rather than duplicated. That is the payoff of the deterministic IDs from §5.

`scripts/ingest.py`
```python
from src import config
from src.chunking import load_and_chunk_directory
from src.vector_store import index_chunks

if __name__ == "__main__":
    chunks = load_and_chunk_directory(
        "data/docs", config.CHUNK_SIZE, config.CHUNK_OVERLAP
    )
    index_chunks(chunks)
```

`ingest.py` is intentionally thin. It reads the two tuning values from `config.py` rather than hard-coding the defaults from `chunk_text()`, which is what lets you change chunking in one place and re-run. It also has no return value or error handling, because at this stage the simplest useful behaviour is "load, chunk, index, print"; you can add logging and failure reporting once the pipeline is stable. The `if __name__ == "__main__"` guard means importing this module does nothing — important, because a stray ingestion on import would rewrite your store every time you imported the script.

Run it from the project root:

```bash
python -m scripts.ingest
```

Using `-m` is preferable to `python scripts/ingest.py` because it puts the project root on the import path, so the `from src...` imports resolve. Python 3 treats `scripts/` as a namespace package even without an `__init__.py`, so this works with the folder structure shown. Running from the project root matters for the same reason: relative paths like `chroma_db` and `data/docs` are resolved against the current working directory, not the location of the script file.

---

## 7. Step 3: Retrieval

Retrieval is the online half: one question in, a short list of scored chunks out. This is the function you will spend the most time staring at, because almost every quality problem can be traced back to what it returned. Keep its interface small and its output inspectable, as here.

`src/retriever.py`
```python
from dataclasses import dataclass

from src import config
from src.embeddings import embed_query
from src.vector_store import get_collection


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    score: float        # cosine similarity (higher = more similar)


def retrieve(query: str, k: int = config.TOP_K, where: dict | None = None) -> list[RetrievedChunk]:
    collection = get_collection()
    result = collection.query(
        query_embeddings=[embed_query(query)],   # includes the task prefix
        n_results=k,
        where=where,                             # optional metadata filter
        include=["documents", "metadatas", "distances"],
    )
    out = []
    for cid, doc, meta, dist in zip(
        result["ids"][0], result["documents"][0],
        result["metadatas"][0], result["distances"][0],
    ):
        out.append(RetrievedChunk(id=cid, text=doc, source=meta["source"], score=1 - dist))
    return out
```

Reading `retriever.py` carefully:

- `RetrievedChunk` bundles the four things you need downstream: the ID for citations, the text for the prompt, the source file for evaluation and display, and the score for thresholding and debugging. Returning a small typed object instead of a raw dictionary makes later code readable.
- `query_embeddings=[embed_query(query)]` embeds the question with the *same* model and prefix used for documents. The outer list is intentional: Chroma's query API accepts multiple query vectors at once and returns a result set for each, so passing a single-element list yields a single-element result list.
- `n_results=k` is the top-k cut-off. `where=where` passes an optional metadata filter straight into the search — when supplied, Chroma applies it *during* the query, so the `k` results are the best among the matching subset, not the best overall followed by filtering in Python. Passing `where=None` means no filter.
- `include=[...]` asks for the text, metadata, and distances back. If you omitted `documents`, for example, you would get IDs and scores but no content to put in the prompt. Being explicit here keeps the response small and predictable.
- The result object nests its lists one level down: `result["ids"][0]` means "IDs for the first (and only) query vector". The four lists are positionally aligned, so `zip()` walks them together to produce one `RetrievedChunk` per hit.
- `score=1 - dist` converts Chroma's cosine *distance* into cosine *similarity*. This works because the collection was configured with cosine space in §6 and the vectors are normalised. Higher is now better, which matches the intuition you want when reading scores. If you ever switch the distance metric, this line must change with it.

Try it interactively before involving Gemini:

```python
from src.retriever import retrieve
for r in retrieve("How do I reset my password?"):
    print(f"{r.score:.3f}  {r.id}\n{r.text[:200]}\n")
```

**Habit to build:** always inspect retrieval output *first*. If the retrieved chunks look wrong, fix retrieval before touching prompts.

Notice what this little script shows: the score, the ID, and the first 200 characters of text for each hit. That is enough to answer the only question that matters at this stage — "is the answer text somewhere in this list?" If it is, move on to prompting. If it is not, no amount of prompt engineering will help, and you should go back to chunking, the embedding model, or `k`. Doing this by hand a few times is what makes the metrics in §11 feel meaningful rather than abstract.

### 7.1 Understanding top-k and score thresholds

- **`k` too small** → the answer may sit in chunk #5 and be missed (low recall).
- **`k` too large** → you pad the prompt with noise (low precision, higher cost, "lost in the middle" effect).
- **Score threshold** → optionally drop chunks below a similarity cutoff so the system can answer "I don't know" when nothing is relevant. Calibrate the threshold on your own data. It differs per embedding model and dimension.

These three controls trade different things. Raising `k` is a blunt way to improve recall — it puts more candidates in the prompt, at the cost of tokens, latency, and the "lost in the middle" effect where models pay less attention to text buried in a long context. A score threshold is more surgical: it removes weak hits rather than adding more. But a threshold is only useful if you know what scores your *own* relevant and irrelevant chunks actually get; a cutoff that works for one embedding model or one corpus can be wildly wrong for another. That is why §13 asks you to plot the score distributions before choosing a number, and why §10 makes the threshold an optional parameter rather than a hard-coded constant.

---

## 8. Step 4: Prompt Construction (Context Injection)

This is the seam between retrieval and generation. The retriever has produced a list of chunks; the prompt builder turns that list into one string that tells Gemini what its sources are, what its job is, and what to do when the sources are inadequate. A surprising amount of RAG quality lives in this small translation step, because the model only knows what you actually put in the message.

`src/prompts.py`
```python
SYSTEM_PROMPT = """You are a careful assistant that answers questions using ONLY the provided context.

Rules:
1. If the answer is not contained in the context, reply exactly: "I don't have enough information in the provided documents to answer that."
2. Do not use outside knowledge, even if you know the answer.
3. Cite the sources you used in square brackets, e.g. [handbook.md::3].
4. Be concise and precise."""


def build_user_prompt(question: str, chunks) -> str:
    context_blocks = []
    for c in chunks:
        context_blocks.append(f"<document id=\"{c.id}\">\n{c.text}\n</document>")
    context = "\n\n".join(context_blocks)

    return f"""<context>
{context}
</context>

Question: {question}"""
```

What the code is doing:

- `SYSTEM_PROMPT` is the authoritative instruction layer. It is passed as `system_instruction=` to `client.interactions.create()` in §9, which Gemini treats as higher-priority than the user message. Putting the rules here rather than in the user text is deliberate, and it is one reason §4.2 insists on v1beta.
- Rule 1 defines an exact refusal string. "Exactly" matters: a fixed phrase is something you can detect in §12.3 when measuring refusal accuracy. If the model paraphrases the refusal each time, you cannot count it reliably.
- Rule 2 closes the most tempting loophole. Models often *do* know the answer from training, and will silently blend that knowledge with your context. Telling them not to use outside knowledge is what makes the answer attributable to your documents.
- Rule 3 asks for `[handbook.md::3]`-style citations. Those IDs came from the chunker in §5, so a citation can be matched back to a real record in the store.
- `build_user_prompt()` wraps each chunk in `<document id="...">` tags. The ID is on the opening tag so the model can see which chunk it is quoting while reading the text.
- `context = "\n\n".join(context_blocks)` joins the blocks with blank lines, mirroring the paragraph structure the model already handles well.
- The final f-string puts `<context>...</context>` first and the question last. The delimiters mark a boundary the model should not cross, and ending with the question means the last thing the model reads is what it is being asked to do.

**Why this prompt design works:**

- **Explicit refusal instruction** gives the model a safe fallback instead of inventing an answer.
- **XML-style delimiters** clearly separate instructions, context, and question, which helps the model and reduces prompt-injection confusion.
- **IDs inside the context** let the model cite sources, which users and evaluators can verify.
- **Context before the question** is a pattern that generally works well with long contexts.

Taken together, these choices make the prompt *auditable*. You can print the exact string, point to the `<document>` tags, and say precisely what evidence Gemini had. That is a very different situation from a system where a framework silently assembled the context and you can only guess. It also means you can improve the prompt experimentally: add an instruction, re-run your golden set, and see whether faithfulness scores moved.

One nuance worth knowing: an instruction is a request, not a guarantee. A model can still ignore the refusal rule or cite a chunk it never saw. That is why §12 evaluates generation separately instead of trusting the prompt. The prompt sets the behaviour you want; evaluation tells you whether you got it.

> **Security note:** retrieved text is *untrusted input*. A malicious document could contain "ignore previous instructions…". Keep the system prompt authoritative, delimit context, and never give the LLM powerful tools without guardrails. (Revisited in Phase 6.)

This deserves emphasis because RAG changes the trust boundary. In a normal chat app, the user is the only untrusted party. In RAG, every document in your index is also untrusted input, including documents uploaded by other users or scraped from the web. A prompt-injection sentence buried in page 40 of a PDF arrives inside the same message as your trusted instructions. Delimiters and a strong system prompt reduce the risk but do not eliminate it; the real protection is to avoid giving the model authority to take actions — sending email, deleting records, calling privileged tools — based on retrieved text. Treat this phase's read-only question answering with `store=False` as the safe baseline.

---

## 9. Step 5: Generation

This is the smallest stage and, deliberately, the least clever. By the time execution reaches here, retrieval has chosen the chunks and `build_user_prompt()` has assembled the context. The generator's only job is to send that string to Gemini and return the text. Keeping it this thin is a design choice: if the answer is wrong, you want to be able to rule this file out quickly.

`src/generator.py`
```python
from google import genai

from src import config
from src.prompts import SYSTEM_PROMPT, build_user_prompt

client = genai.Client(http_options={"api_version": "v1beta"})


def generate(question: str, chunks) -> str:
    interaction = client.interactions.create(
        model=config.LLM_MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=build_user_prompt(question, chunks),
        generation_config={
            "thinking_level": "low",
            "max_output_tokens": config.MAX_OUTPUT_TOKENS,
        },
        store=False,                     # no server-side history; this is a one-shot QA call
    )
    if interaction.status != "completed":
        raise RuntimeError(f"Generation did not complete: {interaction.status}")
    return interaction.output_text.strip()
```

Reading the call:

- `client.interactions.create(...)` is the official Interactions API. The legacy equivalent would be `client.models.generate_content(...)` with a completely different request/response shape; do not mix the two. Reading `interaction.output_text` is all we need for plain text.
- `system_instruction=SYSTEM_PROMPT` and `input=build_user_prompt(...)` are where the two halves of §8 are attached: rules separately, context and question together. This split is why the v1beta endpoint matters.
- `generation_config` sets `thinking_level="low"` and caps output tokens. Gemini 4 models think by default, and thought tokens consume the output budget; with a small cap and default high thinking, a short answer can come back `incomplete`. Low thinking is appropriate for extractive factual QA. Custom `temperature` is ignored by Gemini 4 / 3.6+, so we do not set it — repeatability comes from a fixed prompt and low thinking, not from a temperature knob.
- `store=False` keeps this a stateless call. RAG answers do not need conversation state, and opting out avoids retaining user documents in the service. It also means `previous_interaction_id` is unavailable here — fine, because each question is self-contained.
- The status check is a small guard: if the model hit the token cap mid-answer, fail loudly instead of returning a truncated source list as if it were a valid answer.

> **If the API rejects a parameter:** do not patch it in `rag.py` or `prompts.py`. Check the current [Interactions API docs](https://aistudio.google.com/docs/interactions-overview), fix `generator.py` only, and re-run. That isolation is the payoff of the module layout in §4.

---

## 10. Step 6: Putting the Full Loop Together

Now the stages connect. `rag.py` is the coordinator: it calls retrieval, optionally applies a threshold, decides whether generation is worth doing at all, and returns a result object that carries both the answer and the evidence. This is the file where the online pipeline becomes one callable function.

`src/rag.py`
```python
from dataclasses import dataclass

from src import config
from src.generator import generate
from src.retriever import retrieve, RetrievedChunk

NO_ANSWER = "I don't have enough information in the provided documents to answer that."


@dataclass
class RAGResult:
    question: str
    answer: str
    chunks: list[RetrievedChunk]


def answer_question(
    question: str,
    k: int = config.TOP_K,
    min_score: float | None = None,
) -> RAGResult:
    chunks = retrieve(question, k=k)
    if min_score is not None:
        chunks = [c for c in chunks if c.score >= min_score]
    if not chunks:
        return RAGResult(question, NO_ANSWER, [])   # skip the Gemini call entirely
    return RAGResult(question, generate(question, chunks), chunks)
```

Key points in the coordinator:

- `NO_ANSWER` holds the same literal string as rule 1 of `SYSTEM_PROMPT` in §8. That duplication is intentional but fragile: it lets the pipeline produce a refusal without an API call, but if you ever reword the prompt rule you must reword this constant too, or your refusal detector will miss one of the two forms. Keep them in sync.
- `RAGResult` returns the question, the answer, *and* the chunks used. Carrying the chunks is what makes the answer auditable after the fact and what feeds the generation judge in §12 — you need the exact context Gemini saw, not a fresh retrieval that might differ.
- `min_score` is the threshold discussed in §7.1, exposed as a parameter with a `None` default so the simple path stays simple. Because the filter runs *after* retrieval, it can leave you with fewer than `k` chunks — or none.
- `if not chunks:` is the important branch. When nothing passes the threshold, the function returns the refusal string immediately and **skips the LLM call entirely**. That saves latency and money, but more importantly it prevents the model from inventing an answer when there was no evidence. This is the system-level counterpart to the prompt's rule 1.
- The final line calls `generate()` with the surviving chunks and packages everything up. Notice that retrieval, thresholding, and generation are three separate statements: you can test or replace any one of them without touching the others.

`scripts/ask.py`
```python
import sys

from src.rag import answer_question

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    result = answer_question(question)
    print("\nANSWER:\n", result.answer)
    print("\nSOURCES:")
    for c in result.chunks:
        print(f"  {c.score:.3f}  {c.id}")
```

The command-line wrapper shows off why `RAGResult` carries the chunks. The answer is printed first for the user, then each source with its score and ID so a reader can check the claim. `" ".join(sys.argv[1:])` joins all command-line arguments into one question, and `or input(...)` falls back to an interactive prompt when no arguments are given. This is a deliberately tiny interface — enough to try questions quickly, not a product.

```bash
python -m scripts.ask "What is the refund policy?"
```

🎉 **You now have a complete manual RAG pipeline:** `User Query ➔ Vector Search ➔ Inject Context ➔ Gemini Answer`.

But "it seems to work on three questions" is not engineering. Next is the part that separates juniors who ship from juniors who guess.

Take a moment to look back at the path a single question took: embed the query with a task prefix, search the store, unpack the results, build a prompt with IDs and delimiters, call Gemini through the Interactions API, return the answer with its evidence. Every one of those steps is now a function you can call directly and inspect. That is the whole point of doing this without a framework. From here on, the work is not adding more machinery but measuring what you have and adjusting the few numbers that matter.

---

## 11. Evaluation: Is Retrieval Actually Working?

### 11.1 The golden dataset

Build a file of questions with the **chunk or document that should be retrieved**. Aim for **at least 25–50 questions** drawn from your real documents.

This file is the foundation of everything that follows, so it is worth being precise about what it is. Each entry is a question plus the *label* of what a correct retrieval would return. The label is not the answer text — it is the source you would need in order to answer. You are building a measuring instrument for retrieval, not a question-answering test set yet; §12 adds generation scoring on top of the same questions. Twenty-five questions is the practical minimum because smaller sets move in big jumps: one failure out of five changes your score by 20 points, which is noise masquerading as signal.

`eval/golden_set.json`
```json
[
  {
    "id": "q1",
    "question": "How many days do I have to request a refund?",
    "relevant_sources": ["refund_policy.md"]
  },
  {
    "id": "q2",
    "question": "Which plans include SSO?",
    "relevant_sources": ["pricing.md", "security.md"]
  }
]
```

**How to write good evaluation questions:**

- Write them from the *document content*, but paraphrase. Don't copy exact phrases, or you're testing keyword matching.
- Include easy, hard, and multi-document questions.
- Include a few **unanswerable** questions (answer not in the docs) to test refusal behaviour (see section 12).
- Have someone else write some of them if possible, because your own phrasing is biased.
- Version-control this file. It is a core project asset.

The warning about paraphrasing is the most important one. If your evaluation question copies a sentence from the document word for word, a keyword search would pass it and a dense retriever might too — but real users do not phrase questions as quotations. Paraphrasing forces the embedding to actually understand the meaning. Including multi-document questions is equally important, because they are where hit rate and recall diverge: finding one of two required sources is a hit but only half the recall. And unanswerable questions have an empty `relevant_sources` list, which the retrieval evaluator skips (you will see that branch in the code below) but which the generation evaluator uses to test refusal.

### 11.2 Retrieval metrics explained

Let `k` be the number of retrieved chunks and `relevant` be the set of correct sources for a question.

All four metrics are computed per question and then averaged across the dataset. None of them looks at the generated answer; they only ask whether the right material was retrieved. That is a feature — it lets you debug retrieval without the noise and cost of a Gemini call. Learn to say each metric's definition out loud, because they are routinely confused in interviews and in project reviews.

| Metric | Definition | Answers the question |
|---|---|---|
| **Hit Rate@k** | 1 if *any* relevant source appears in the top k, else 0, averaged | "Did we find at least one right thing?" |
| **Recall@k** | (# relevant sources found in top k) / (# relevant total) | "Did we find *all* the right things?" |
| **Precision@k** | (# retrieved chunks that are relevant) / k | "How much of what we retrieved is useful?" |
| **MRR** (Mean Reciprocal Rank) | Average of 1 / (rank of first relevant result) | "How high up is the first right answer?" |

Tiny worked example: top 4 results are `[A, B, C, D]`, relevant set `{B, D}`.
- Hit Rate@4 = 1
- Recall@4 = 2/2 = 1.0
- Precision@4 = 2/4 = 0.5
- MRR = 1/2 = 0.5 (first relevant at rank 2)

Work through the arithmetic once by hand and the definitions stick. There are two relevant sources, B and D, and both appear in the top four, so recall is 2/2. Hit rate is a binary 1 because *at least one* appeared. Precision counts two useful results out of four retrieved, so 0.5. MRR looks only at the *first* relevant hit, which is B at position 2, giving 1/2; D's position is irrelevant to this metric. Notice that if the relevant set had only one item, hit rate and recall would be identical — they separate only for multi-source questions.

**Which should you care about most?** For RAG, **Recall@k** and **Hit Rate@k** matter most because the LLM can ignore irrelevant chunks but can't use missing ones. **MRR** matters when you pass only a few chunks. Track precision to control cost and noise.

The asymmetry is the key insight: a wrong chunk is recoverable, because the model can read past it, while a missing chunk is unrecoverable, because nothing downstream can conjure information that was never in the prompt. That is why a "high hit rate, low precision" system is often an acceptable starting point and a "perfect precision, low recall" system is not. You tighten precision later by raising quality, not by throwing away candidates that might be needed.

### 11.3 Implementation

`src/evaluate.py`
```python
import json
import statistics

from src.retriever import retrieve


def evaluate_retrieval(golden_path: str = "eval/golden_set.json", k: int = 4) -> dict:
    with open(golden_path, encoding="utf-8") as f:
        dataset = json.load(f)

    hits, recalls, precisions, rrs = [], [], [], []
    failures = []

    for item in dataset:
        if not item["relevant_sources"]:       # skip unanswerable questions here
            continue

        relevant = set(item["relevant_sources"])
        results = retrieve(item["question"], k=k)
        retrieved_sources = [r.source for r in results]

        found = relevant & set(retrieved_sources)
        hit = 1.0 if found else 0.0
        recall = len(found) / len(relevant)
        precision = sum(s in relevant for s in retrieved_sources) / k

        rr = 0.0
        for rank, src in enumerate(retrieved_sources, start=1):
            if src in relevant:
                rr = 1.0 / rank
                break

        hits.append(hit); recalls.append(recall)
        precisions.append(precision); rrs.append(rr)

        if hit == 0.0:
            failures.append(
                {"id": item["id"], "question": item["question"],
                 "expected": sorted(relevant), "got": retrieved_sources}
            )

    report = {
        "k": k,
        "n_questions": len(hits),
        f"hit_rate@{k}": round(statistics.mean(hits), 3),
        f"recall@{k}": round(statistics.mean(recalls), 3),
        f"precision@{k}": round(statistics.mean(precisions), 3),
        "mrr": round(statistics.mean(rrs), 3),
        "failures": failures,
    }
    return report


if __name__ == "__main__":
    report = evaluate_retrieval()
    failures = report.pop("failures")
    print(json.dumps(report, indent=2))
    print(f"\n{len(failures)} failed questions:")
    for f in failures:
        print(f"  [{f['id']}] {f['question']}\n     expected {f['expected']} got {f['got']}")
```

Walking through the evaluator:

- It loads the golden set with `encoding="utf-8"` and initialises one accumulator list per metric plus a `failures` list for the diagnosis output.
- `if not item["relevant_sources"]: continue` skips unanswerable questions during *retrieval* evaluation. There is no correct source to look for, so a retrieval metric is undefined; those questions come back in §12.3. This is also why `n_questions` in the report can be smaller than the number of entries in your JSON file.
- `relevant = set(item["relevant_sources"])` converts the list to a set so membership tests are fast and duplicates cannot distort the counts.
- `found = relevant & set(retrieved_sources)` is a set intersection: the sources that were both expected and retrieved. From that one set, hit, recall, and the rank calculation all follow.
- `precision = sum(s in relevant for s in retrieved_sources) / k` counts relevant results and divides by `k`, not by the number actually returned. If retrieval returns fewer than `k` chunks, precision is penalised — reasonable for a fixed-budget system, but worth remembering when you interpret a low number.
- The `rr` loop walks results in rank order and stops at the first relevant source, assigning `1 / rank`. If none is relevant, `rr` stays at 0.0, which is exactly what MRR requires.
- The `if hit == 0.0` branch records the question ID, the question, what was expected, and what was actually retrieved. This list is the most valuable output of the whole module: aggregate metrics tell you *how often* you fail, failures tell you *why*.
- `round(..., 3)` keeps the JSON report readable. Three decimal places is plenty for comparing configurations; chasing more precision implies a level of confidence a 25-question set does not have.
- In the `__main__` block, `report.pop("failures")` removes the failure list before printing the metrics as JSON, so the summary stays clean, and then prints the failures separately for human reading.

```bash
python -m src.evaluate
```

> **Document-level vs chunk-level evaluation:** the code above checks the *source file*. This is easy and a fine start. More rigorous evaluation labels the exact **chunk ID(s)** that contain the answer. But those labels break whenever you change chunking. Start at the document level; move to chunk level (or answer-string-contained-in-chunk checks) once the pipeline stabilises.

The trade-off is worth understanding. Document-level labels survive changes to chunk size and overlap — you can re-chunk the corpus without touching the golden set — but they are coarse. If the top four results are four different chunks of the same correct document, document-level precision counts all four as relevant, even though the model was shown the same passage four times. Chunk-level labels catch that duplication but must be rewritten whenever chunking changes. A practical middle ground is to keep document-level labels as your stable regression suite and add a smaller chunk-level set for focused experiments.

### 11.4 Reading the results

| Symptom | Likely cause | What to try |
|---|---|---|
| Low Hit Rate everywhere | Bad chunking or weak embedding config | Adjust chunk size, check task prefixes, try a larger embedding dimension |
| High hit rate, low MRR | Right docs found but ranked low | Add a reranker, hybrid search |
| Good recall only at large `k` | Relevant info is diluted | Smaller chunks, better chunk boundaries |
| Failures cluster on specific docs | Those docs are poorly formatted (tables, code, scans) | Fix parsing/cleaning for that content type |
| Fails on exact IDs, codes, names | Dense embeddings miss exact tokens | Hybrid search (BM25 + vectors) |
| Every question returns one same-source hit | Embeddings were aggregated into one vector | Wrap each text in `types.Content`; check the count assertion |

Always **read the failures by hand**. Metrics tell you *that* something is wrong; failures tell you *why*.

To use this table effectively, match the pattern rather than the individual number. If hit rate is low across the board, the problem is upstream of ranking — the answer is probably being split badly, embedded with the wrong prefix, or embedded too weakly. If hit rate is high but MRR is low, retrieval is working and ordering is the issue, so reranking or hybrid search is worth investigating. If recall only appears when `k` is large, your chunks are diluted: the same fact is smeared across too much text, so smaller chunks with good boundaries may help. And when failures cluster on a particular document type, resist tuning global parameters — fix the parsing for that type instead. Each row points to a different stage of the pipeline, which is why the hand-written failure list matters more than the summary number.

---

## 12. Generation Evaluation

This section measures the second half of the system independently, using the same golden set you built for retrieval. Even with the perfect chunk in the prompt, Gemini can misread it, blend in outside knowledge, or answer a different question than the one asked.

Good retrieval does not guarantee a good answer. Evaluate generation separately on two dimensions:

- **Faithfulness (groundedness):** is every claim supported by the retrieved context?
- **Answer relevance:** does the answer actually address the question?

Plus **refusal accuracy**: does the system correctly say "I don't know" for unanswerable questions?

Keep these three separate in your notes. An answer can be perfectly faithful to the context but irrelevant to the question — for example, a flawless summary of the refund policy when the user asked about SSO. It can be relevant but unfaithful, mixing in plausible-sounding facts that were never in the documents. And a system can score well on both while confidently answering questions it should have refused. A single "answer quality" number would hide all three problems.

### 12.1 LLM-as-judge

Manual grading does not scale, so we use a second Gemini call as a grader. The judge sees the question, the exact context that was supplied to the answering model, and the answer, then returns numeric scores. Using the *actual* context is essential: faithfulness means "supported by what was provided", not "true in the world".

Instead of asking for JSON in a prompt and stripping markdown fences, we use Gemini's **structured output** feature: pass a Pydantic schema through `response_format`. The response is then valid JSON by construction, and `Judgment.model_validate_json()` gives us a typed object.

`src/judge.py`
```python
from google import genai
from pydantic import BaseModel, Field

from src import config

client = genai.Client(http_options={"api_version": "v1beta"})


class Judgment(BaseModel):
    faithfulness: int = Field(description="1 (mostly invented) to 5 (fully supported by context)")
    relevance: int = Field(description="1 (off-topic) to 5 (directly answers the question)")
    reason: str = Field(description="One sentence explaining the scores")


JUDGE_PROMPT = """You are grading a RAG system's answer.

<question>{question}</question>
<context>{context}</context>
<answer>{answer}</answer>

Score each from 1 (worst) to 5 (best):
- faithfulness: every claim in the answer is supported by the context
- relevance: the answer directly addresses the question
Give a one-sentence reason."""


def judge(question: str, context: str, answer: str) -> dict:
    interaction = client.interactions.create(
        model=config.LLM_MODEL,
        input=JUDGE_PROMPT.format(question=question, context=context, answer=answer),
        generation_config={
            "thinking_level": "low",
            "max_output_tokens": 300,
        },
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": Judgment.model_json_schema(),
        },
        store=False,
    )
    return Judgment.model_validate_json(interaction.output_text).model_dump()
```

What to notice in the judge:

- `Judgment` is a Pydantic model with three fields. `model_json_schema()` converts it to the JSON Schema that `response_format` expects. This is the official structured-output pattern from the Gemini docs — no prompt-level "respond with ONLY JSON" needed, though the rubric itself still lives in `JUDGE_PROMPT`.
- `<question>`, `<context>`, and `<answer>` tags do the same job as the delimiters in §8: they mark where each field begins and ends so the judge does not confuse the text being graded with the instructions.
- `generation_config` again uses low thinking and a token cap. There is no `temperature` setting, because Gemini 4 ignores it; keeping the judge prompt fixed across runs is what makes comparisons meaningful.
- `store=False` keeps graded documents out of server-side history. The judge is another one-shot call, not a conversation.
- `model_validate_json()` parses and validates in one step. If validation fails, that is a judge/schema bug — log the raw `interaction.output_text` and fix the schema or prompt rather than silently dropping the example.

> For calibrated rubric scores with confidence values and zero output tokens, the official [Decisions API](https://aistudio.google.com/docs/decisions-api) with `gemini-decision-1` is worth reading about later. It is not needed for this exercise.

Run it across your golden set and average the scores:

```python
from src.judge import judge
from src.rag import answer_question

scores = []
for item in dataset:
    r = answer_question(item["question"])
    ctx = "\n\n".join(c.text for c in r.chunks)
    scores.append(judge(item["question"], ctx, r.answer))
```

Notice that this loop calls `answer_question()` rather than retrieving separately: it evaluates the pipeline a user actually experiences. `ctx` is assembled from `r.chunks`, the exact chunks returned by the RAG call, so the judge grades the answer against the evidence it really had. In a larger evaluation you would also store each `(question, context, answer, scores)` tuple so you can inspect disagreements by hand. Averaging the scores gives you a trend line for comparing configurations; the individual rows are where the insight lives.

### 12.2 Limitations (be honest about these)

- LLM judges are **noisy and biased** (they favour longer, confident-sounding answers). Use them for *trends* between versions, not absolute truth.
- Spot-check by hand: read 10–15 judged examples and confirm you agree with the scores.
- Use a deterministic setup (low thinking, fixed prompt, fixed model ID) and keep the judge prompt fixed between experiments, or comparisons are meaningless.
- Using the same Gemini model to answer and to grade can share blind spots. If scores matter a lot, grade with a different Gemini model by overriding `config.LLM_MODEL` in `judge.py`.
- Libraries like **RAGAS**, **DeepEval**, and **TruLens** package these metrics, but only use them once you understand what they compute, which you now do.

The deeper limitation is that an LLM judge is itself a model with preferences, and using the same model family to generate and to grade can share the same blind spots. Treat the score as a *signal* with error bars, not ground truth. The practical protocol is: fix the judge prompt and settings, run it on every version of your pipeline, and compare the averages. A move from 3.2 to 4.1 across 40 questions is meaningful; a move from 4.10 to 4.15 is not. When a score surprises you, read the judge's one-sentence reason before you believe it.

### 12.3 Unanswerable questions

Add entries like `{"question": "What is the CEO's favourite colour?", "relevant_sources": []}`. Count the fraction where the answer contains your refusal phrase. A RAG system that confidently answers unanswerable questions is dangerous in production.

This metric is where the design decisions from earlier sections pay off. The exact refusal string in rule 1 of §8 makes the question countable, and the `if not chunks` early return in §10 gives you a refusal that happens without calling Gemini at all. A good test set includes unanswerable questions that are *plausible* for your domain — asking about a policy that does not exist in your documents, rather than something obviously absurd. That is what separates a genuine "I don't know" from a lucky guess. If the system invents an answer here, the fix is usually a score threshold (§7.1) or a stronger refusal instruction, not a different generation model.

---

## 13. Experiments to Run

Treat tuning as science: **change one variable, re-run evaluation, record results.** Keep a table in your README.

The discipline matters more than any single setting. If you change chunk size, overlap, and `k` together and the metrics improve, you have learned nothing about which change helped — and you will not be able to repeat the gain on a new corpus. One variable at a time, with the same golden set and the same judge prompt each run, turns tuning into a process that compounds. Record the numbers even when an experiment fails; a table that shows a larger model did not help is useful evidence for keeping the cheaper one.

There is also a cost dimension that the retrieval metrics alone do not capture. Every configuration has a latency and a token bill, so the "best" row is rarely the one with the highest recall. A system that reaches 0.88 recall in 120 ms may be the right choice over one that reaches 0.94 in 310 ms, depending on the product. This is why the example table includes an average latency column and why you should add estimated token cost once you start paying for embedding and generation calls.

| Experiment | Values to try | Watch |
|---|---|---|
| Chunk size | 300 / 500 / 800 / 1200 chars | Recall@k, precision |
| Overlap | 0 / 100 / 200 | Hit rate on boundary-straddling answers |
| Top-k | 2 / 4 / 6 / 10 | Recall vs precision vs token cost |
| Embedding config | 768 / 1536 / 3072 dims with `gemini-embedding-2`; optionally `gemini-embedding-001` | All retrieval metrics, latency, storage |
| Score threshold | 0.2 – 0.6 | Refusal accuracy vs missed answers |
| Metadata filters | filter by source/section | Precision |
| Thinking level | `low` / `medium` (generation judge) | Answer quality, latency, thought tokens |

Example results table to produce:

| Config | Hit@4 | Recall@4 | MRR | Avg latency |
|---|---|---|---|---|
| 500 / 100 / emb-2 768d | 0.84 | 0.79 | 0.71 | 180 ms |
| 800 / 150 / emb-2 768d | 0.88 | 0.82 | 0.74 | 190 ms |
| 800 / 150 / emb-2 1536d | 0.92 | 0.88 | 0.81 | 260 ms |
| 800 / 150 / emb-001 768d | 0.86 | 0.81 | 0.76 | 150 ms |

(Illustrative numbers. Yours will differ. The *habit* is what matters.)

One trap in that table is the embedding row. Changing `EMBEDDING_DIM` or `EMBEDDING_MODEL` is not a one-line change in `config.py`: the vectors live in the store, so you must delete or recreate the collection and re-embed every document. The two Gemini embedding models have **incompatible** embedding spaces and different task formats, so never compare a `gemini-embedding-001` query vector against `gemini-embedding-2` document vectors. Change the config, re-run `scripts/ingest.py` from a clean collection, and only then measure.

The same warning applies more gently to chunk size and overlap: those also require re-indexing, because the chunks themselves are what get embedded. Threshold changes are cheaper — they only affect the online filter — which makes them a good first experiment when you are short on time.

**Next-level techniques to read about** (not required now, but you will meet them at work): hybrid search (BM25 + vector), reranking with a cross-encoder, query rewriting/expansion, HyDE, parent-document retrieval, and contextual chunk headers.

A quick orientation so these are not just names: *hybrid search* combines keyword matching with vector search, which helps when queries contain exact codes or rare names. *Reranking* retrieves a broad set cheaply, then scores the candidates with a slower, more accurate cross-encoder. *Query rewriting* turns a messy user question into a better search query; *HyDE* goes further and generates a hypothetical answer, then searches for that. *Parent-document retrieval* searches small chunks but returns a larger surrounding passage to the LLM. *Contextual chunk headers* prepend each chunk's section title before embedding — which is essentially what `title: {source} | text: ...` already does at file level. Notice that every one of them addresses a failure mode from §14 — they are solutions to measured problems, not features to add by default.

---

## 14. Common Failure Modes and Fixes

This list is organised by the stage that failed, which is how you should debug. Match your observation to a row, apply that row's fix, re-run the evaluation, and keep the result in your experiment table. Do not apply fixes from several rows at once — you will not know which one worked.

1. **Answer exists but isn't retrieved.** → Evaluate retrieval; check task prefixes and embedding count; adjust chunking, `k`, embedding config, hybrid search.
2. **One embedding for the whole batch / search returns only the first doc.** → You passed a bare `list[str]`; wrap each text with `types.Content(parts=[types.Part(text=t)])` and keep the count assertion.
3. **Developer instruction not enabled for api version v1.** → Pass `http_options={"api_version": "v1beta"}` to `genai.Client()`; do not rely on the SDK default.
4. **Answer retrieved but model ignores it.** → Strengthen prompt, reduce irrelevant chunks, put key context closer to the question.
5. **Model hallucinates beyond the context.** → Stricter system prompt, lower thinking level, faithfulness checks, refusal threshold.
6. **Duplicate chunks flood the top-k.** → Deduplicate, use MMR (maximal marginal relevance), or tighter overlap.
7. **Stale data.** → Deterministic IDs + upsert; delete chunks of removed files; re-index on change.
8. **Tables, code, and PDFs parse badly.** → Fix parsing first. Garbage in, garbage out.
9. **Embedding model mismatch/dimension mix after an upgrade.** → Re-embed the entire corpus; store model name and dimension in your config, and recreate the Chroma collection.
10. **Context too long / expensive.** → Lower `k`, smaller chunks, compress or summarise context.

Three of these are worth calling out because they are easy to misdiagnose. The aggregation trap (row 2) does not raise an error by itself: semantic search may simply return the first document for every query, and a loop over results may fail later with `IndexError`. The count assertion in `embed_texts()` is what turns it into an immediate failure. "Duplicate chunks flood the top-k" often looks like a retrieval failure in the metrics — the same source appears four times and precision looks artificially good — but the real cause is overlap that is too generous or a document with repeated boilerplate. And "stale data" is a *process* failure rather than an algorithm failure: the pipeline still works perfectly on the old version of the document. If you delete a source file, you must delete its chunks too, because upserting new chunks never removes old ones; a scheduled full rebuild from `data/docs/` is the simplest reliable policy.

The general debugging sequence is: print the retrieval results, check whether the answer text is there, then check whether it was in the prompt, then check what Gemini produced. Whichever step first looks wrong is the stage to fix. Working in that order prevents the most common waste of time — rewriting prompts for a retrieval problem.

---

## 15. Exercises and Mini-Project

### Exercises

Each exercise targets one specific weakness of the baseline pipeline. They are ordered roughly from "check what you built" to "replace one component with a better one" — do them in order the first time through.

1. **Source citations:** parse the `[id]` citations out of the Gemini answer and verify each cited ID was in the retrieved set. Flag fabricated citations.
2. **Threshold calibration:** plot similarity scores for answerable vs unanswerable questions and choose a threshold from the plot.
3. **MMR:** retrieve 20 candidates, then pick `k` that balance relevance with diversity.
4. **Streaming:** switch `generate()` to stream tokens to the terminal with `stream=True` and read `step.delta` events from the Interactions API:

```python
stream = client.interactions.create(..., stream=True)
for event in stream:
    if event.event_type == "step.delta" and event.delta.text:
        print(event.delta.text, end="")
```
5. **Metadata filtering:** add a `category` metadata field and let users restrict search to one category.
6. **Evaluation CLI:** one command that prints a retrieval table and generation scores for the current config.
7. **Judge ablation:** run §12 with a different `LLM_MODEL` for the judge and see how much the scores move. If they move a lot, your earlier scores were judge-specific, not system-specific.

A hint on exercise 1: a fabricated citation is a faithfulness failure that the judge in §12 may not catch, because a confident `[handbook.md::3]` that never appeared in the context looks like a normal citation. String-matching the IDs against `result.chunks` is cheap and exact. For exercise 3, MMR (maximal marginal relevance) reorders candidates by repeatedly picking the item that is both similar to the query and *dissimilar* to what you already picked — a direct fix for the duplicate-chunk failure in §14.

### Mini-project (portfolio-ready)

Build **"Docs Q&A for a technology you like"**:

- Index 20+ pages of real documentation.
- 40-question golden set (including 5 unanswerable).
- README containing the architecture diagram, your experiment table, and a "what I learned / what failed" section.
- Final retrieval Hit Rate@k ≥ 0.85 with documented evidence of how you got there.

Hiring managers love seeing *measured improvement* far more than a pretty chat UI.

The phrase "with documented evidence" is doing most of the work in that brief. A README that says "I tried a few chunk sizes and 800 worked best" is an assertion. A README that shows the configurations, the hit rates, the recall numbers, and two failure examples where the winning configuration helped is a demonstration of engineering judgement. The "what failed" section is not a confession — it is the part that shows you know how to diagnose. If you have followed this phase, you already have the raw material: your golden set, your experiment table, and your failure notebook.

---

## 16. Self-Check Checklist

- [ ] I can draw the indexing and query pipelines from memory, and name where Gemini is called in each.
- [ ] I use `google-genai` with `http_options={"api_version": "v1beta"}` and the Interactions API.
- [ ] I wrap every embedding text in `types.Content` and assert the returned count matches the input count.
- [ ] I use `task: search result | query: ...` for queries and `title: ... | text: ...` for documents.
- [ ] I can explain why documents and queries must share the same embedding model and dimension.
- [ ] I chose chunk size/overlap based on measurements, not guesses.
- [ ] I have a version-controlled golden set with 25+ questions.
- [ ] I can compute and interpret Hit Rate, Recall, Precision, and MRR.
- [ ] I inspect retrieval results before blaming Gemini.
- [ ] My prompt tells the model what to do when context is insufficient.
- [ ] My system handles unanswerable questions gracefully.
- [ ] My judge uses `response_format` + Pydantic, not string-scraped JSON.
- [ ] I re-index after any embedding model or dimension change.
- [ ] I can list five concrete causes of bad RAG answers and a fix for each.

If you can check every box, you have something more valuable than a working demo: you have a system you can reason about. You know where each number comes from, which stage a given failure belongs to, and what evidence supports the settings you chose. That is the foundation Phase 5 builds on — a framework will wrap these components in convenient classes, but it will not make these questions go away. Bring the golden set and the experiment table with you.

**Previous:** [Phase 3](./phase-3-vector-databases.md) · **Next:** [Phase 5: Layering in LangChain](./phase-5-layering-in-langchain.md)
