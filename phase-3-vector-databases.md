# Phase 3: Vector Databases (Hands-On, No Framework)

## Table of Contents

1. [Why Vector Databases?](#1-why-vector-databases)
2. [How Vector Search Works Under the Hood](#2-how-vector-search-works-under-the-hood)
3. [Choosing a Vector Database](#3-choosing-a-vector-database)
4. [ChromaDB Setup](#4-chromadb-setup)
5. [Core Concepts & Vocabulary](#5-core-concepts--vocabulary)
6. [The Core Task: Embed, Store, Query (Raw Python)](#6-the-core-task-embed-store-query-raw-python)
7. [Understanding Query Results](#7-understanding-query-results)
8. [CRUD Operations](#8-crud-operations)
9. [Metadata Filtering](#9-metadata-filtering)
10. [Who Creates the Embeddings?](#10-who-creates-the-embeddings)
11. [Distance Metrics & Collection Configuration](#11-distance-metrics--collection-configuration)
12. [Building a Real Ingestion Pipeline](#12-building-a-real-ingestion-pipeline)
13. [Idempotent Ingestion & Updating Data](#13-idempotent-ingestion--updating-data)
14. [Evaluating Retrieval Quality](#14-evaluating-retrieval-quality)
15. [Pinecone (Managed Cloud Vector DB)](#15-pinecone-managed-cloud-vector-db)
16. [Other Vector Stores (Awareness)](#16-other-vector-stores-awareness)
17. [Capstone Project: Knowledge Base CLI](#17-capstone-project-knowledge-base-cli)
18. [Troubleshooting & Common Mistakes](#18-troubleshooting--common-mistakes)
19. [Exercises](#19-exercises)
20. [Phase 3 Checklist & Interview Questions](#20-phase-3-checklist--interview-questions)

---

## 1. Why Vector Databases?

Phase 2 ended with a working semantic search engine: text in, vectors out, cosine similarity, top-k results. It worked, and it lived entirely in memory. This phase starts by asking what breaks when that same idea meets a real knowledge base — millions of chunks, files that change, several users searching at once, and a process that restarts every time you run it.

A vector database is not a smarter model and it does not create meaning. It is a purpose-built store for the vectors an embedding model already produced, with an index that answers "which of these are closest?" without touching every row. The math is the math you already wrote. What changes is scale, persistence, and the operations around the data.

In Phase 2 you built semantic search with NumPy:

```python
scores = doc_matrix @ query_vec      # compare query against EVERY vector
top = np.argsort(-scores)[:k]
```

Read those two lines carefully. `doc_matrix @ query_vec` is one matrix multiplication that produces a similarity score for every document at once, and `np.argsort(-scores)[:k]` sorts those scores descending and takes the first `k`. It is exact, it is about four lines of code, and it is the mental model for everything that follows. It is also O(N·d) work per question: one million 768-dimensional chunks means roughly 768 million multiply-adds before you even sort. That is fine for a demo and painful for a production service.

That works great for hundreds or thousands of chunks. It breaks down when:

| Problem | Brute-force NumPy | Vector database |
|---|---|---|
| **Scale** (millions of vectors) | Compares against all vectors → slow | Approximate indexes (HNSW, IVF) → milliseconds |
| **Persistence** | Re-load / re-embed on each run | Data saved on disk / in cloud |
| **Metadata filtering** | Manual code | Built-in `where` filters |
| **Updates/deletes** | Rebuild arrays | Upsert/delete by ID |
| **Concurrency/multi-user** | DIY | Server handles it |
| **Memory** | Everything in RAM | Disk-backed / managed |

Each row is an engineering trade-off, not a feature checklist. Scale forces an index because scanning everything is too slow. Persistence matters because re-embedding a corpus on every run costs time and API money. Metadata filtering moves "only billing docs from 2025" out of your Python code and into the query itself. Updates and deletes become record operations keyed by ID instead of array surgery. Concurrency and memory are the quiet ones: a database serves many readers and can keep data on disk, while your NumPy array lives in one process and wants to fit in RAM.

Notice what is *not* in the table: anything about generating better vectors. A vector database cannot fix a bad embedding model, a wrong task type, or badly chunked documents. It can only search the space you give it.

A **vector database** stores vectors alongside their original text and metadata, and answers: *"Which stored vectors are closest to this query vector?"* efficiently.

That definition has three parts worth separating. The vectors are the searchable representation. The original text is what you show the user or hand to an LLM, because a vector by itself is not readable. The metadata is how you constrain and attribute results. Keeping all three together in one record is the whole point: retrieval gives you back a chunk you can actually use.

**Where it fits in the RAG architecture**

The diagram shows two different job modes that share one store. Ingestion is offline and write-heavy: clean documents, split them, embed them as *documents*, and load them into the database. Querying is online and latency-sensitive: embed the question as a *query*, ask for the nearest chunks, then pass those chunks to a model. The same store sits in the middle of both, but the embedding step on the left and the right is deliberately configured differently — that asymmetry is covered in §6 and §10.

```
INGESTION (offline)
  documents → clean → chunk → embed (RETRIEVAL_DOCUMENT) → [ VECTOR DB ]

QUERY (online)
  question → embed (RETRIEVAL_QUERY) → [ VECTOR DB ] → top-k chunks → LLM prompt → answer
                                       ▲ you are here (Phase 3)
```

The diagram has one more lesson: Phase 3 stops at the arrow that says "top-k chunks". It does not generate an answer. Retrieval quality is something you can measure on its own, which is exactly why §14 exists. Phase 4 will pick up from here and connect these chunks to a language model.

### What "vector database" means in this phase

Here, a vector database means two things working together: a **storage layer** that keeps each chunk's ID, text, vector, and metadata, and an **index** that makes nearest-neighbour lookup fast. Chroma gives you both in a local folder. Pinecone gives you both as a managed service. Everything else in the ecosystem is a variation on that pair.

It also means a set of habits: embed with the same model and dimension on both sides, treat the collection as a configuration boundary, use IDs as the unit of updates, filter with metadata rather than post-processing in Python, and measure retrieval before you add a chat model. A framework can hide these later; it cannot make them unnecessary.

### How to study this phase

- **Build both paths.** Run the tiny `core_task.py` first, then build the file-based pipeline. The small script makes the mechanics visible; the pipeline makes them realistic.
- **Inspect the raw result object.** Print `res.keys()`, print the nested lists, and look at actual distances. Most confusion in this phase comes from forgetting that `query()` returns batches of results.
- **Change one variable at a time.** Metric, dimension, model, chunk size, and task type all move the numbers. Change them one at a time and record what happened.
- **Break things on purpose.** Use the wrong task type, forget a filter, update text without its embedding, and switch to `EphemeralClient`. Seeing the failure makes the rule stick.
- **Keep an evaluation set from day one.** Even five questions are enough to tell you whether a change helped. §14 shows how to turn that into a real metric.
- **Do the capstone.** A working CLI with tests and an evaluation table is the difference between understanding retrieval and being able to demonstrate it.

---

## 2. How Vector Search Works Under the Hood

### 2.1 Exact search (k-NN, "flat" index)

k-NN stands for k nearest neighbours: given a query, return the `k` records with the smallest distance. "Flat" means there is no clever structure — every vector is compared. It is the simplest correct implementation and the one you already wrote in Phase 2, which makes it the reference implementation for everything else in this section.

Compare the query against every vector. 100% accurate, O(N·d) per query. Fine up to ~100k vectors depending on hardware.

The cost has two factors: the number of vectors `N` and the dimension `d`. Doubling either roughly doubles the work. At 100k vectors a flat scan may still be acceptable, especially if you keep the array in memory and use a matrix multiply. At 10 million it is not, even though the code would look identical. Exact search is also how you judge an approximate index: if ANN returns different neighbours than a flat scan on a small corpus, you can see exactly what accuracy you traded away.

### 2.2 Approximate Nearest Neighbor (ANN) search

Approximate does not mean random. ANN indexes organize vectors so that a query can skip most of them, and they usually find the true nearest neighbours. **Recall@k** is the measure: out of the `k` truly closest vectors, what fraction did the index return? A recall of 0.95 means one in twenty true neighbours was missed. For most RAG applications that is an excellent trade, because the LLM receives several chunks and a slightly different set rarely changes the answer.

At scale we trade a tiny amount of accuracy (recall) for massive speed. Main families:

HNSW builds a graph where each vector links to a few nearby vectors, with "express lanes" at upper layers. A query starts at a coarse entry point and greedily walks toward closer nodes, dropping a layer when it cannot improve. It is fast and accurate, but every node stores edges, so memory usage is higher than a flat array.

IVF first clusters the vectors and keeps a list of which vectors belong to each cluster. A query probes only the nearest few clusters. It needs a training step to build those clusters, and its recall depends on how many clusters you probe.

PQ compresses each vector into a short code, so you can hold far more vectors in memory. It is usually combined with IVF rather than used alone. The cost is a small, controlled loss of precision.

You do not need to implement any of these. You do need to recognize the names, because collection settings and documentation will mention them.

| Algorithm | Idea | Notes |
|---|---|---|
| **HNSW** (Hierarchical Navigable Small World) | Multi-layer graph; greedy-walk from coarse to fine layers toward the query | Default in Chroma, Qdrant, pgvector (option). Fast, high recall, memory hungry. |
| **IVF** (Inverted File) | Cluster vectors; search only the nearest clusters | Used in FAISS; needs training step. |
| **PQ** (Product Quantization) | Compress vectors to save memory | Often combined with IVF. |

```
HNSW intuition: like finding a street address
Layer 2 (few nodes):   jump country → country
Layer 1 (more nodes):  jump city → city
Layer 0 (all nodes):   walk door → door
```

The address analogy is worth dwelling on. You do not look at every house on the street when you visit someone; you use country, then city, then street to narrow the search before you read door numbers. HNSW does the same with vector space. The top layer has very few nodes and lets you cross huge distances in one hop; the bottom layer has everything and lets you finish precisely. That is why it is fast even with millions of records — and why it uses more memory than a plain array: those cross-links have to be stored.

### 2.3 Tunable trade-offs

These three knobs pull against each other. Higher recall usually means more work per query (latency) and more index structure (memory). Lower latency usually means fewer candidates examined, which can miss neighbours. Less memory usually means compression or fewer links, which also costs recall. There is no setting that wins all three; there is only a setting appropriate for your data and budget.

- **Recall** (did we find the true nearest neighbors?) vs. **latency** vs. **memory**.
- HNSW parameters like `M`, `ef_construction`, `ef_search`; you rarely tune these as a junior, but you should know they exist.

`M` controls how many neighbours each node links to during construction; more links improve navigation but consume memory. `ef_construction` controls how thoroughly the index is built; higher values produce a better graph but make indexing slower. `ef_search` controls how widely a query searches at runtime; higher values improve recall at the cost of latency. As a junior you will rarely set these by hand, but you should recognise them when a tuning guide mentions them, and you should know that changing them is an index-level decision, not a query-level one.

### 2.4 What a "record" looks like

A record is four fields with four different jobs. `id` is the handle you use to update or delete the row later. `embedding` is what the index searches. `document` is the human-readable text you display or pass to an LLM. `metadata` carries the structured facts you filter on and cite. Keeping them together is what lets one query return a usable answer instead of a bare vector.

```
id         : "handbook-p3-c2"
embedding  : [0.012, -0.044, ... 768 floats]   # Gemini default here: 768 (configurable)
document   : "Refunds are available within 30 days..."
metadata   : {"source": "handbook.pdf", "page": 3, "category": "billing"}
```

Two details to notice. The 768 floats shown here are the dimensionality *configured for this phase*, not Gemini's out-of-the-box 3072 — we ask for 768 explicitly in §4 and §6. And the metadata values are all scalars, which is a Chroma requirement you will meet again in §5 and §12.4.

---

## 3. Choosing a Vector Database

The table is less about features than about who owns the infrastructure and where the data lives. That axis explains most choices. Embedded libraries such as Chroma run inside your process and store files locally, so they are ideal for learning and prototypes. Managed services such as Pinecone remove operations entirely but add a network dependency and a bill. A Postgres extension such as pgvector wins when your application data is already relational and you want vectors in the same transaction. Dedicated engines such as Qdrant, Weaviate, and Milvus win when you need rich filtering, hybrid search, or sharding at large scale.

| Option | Type | Best for | Notes |
|---|---|---|---|
| **ChromaDB** | Embedded / local (also client-server) | Learning, prototypes, small-to-mid apps | `pip install chromadb`, zero infra |
| **Pinecone** | Managed cloud | Production without ops work | Serverless, free tier, namespaces |
| **Qdrant** | Open source (self-host / cloud) | Performance & rich filtering | Rust, great docs |
| **Weaviate** | Open source / cloud | Hybrid search, modules | |
| **Milvus / Zilliz** | Open source / cloud | Very large scale | |
| **pgvector** | PostgreSQL extension | Teams already on Postgres | Keep vectors next to relational data |
| **FAISS** | Library (not a DB) | Research, in-memory ANN | No persistence/metadata out of the box |

FAISS deserves a special mention because it is a library, not a database. It gives you very fast ANN indexes but no record-level persistence, no metadata filter, no upsert-by-ID, and no server. You can build excellent research tooling with it, but you would have to write the surrounding system yourself.

pgvector is the opposite kind of choice: boring and convenient. If users, orders, and permissions already live in Postgres, keeping embeddings there means one fewer service to deploy and the ability to join a vector match against ordinary tables. Dedicated engines become worth their cost when filtering, scale, or hybrid search outgrow what an extension gives you.

**This phase:** Chroma for the main hands-on work (everything stays on your machine), and Pinecone as a cloud comparison. Embeddings are produced separately by the **Gemini API** using `google-genai`; the vector DB only stores and searches the vectors. The *concepts* (collections/indexes, upsert, query, metadata filters) are nearly identical across all of them.

The transferable idea is that the concepts are stable even when the API is not. Collection, index, namespace, upsert, query, filter, distance — every store has versions of these under different names. Once you can explain them here, learning a second store is mostly syntax. The one thing that does *not* transfer is an embedding space: changing the model or its settings means re-embedding, which is why §10 and §11 spend so much time on it.

---

## 4. ChromaDB Setup

### 4.1 Install

The virtual environment is not ceremonial. Chroma's on-disk format and configuration API have changed between releases, and pinning versions in `requirements.txt` is what keeps a project reproducible six months later. Each package has one job: `chromadb` stores and searches, `google-genai` produces embeddings, `python-dotenv` loads the key from `.env`, `numpy` renormalizes the reduced-dimension vectors, and `pypdf` extracts text from PDFs in §12.3.

```bash
mkdir phase3 && cd phase3
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install chromadb google-genai python-dotenv numpy pypdf
pip freeze > requirements.txt
```

Notice what is absent. `tiktoken` and `openai` are not installed because this phase never calls OpenAI and never needs to count tokens itself — the Gemini SDK handles the request, and chunk sizes here are set in characters rather than derived from a tokenizer. Keeping the dependency list small also keeps the number of moving parts small.

`google-genai` is the current Google GenAI SDK. `numpy` is used here to L2-normalize reduced-dimension Gemini embeddings (see §11). `tiktoken` and `openai` are deliberately not needed.

`.env`:

```env
# Create a key at https://aistudio.google.com/apikey
GEMINI_API_KEY=AIza...
EMBEDDING_MODEL=gemini-embedding-001
EMBED_DIMENSIONALITY=768
```

Never put the key in a `.py` file. Keeping it in `.env` (and adding `.env` to `.gitignore`) means you can share the project without sharing credentials. The other two variables are not secrets; they are there so you can change the model and dimensionality in one place instead of editing every module.

`genai.Client()` reads `GEMINI_API_KEY` from the environment automatically. To be explicit you can also pass `genai.Client(api_key=os.environ["GEMINI_API_KEY"])`. If you edit `.env`, restart Python so `load_dotenv()` re-reads it.

`load_dotenv()` reads the file once, when the module is imported. If you change `.env` while a Python process is running, that process will not see the new value — restart it. A surprising number of "my key does not work" debugging sessions are really stale environment variables.

### 4.2 Client types

Pick the client by asking where the data needs to live. `EphemeralClient` is for tests and quick experiments where losing data on exit is the point. `PersistentClient` is the default for this phase: the folder you pass becomes the database. `HttpClient` is for when a separate server process owns the data and several services need to share it. You can change clients later by changing one line, but you cannot move data between them automatically — a folder created by `PersistentClient` stays a folder.

```python
import chromadb

# 1) In-memory: data disappears when the script ends (great for tests/experiments)
client = chromadb.EphemeralClient()

# 2) Persistent: saved to disk in the folder you choose (use this for most work)
client = chromadb.PersistentClient(path="./chroma_db")

# 3) Client/server: connect to a Chroma server (for multi-service deployments)
# client = chromadb.HttpClient(host="localhost", port=8000)
```

Add `chroma_db/` to `.gitignore`.

The database files are generated artifacts. Committing them bloats the repository and can embed outdated vectors that no longer match your documents. Commit the code and the document sources instead, and let ingestion rebuild the store.

### 4.3 Smoke test

Before combining two systems, prove each one works alone. The first half talks to Chroma — version, collection list, heartbeat — and confirms that the local library can start and answer basic questions. The second half talks to Gemini and prints the length of one real embedding. If this script fails, you know which side to debug instead of guessing inside a larger pipeline.

```python
import chromadb
from google import genai

client = chromadb.PersistentClient(path="./chroma_db")
print("Chroma version:", chromadb.__version__)
print("Collections:", client.list_collections())
print("Heartbeat:", client.heartbeat())

# Gemini side: make sure the key and model work before building anything
gemini = genai.Client(http_options={"api_version": "v1beta"})
result = gemini.models.embed_content(
    model="gemini-embedding-001",
    contents="connection test",
)
print("Gemini vector length:", len(result.embeddings[0].values))   # 3072 by default
```

The 3072 printed here is the model's full output size. Later we request 768 with `output_dimensionality`; both are valid, and the choice must be recorded in the collection because every query must match it. The `v1beta` API version in this smoke test is included because embedding endpoints are sometimes exposed on the beta surface before the stable one. `core_task.py` uses the plain client. If one of them returns `404 model_not_found`, try the other form before assuming the model name is wrong.

---

## 5. Core Concepts & Vocabulary

These eight terms are not vocabulary for its own sake — each one maps onto a concrete argument or object you will use in the next ten sections. Confusing a collection with a client, or a document with an embedding, produces code that runs and results that make no sense, so it is worth being precise now.

| Term | Meaning |
|---|---|
| **Client** | Connection to the database (Chroma client / `genai.Client()`) |
| **Collection** | A named group of records (like a table); all vectors in one collection should come from the **same embedding model**, dimension, and task-type strategy |
| **ID** | Unique string for each record |
| **Document** | The original text of the chunk |
| **Embedding** | The vector for that text (`embedding.values` in the Gemini SDK) |
| **Metadata** | Dict of simple values (str, int, float, bool) attached to a record, used for filtering and citations |
| **Distance** | Numeric "farness" between query and record (lower = closer in Chroma) |
| **Upsert** | Insert if new, update if the ID exists |

Read the table as a data model. A **client** connects, a **collection** groups records and fixes their configuration, and each **record** has an ID, a vector, the original text, and metadata. That separation is what makes the rest of the phase possible: the vector answers similarity, the document answers "what do I show?", and metadata answers "is this record even eligible?". A **distance** is what the index computes; an **upsert** is how you write without creating duplicates.

Chroma metadata values must be **scalars** (`str`, `int`, `float`, `bool`); nested dicts/lists are not allowed directly. Flatten them or store as JSON strings.

Scalar means one simple value per field. If you need to filter on something nested, flatten it into separate fields (`author`, `year`, `language`) or store a JSON string when you only need to read it back, not filter on it. Chroma rejects `None` as well, so omit a key rather than setting it to null — you will see that again in `build_chunks` in §12.4.

The difference between `add` and `upsert` is also worth fixing in your mind now. `add` treats a duplicate ID as an error; `upsert` overwrites the whole record at that ID. Overwrite includes the vector and metadata, so an upsert with a partial metadata dict can silently drop fields you meant to keep.

---

## 6. The Core Task: Embed, Store, Query (Raw Python)

> **Task from the roadmap:** write raw Python code to embed text snippets with Gemini, save them to Chroma, and run a similarity query *without* LangChain.

This is the centrepiece of the phase. By the end of this script you will have done, by hand, exactly what a retrieval framework later does for you: called an embedding API, written a batch of records with stable IDs, embedded a question differently from the documents, queried an index, and turned the raw response into readable results. There is no hidden layer here — every line is yours to inspect and change.

### 6.1 Step-by-step, fully commented

Create `core_task.py`:

The file follows six steps that match the numbered comments: configure the clients and settings, define the data, define the embedding helpers, open a persistent collection, embed and store, then query and print. Keep that shape in mind as you read; it is the same shape as the production pipeline in §12, just with six hardcoded snippets instead of files.

```python
import os
import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------- 0. Configuration ----------
load_dotenv()
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIMENSIONALITY", "768"))
gemini = genai.Client()                 # reads GEMINI_API_KEY from the environment

# ---------- 1. Our data: text snippets + metadata ----------
snippets = [
    {"id": "s1", "text": "To reset your password, click 'Forgot password' on the login page.",
     "meta": {"topic": "account", "source": "faq"}},
    {"id": "s2", "text": "Our support team is available Monday to Friday from 9am to 5pm.",
     "meta": {"topic": "support", "source": "faq"}},
    {"id": "s3", "text": "You can upgrade or downgrade your plan in the billing settings.",
     "meta": {"topic": "billing", "source": "faq"}},
    {"id": "s4", "text": "Refunds are available within 30 days of the original purchase date.",
     "meta": {"topic": "billing", "source": "policy"}},
    {"id": "s5", "text": "Two-factor authentication adds an extra layer of security to your account.",
     "meta": {"topic": "account", "source": "security-guide"}},
    {"id": "s6", "text": "The mobile app is available on both iOS and Android devices.",
     "meta": {"topic": "product", "source": "faq"}},
]

# ---------- 2. Embedding helpers (raw google-genai SDK calls, no framework) ----------
def _unit(vectors: list[list[float]]) -> list[list[float]]:
    # gemini-embedding-001 needs manual renormalization for non-default (not 3072)
    # dimensions; gemini-embedding-2 auto-normalizes, so this is harmless there too.
    arr = np.asarray(vectors, dtype=np.float32)
    return (arr / np.linalg.norm(arr, axis=1, keepdims=True)).tolist()

def _config(task_type: str) -> types.EmbedContentConfig:
    return types.EmbedContentConfig(task_type=task_type,
                                    output_dimensionality=EMBED_DIM)

def embed_documents(texts: list[str]) -> list[list[float]]:
    # RETRIEVAL_DOCUMENT: "this text is content to be searched"
    result = gemini.models.embed_content(model=EMBED_MODEL, contents=texts,
                                         config=_config("RETRIEVAL_DOCUMENT"))
    return _unit([e.values for e in result.embeddings])   # one vector per input string

def embed_query(text: str) -> list[list[float]]:
    # RETRIEVAL_QUERY: "this text is a search question"
    # Returns a one-element batch, exactly what Chroma's query_embeddings expects.
    result = gemini.models.embed_content(model=EMBED_MODEL, contents=[text],
                                         config=_config("RETRIEVAL_QUERY"))
    return _unit([e.values for e in result.embeddings])

# ---------- 3. Create / open a persistent collection ----------
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(
    name="faq_demo",
    metadata={"hnsw:space": "cosine",        # use cosine distance (see §11)
              "embedding_model": EMBED_MODEL,
              "embedding_dim": EMBED_DIM},
)

# ---------- 4. Embed + store ----------
texts = [s["text"] for s in snippets]
collection.upsert(
    ids=[s["id"] for s in snippets],
    documents=texts,
    embeddings=embed_documents(texts),        # vectors from Gemini
    metadatas=[s["meta"] for s in snippets],
)
print("Stored records:", collection.count())

# ---------- 5. Query ----------
def search(question: str, k: int = 3):
    q_vec = embed_query(question)             # SAME model, dim, but RETRIEVAL_QUERY
    return collection.query(
        query_embeddings=q_vec,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

# ---------- 6. Pretty-print ----------
def show(question: str, k: int = 3):
    res = search(question, k)
    print(f"\nQ: {question}")
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        similarity = 1 - dist               # for cosine distance
        print(f"  sim={similarity:.3f} | dist={dist:.3f} | {meta['topic']:8} | {doc}")

if __name__ == "__main__":
    show("I forgot my login details")
    show("Can I get my money back?")
    show("Is there an Android version?")
    show("When can I talk to someone?")
```

Now read the helpers closely, because this is where the concepts from Phase 2 become concrete code.

`_unit` converts the list of vectors into a NumPy array, divides each row by its own L2 norm, and converts back to lists. `axis=1` means "one norm per vector", and `keepdims=True` preserves the shape so NumPy can broadcast the division across every float in the row. `float32` is enough for this precision and halves memory compared with the default `float64`. The reason we normalize at all is that `gemini-embedding-001` returns vectors that are not unit length when you ask for fewer than 3072 dimensions (a technique called Matryoshka truncation). Normalizing explicitly keeps the stored vectors consistent and makes the later `1 - distance` conversion trustworthy.

`_config` bundles the two settings that must travel with every embedding call: which task this text plays, and how many dimensions to return. Keeping it in one function prevents the classic bug where documents are embedded at 768 dimensions and the query at 3072.

`embed_documents` passes a **list** of strings, so the SDK returns one vector per string. `RETRIEVAL_DOCUMENT` tells the model "this is content that will be searched". `embed_query` passes a **one-element list** and uses `RETRIEVAL_QUERY`, which tells the model "this is a question looking for content". Both call the same model at the same dimension; only the task differs.

That asymmetry is deliberate. A document and a question are different shapes of language — one is a statement, the other is a need — and the model has been trained to place them near each other in the same vector space when they match. Using `RETRIEVAL_DOCUMENT` on both sides usually degrades retrieval, which you can measure yourself in exercise 6. The one-element batch in `embed_query` is not decoration either: Chroma's `query_embeddings` is batch-first, so a list of one is exactly the shape it wants.

Collection creation uses `get_or_create_collection`, so the second run reopens the same store instead of failing or wiping it. The metadata records the metric and the embedding settings; that is documentation the code can check later. `upsert` receives four parallel lists — IDs, texts, vectors, and metadata — which must be the same length and aligned by position. Misalignment here is silent and poisonous: the wrong text gets attached to the wrong vector.

`search` embeds the question with the query task type and asks Chroma for `k` results, requesting documents, metadata, and distances back. `show` zips those three returned lists together; `[0]` selects the first (and only) query in the batch, and `1 - dist` turns a cosine distance into the more intuitive similarity score.

Run: `python core_task.py`

**What you should observe**

- Queries match the right snippet even with no shared keywords — *despite documents and queries using different `task_type` values*. That asymmetry is intentional and improves retrieval.
- Results are sorted by ascending distance.
- Run it twice. Records persist, and `upsert` doesn't duplicate (same IDs).
- Check the `chroma_db/` folder on disk.

Each observation has a reason. Keyword-free matches work because the vectors encode meaning, not overlapping words. Ascending distance is simply how nearest-neighbour results are ordered. Running twice and getting the same count is `upsert` behaving as promised — the IDs `s1` through `s6` already exist, so they are overwritten rather than appended. And the folder on disk is the persistence payoff: stop the script, start it again, and the vectors are still there.

### 6.2 What happened "under the hood"?

Trace the data through three stages. The important thing is that the text is embedded twice, with different task types, and that the database only ever sees vectors.

1. `embed_documents()` called `client.models.embed_content(model="gemini-embedding-001", contents=[...], config=EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768))` → `result.embeddings[i].values` gave one float vector per string; `_unit()` normalized it.
2. `collection.upsert` saved `(id, vector, text, metadata)` to disk and added the vector to an HNSW index.
3. `embed_query()` embedded the question with `RETRIEVAL_QUERY`; `collection.query` walked the HNSW graph to find nearest neighbors and returned IDs + distances (+ documents/metadata you requested via `include`).

Notice the round trip: text became a vector, the vector found neighbours, and the neighbours gave you back text you can read. Nothing in that chain requires a framework. Also notice that the two embedding calls are the only place the Gemini API is involved — the database never calls Gemini itself in this version of the code. That separation is the subject of §10.

This is exactly what framework integrations do for you in Phase 5. Because you wrote it raw first, nothing there will be magic.

When a later library offers a single "add documents" call, you will know it is actually doing the chunking, embedding, batching, and upserting you just wrote by hand — and you will know which of those steps to inspect when something goes wrong.

---

## 7. Understanding Query Results

Retrieval code spends most of its life dealing with the shape of the response, so this section is worth reading slowly. The API is designed for batches even when you only have one question, and that single design decision explains the brackets you will see everywhere.

`collection.query()` returns a dict of **lists of lists**: outer list = one entry per query embedding you passed.

Think of it as a table with one row per query and one column per field. If you send three questions, you get three outer entries, each containing a ranked list. The helper in §6 always sends exactly one, but the library does not know that and returns a batch regardless.

```python
res = collection.query(query_embeddings=embed_query("refund?"), n_results=2)
print(res.keys())
# dict_keys(['ids', 'embeddings', 'documents', 'uris', 'data', 'metadatas', 'distances', 'included'])
```

Most of those keys only appear if you ask for them through `include`. `ids` always comes back, which is why the existence check in §12.6 can request `include=[]` and get just the IDs it needs. `distances` are computed by the index; `documents` and `metadatas` are looked up from the stored record. `included` reports which optional fields were returned, which is handy when debugging a response that looks unexpectedly empty.

```text
{
  "ids":       [["s4", "s3"]],              # [query_0_results]
  "documents": [["Refunds are...", "You can upgrade..."]],
  "metadatas": [[{"topic": "billing", ...}, {...}]],
  "distances": [[0.31, 0.62]],
}
```

Read the nesting from the inside out. `res["ids"][0]` is the ranked list for the first query, and `res["ids"][0][0]` is the single best match. The same position in `documents`, `metadatas`, and `distances` refers to that same match — the arrays are parallel, not independent. That is why `zip` in §6.1 works: it walks all four lists in lockstep.

That's why we index `[0]`: `res["documents"][0]` = the results for the first (only) query. If you pass 3 query vectors, you get 3 inner lists. (`embed_query()` deliberately returns a one-element batch for this reason.)

If you ever send several questions at once, write a loop over the outer list instead of indexing `[0]`. Hardcoding `[0]` is fine only because `embed_query()` deliberately returns a one-element batch — a convenience that hides the batch-first API.

### 7.1 A clean result type

Raw dictionaries are fine for exploration, but they are easy to misuse in a larger program: a typo in a key becomes a `KeyError` at runtime, and nothing stops you from treating a distance as a similarity. A small dataclass gives the result a name and a typed shape.

```python
from dataclasses import dataclass

@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    distance: float

    @property
    def similarity(self) -> float:          # valid for cosine space
        return 1 - self.distance

def to_hits(res) -> list[Hit]:
    return [
        Hit(id=i, text=d, metadata=m, distance=dist)
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                 res["metadatas"][0], res["distances"][0])
    ]
```

The `similarity` property is derived, not stored. That matters: if you stored both distance and similarity as separate fields, one could drift out of sync with the other. Computing it on access guarantees the two always agree — and it is only meaningful because the collection uses cosine space, as the comment notes. `to_hits` relies on Chroma returning all four lists in matching order, which it does. If `include` omitted one of them, `zip` would silently truncate to the shortest list, so always request the fields you intend to use.

### 7.2 Don't forget thresholds

A k-nearest-neighbour query is obliged to return `k` rows. If your collection has only ten documents and you ask for five, you get five — including ones that have nothing to do with the question. "Top result" means "least far away", not "correct". Without a threshold, an irrelevant chunk still reaches your prompt and the model will try to use it.

A query *always* returns k results, even if nothing is relevant. Filter weak matches:

```python
hits = [h for h in to_hits(res) if h.similarity >= 0.30]
if not hits:
    print("No relevant information found.")
```

Pick the threshold empirically: run relevant and irrelevant queries and inspect the score distributions (scores depend on the embedding model and on the dimensionality you chose).

Do not copy 0.30 from this tutorial as a universal constant. Similarity scales differ with the embedding model, the dimensionality, and the task type. Build a small set of relevant and irrelevant questions, plot the top scores for each, and look for the gap. A threshold that sits in that gap is evidence-based; one chosen by guessing is a source of quiet bugs.

---

## 8. CRUD Operations

CRUD is shorthand for create, read, update, delete — the four things you do to records after the initial design is settled. Vector databases add a twist: "read" can mean either an exact lookup by ID or a fuzzy nearest-neighbour search, and those are different operations with different guarantees.

```python
# CREATE ------------------------------------------------------------
collection.add(                                   # errors/ignores if the ID already exists
    ids=["n1"], documents=["New note"], embeddings=embed_documents(["New note"]),
    metadatas=[{"topic": "misc"}],
)
collection.upsert(                                # preferred: insert or overwrite
    ids=["n1"], documents=["New note v2"], embeddings=embed_documents(["New note v2"]),
    metadatas=[{"topic": "misc"}],
)

# READ (by ID / filter, no similarity) ------------------------------
collection.get(ids=["s1", "s2"], include=["documents", "metadatas"])
collection.get(where={"topic": "billing"})
collection.get(limit=5, offset=0)                 # simple pagination
collection.peek(3)                                # quick look at the first records
collection.count()

# UPDATE ------------------------------------------------------------
collection.update(ids=["s2"], metadatas=[{"topic": "support", "source": "faq-2025"}])
# If you change `documents`, also pass new embeddings (or you'll have stale vectors!)
collection.update(ids=["s2"], documents=["New text"],
                  embeddings=embed_documents(["New text"]))

# DELETE ------------------------------------------------------------
collection.delete(ids=["n1"])
collection.delete(where={"source": "old-handbook"})   # delete by filter

# COLLECTION LEVEL --------------------------------------------------
chroma.list_collections()
chroma.delete_collection("faq_demo")
```

Work through the blocks in order. `add` inserts new IDs and will error or ignore a duplicate depending on the Chroma version; `upsert` reliably inserts or replaces, which is why it is the preferred write operation. The READ section is a different beast: `get` and `peek` do not embed anything and do not rank by similarity, they simply return records by ID, by filter, or by position. Use `get` when you know what you are looking for and `query` when you do not. `limit` and `offset` give you pagination, and `peek` is the quickest way to sanity-check what actually landed in a collection.

For UPDATE, note the split. Changing only metadata needs no new vector, so the metadata-only `update` is cheap. Changing the text does need a new vector, because the index still holds the old geometry. `update` is also partial: fields you omit keep their previous values, which is convenient but means you must remember to pass `embeddings` when you pass `documents`.

DELETE works by ID or by filter; the filter form is what makes `delete_source()` in §12.6 possible. The last two calls operate on the collection itself, not its records. `delete_collection` is destructive and permanent — useful in experiments, dangerous in anything shared.

The trap below is a special case of a general rule: whenever you store a derived value next to its source, you now own the job of keeping them in sync.

> **Stale-vector trap:** changing a document's text without re-embedding leaves the old vector in the index → searches return results that no longer match the text. Update text and embedding together.

---

## 9. Metadata Filtering

Similarity answers a soft question: "what resembles this?". Applications also need hard answers: "what is in the allowed time range?", "what belongs to this customer?". Filtering supplies the hard constraints. Combining the two is what turns a neat demo into something you can ship — and it is a recurring interview topic for exactly that reason.

Combine semantic similarity with structured constraints, one of the most valuable features in real apps ("only search billing docs", "only 2025", "only this customer's files").

Think of the filter as narrowing the candidate set before ranking. You can see this in the API: `n_results=3` means three results *after* the filter is applied, not three from the whole collection. A filter that accidentally matches nothing will therefore give you an empty result even though the collection is full.

### 9.1 `where` filters (on metadata)

Chroma's filter syntax uses the field name directly for equality, and a dict with an operator for everything else. `$in` and `$nin` are useful for a small set of allowed categories; the comparison operators require numeric metadata, so store years and page numbers as integers rather than strings. `$and` and `$or` nest the same shape, which lets you build fairly expressive conditions without writing Python loops.

```python
q = embed_query("billing question")   # one-element batch, RETRIEVAL_QUERY

# equality
collection.query(query_embeddings=q, n_results=3, where={"topic": "billing"})

# comparison operators: $eq $ne $gt $gte $lt $lte $in $nin
collection.query(query_embeddings=q, n_results=3, where={"page": {"$gte": 10}})
collection.query(query_embeddings=q, n_results=3, where={"topic": {"$in": ["billing", "account"]}})

# logical: $and / $or
collection.query(
    query_embeddings=q, n_results=3,
    where={"$and": [{"topic": "billing"}, {"source": "policy"}]},
)
```

A useful debugging habit: run the same filter with `collection.get(where=...)` first. `get` returns matching records without involving embeddings, so if it comes back empty you know the problem is your metadata, not your query vector.

### 9.2 `where_document` (on the text itself)

This is a keyword-style constraint layered on top of semantic search. It is exact substring matching, so it is excellent for product codes, section labels, or a phrase you know must appear, and poor for anything fuzzy. Use it when you want the recall of vectors with one precise rule enforced.

```python
collection.query(query_embeddings=q, n_results=3,
                  where_document={"$contains": "30 days"})
```

### 9.3 Multi-tenant pattern

Treat this as a security boundary, not a convenience. If a single code path forgets the `user_id` filter, one customer can retrieve another customer's documents. That is why the filter belongs in the store's query method (as in §12.6) rather than being left to each caller to remember. Separate collections per tenant give stronger isolation at the cost of more collections to manage; namespaces in Pinecone serve the same role in §15.5.

Add a `tenant_id` / `user_id` to every record's metadata and **always** include it in the filter, so one customer can never retrieve another's data. For stronger isolation, use a separate collection per tenant.

Test this with two fake tenants and a question that only one of them should be able to answer. A filter that looks correct in code review is not proof; a test that crosses the boundary and fails is.

```python
def search_for_user(user_id: str, question: str, k: int = 3):
    return collection.query(query_embeddings=embed_query(question), n_results=k,
                            where={"user_id": user_id})
```

### 9.4 Design metadata deliberately

Design the schema from two questions: what will I filter by, and what will I cite? Fields you filter on must have consistent names and scalar types across every record — a typo in one document's key means that document silently vanishes from results. Fields you cite should include a human-readable source and a location (`page`, `section`, `chunk_index`). Store `created_at` as an integer timestamp if you want range filters; ISO strings sort lexicographically but cannot use `$gt` reliably.

Good fields: `source`, `page`, `section`, `doc_type`, `language`, `created_at` (as an int timestamp for range filters), `author`, `access_level`, `chunk_index`, `embedding_model`, `embedding_dim`.

---

## 10. Who Creates the Embeddings?

Two ways to use Chroma:

This is an architectural decision, not a syntax choice. Handing text to Chroma and letting it call an embedding function is shorter, but you lose control over the parts that most affect quality and cost. This roadmap always embeds explicitly, and this section explains why.

### Option A: You embed (recommended for this roadmap)

You own the whole chain: which model, which task type, how many dimensions, how texts are batched, how failures are retried, and which embeddings you cache. That control is not theoretical. Retrieval quality depends on `RETRIEVAL_QUERY` versus `RETRIEVAL_DOCUMENT`, cost depends on batching and not re-embedding unchanged chunks, and debugging is far easier when you can print the vector that was actually stored. The same pattern works with every other vector database, which is why it is the one you should learn.

```python
collection.upsert(ids=["n1"], documents=["hello"],
                  embeddings=embed_documents(["hello"]))
collection.query(query_embeddings=embed_query("hello?"), n_results=1)
```

Full control over the model, `task_type`, `output_dimensionality`, batching, retries, caching. Same pattern as every other vector DB — which is why we use it everywhere in this phase.

In other words, the few extra lines in §6 are an investment: they are the same lines you will write in §12.5 and again against Pinecone in §15.

### Option B: Chroma embeds for you (convenience)

An embedding function is a callable the collection stores and uses whenever you give it raw text. `add` and `query_texts` then hide the embedding call. It is tidy, and for a quick prototype it is fine. The catch is that the wrapper usually applies the document task type to both indexing and querying, and it gives you no obvious hook for retries or batching. Notice also the API change: `query_texts` instead of `query_embeddings`.

Recent Chroma versions ship a `GoogleGeminiEmbeddingFunction` (it uses the same `google-genai` package and reads `GEMINI_API_KEY`):

```python
import chromadb.utils.embedding_functions as embedding_functions

google_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
    model_name="gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
    dimension=768,                 # supported range: 128–3072
)

c2 = chroma.get_or_create_collection("auto_embed_demo", embedding_function=google_ef)
c2.add(ids=["a", "b"], documents=["hello world", "good morning"])
res = c2.query(query_texts=["hi there"], n_results=1)      # query_texts, not query_embeddings
```

Check `chromadb.utils.embedding_functions` in your installed version for the exact class and arguments. Note that this convenience wrapper commonly uses `RETRIEVAL_DOCUMENT` on both sides; for the best retrieval quality, keep the explicit `embed_documents` / `embed_query` helpers from Option A.

The golden rule below is the reason this matters. Convenience is acceptable only while it does not silently change the geometry of your space.

### The golden rule

This is the single most important invariant in the phase, so it is worth understanding rather than memorising. An embedding model defines a mapping from text into a coordinate system. Two different models can both produce 768 floats that are completely unrelated geometrically — point number 17 means something different in each. Even the same model with a different task type or dimensionality shifts the mapping. A query vector from the wrong mapping is not an error the database can detect; it just returns confidently wrong neighbours.

> **A collection must always be queried with the same embedding model, dimension, and task-type strategy that populated it.** Mixing models, dimensions, or document/query task types gives garbage results or a dimension-mismatch error.

Defensive habit: store those settings in the collection metadata and check them at startup:

```python
collection = chroma.get_or_create_collection(
    "docs",
    metadata={"hnsw:space": "cosine", "embedding_model": EMBED_MODEL,
              "embedding_dim": EMBED_DIM},
)
meta = collection.metadata or {}
if meta.get("embedding_model") != EMBED_MODEL:
    raise RuntimeError("Collection was built with a different Gemini embedding model!")
if meta.get("embedding_dim") != EMBED_DIM:
    raise RuntimeError("Collection was built with a different embedding dimensionality!")
```

The checks run at startup so you fail loudly with a clear message instead of discovering the problem through strange search results. They cover the model name and the dimension. If you move between v001 task types and v2 task prefixes, extend the same pattern with a `task_strategy` field — the principle is identical: record the geometry, validate the geometry.

---

## 11. Distance Metrics & Collection Configuration

The distance metric is a property of the index, chosen when the collection is created. It defines what "close" means, so it has to agree with the way the embedding model was trained. Pick it once, record it, and do not expect to change it later without rebuilding.

Chroma supports three spaces (set when the collection is **created**; can't be changed later without recreating):

| `hnsw:space` | Distance returned | Similarity conversion |
|---|---|---|
| `l2` (default in many versions) | Squared Euclidean distance | n/a (lower = closer) |
| `cosine` | `1 − cosine_similarity` (0 = identical, 2 = opposite) | `similarity = 1 − distance` |
| `ip` | Inner product (negative-dot-based) | depends; best with normalized vectors |

Read the conversion column as part of the API contract. With cosine, Chroma reports a distance where 0 means identical and 2 means opposite, so `1 - distance` gives the similarity you see printed throughout this phase. With `l2`, the number is squared Euclidean distance and has no such neat conversion — this is why the troubleshooting table lists "distances above 1" as a symptom of the wrong space. Inner product is mostly for specialized models and normalized vectors.

Why cosine for embeddings? Because the direction of the vector carries the meaning and its length carries little. Two texts about the same thing should point the same way regardless of how "strongly" the model encoded them. Normalizing to unit length, as `_unit()` does, makes that explicit and keeps distances in a predictable range.

```python
collection = chroma.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
```

> **Version note:** Chroma's configuration API has evolved; newer releases also expose a `configuration={"hnsw": {"space": "cosine"}}` style. If `metadata={"hnsw:space": ...}` is rejected or ignored in your version, check the docs for your installed version (`pip show chromadb`) and verify by querying and inspecting distances.

**Sanity check:** query with text identical to a stored document. With cosine you should see a distance near **0.0**.

This is the cheapest possible test that your metric, model, and task type agree. If identical text does not score as essentially identical, something upstream is wrong — do not tune chunking until this passes.

Choose the metric your embedding model recommends: **cosine** for Gemini embeddings (Google's docs recommend cosine similarity for embeddings), and most sentence-transformers models.

When in doubt for a Gemini collection, cosine is the right default here. The choice also has to match how you normalize; cosine with unit vectors is a consistent pair, while mixing conventions makes scores hard to interpret.

### 11.1 Gemini embedding model settings

This table is the configuration surface you will carry through the rest of the phase. Every row is a decision that must be the same at ingestion and query time, and several of them are fixed at collection creation.

| Setting | Value used here | Notes |
|---|---|---|
| Model | `gemini-embedding-001` | Stable, **text** input, 2,048-token input limit |
| Alternative | `gemini-embedding-2` | Newest, **multimodal** (text/image/video/audio/PDF), 8,192-token limit; see §12.5.1 |
| `output_dimensionality` | `768` | Both models support 128–3072; Google recommends **768, 1536, or 3072**. Default is 3072. |
| `task_type` (001 only) | `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` | Other valid values: `SEMANTIC_SIMILARITY`, `CLASSIFICATION`, `CLUSTERING`, `QUESTION_ANSWERING`, `FACT_VERIFICATION`, `CODE_RETRIEVAL_QUERY` |
| Normalization | `_unit()` / NumPy | `gemini-embedding-001` must be renormalized when you truncate below 3072 (Matryoshka truncation); `gemini-embedding-2` auto-normalizes. |
| Vector DB metric | `cosine` | Matches normalized vectors and the `1 − distance` similarity display |

Two rows deserve expansion. **Dimensionality** is a budget: more dimensions can encode finer distinctions, but they cost more memory in the index, more bandwidth per request, and sometimes more latency. Google's recommended values are there for a reason, and 768 is a reasonable default for a knowledge base rather than a research benchmark. **Token limits** are a hard ceiling on input: a chunk longer than 2,048 tokens for `gemini-embedding-001` will fail or be truncated, which is one reason chunk size in §12.2 is set to 800 characters rather than something enormous.

The task-type row only applies to `gemini-embedding-001`. The newer v2 model expresses intent with task prefixes in the text instead, as shown in §12.5.1 — and because the two models occupy incompatible spaces, moving between them means a new collection and a full re-embed.

> The two Gemini embedding models have **incompatible embedding spaces**. Never mix them in one collection — switching models means a new collection and re-embedding all documents.

---

## 12. Building a Real Ingestion Pipeline

Section 6 used six hardcoded strings, which is perfect for learning and useless for a real knowledge base. This section replaces each hardcoded part with a module that handles the real version of the same job: find files, clean their text, split them into chunks with stable IDs, embed in batches, persist, and expose the result through a command-line interface. Read it as one pipeline with six small stages, not as six unrelated files.

Now combine Phase 2 (loading, cleaning, chunking, embedding with Gemini) with Phase 3 (storage).

The boundary between phases is clean: everything up to `embeddings.py` is text processing you already learned, and `store.py` is the new Phase 3 layer. The CLI merely calls them in order.

### 12.1 Project layout

The layout encodes separation of concerns. `config.py` owns settings, `loaders.py` owns file I/O and cleaning, `chunking.py` owns text-to-pieces, `embeddings.py` owns text-to-vectors, `store.py` owns the database, and `cli.py` owns orchestration. When something breaks, that separation tells you where to look first.

```
phase3/
├── .env
├── data/                  # your PDFs / .txt / .md files
├── chroma_db/             # created automatically
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── store.py
│   └── cli.py
└── requirements.txt
```

`data/` is input you commit or download; `chroma_db/` is output you regenerate. Keeping them as sibling directories makes it obvious which side is source and which side is derived.

### 12.2 `config.py`

A single config module is what makes the experiments in §14 possible: change an environment variable, recreate the collection, and rerun. Without it, the same setting would be scattered across five files and you would never be sure you changed them all.

```python
import os
from dotenv import load_dotenv
load_dotenv()

# genai.Client() reads GEMINI_API_KEY automatically; we validate it here to fail fast.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in .env (get one at https://aistudio.google.com/apikey)")

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIMENSIONALITY", "768"))
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = os.getenv("COLLECTION", "knowledge_base")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
```

The `raise RuntimeError` at import time is deliberate fail-fast behaviour. A missing key would otherwise surface much later as a confusing 401 from a deeply nested call. Note the `int(os.getenv(...))` conversions: environment variables are always strings, so chunk size and dimensionality must be parsed explicitly or comparisons and arithmetic will misbehave.

### 12.3 `loaders.py`

Loading is where retrieval quality is quietly won or lost. A beautiful index over badly extracted PDF text still returns bad chunks, so this module spends real effort on normalisation.

```python
from pathlib import Path
from pypdf import PdfReader
import re, unicodedata

def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"-\n(\w)", r"\1", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def load_file(path: Path) -> list[dict]:
    """Return a list of {'text': str, 'page': int | None} for one file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [{"text": clean_text(p.extract_text() or ""), "page": i}
                for i, p in enumerate(reader.pages, start=1)
                if (p.extract_text() or "").strip()]
    if suffix in {".txt", ".md"}:
        return [{"text": clean_text(path.read_text(encoding="utf-8")), "page": None}]
    return []

def load_directory(directory: str) -> list[tuple[Path, list[dict]]]:
    return [(p, load_file(p)) for p in sorted(Path(directory).rglob("*")) if p.is_file()]
```

`clean_text` runs four small repairs in a deliberate order. `NFKC` normalisation folds compatibility characters — full-width letters, fancy dashes, ligatures — into their standard forms so the text compares consistently. `-\n(\w)` rejoins a word that a PDF split across a line break; without it, "refund" becomes "refu-nd" and embedding quality suffers. `[ \t]+` collapses runs of spaces and tabs, and `\n{3,}` collapses excessive blank lines. Each rule is narrow on purpose: aggressive cleaning can delete meaningful structure.

`load_file` then branches by file type. PDFs are read page by page with 1-based page numbers, empty pages are skipped, and each page becomes its own record with a `page` field. Text and Markdown files become one record with `page=None`. That difference matters downstream, because Chroma will not accept `None` as a metadata value.

`load_directory` walks recursively with `rglob("*")` and sorts the results. The sorting is not cosmetic: deterministic order means the same source produces the same chunks in the same sequence, which is a prerequisite for the stable IDs in the next module.

### 12.4 `chunking.py` (reuse your Phase 2 `chunk_recursive`)

This module has one deliberate gap — paste your `chunk_recursive` from Phase 2 where the comment says. That is intentional: the chunking logic is not new here, only the metadata and ID strategy around it.

```python
import hashlib
from dataclasses import dataclass, field

@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)

def make_chunk_id(source: str, page, index: int, text: str) -> str:
    """Deterministic ID: same content → same ID → idempotent ingestion."""
    raw = f"{source}|{page}|{index}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

# chunk_recursive(text, chunk_size, overlap) -> list[str]   # paste from Phase 2

def build_chunks(source: str, pages: list[dict], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for page in pages:
        for i, piece in enumerate(chunk_recursive(page["text"], chunk_size, overlap)):
            meta = {"source": source, "chunk_index": i}
            if page["page"] is not None:                # Chroma disallows None values
                meta["page"] = page["page"]
            chunks.append(Chunk(make_chunk_id(source, page["page"], i, piece), piece, meta))
    return chunks
```

`Chunk` is a three-field record: the ID identifies it, the text is what gets embedded, and the metadata is what gets filtered and cited. `make_chunk_id` hashes `source|page|index|text` with SHA-256 and truncates to 32 hex characters. That is long enough to avoid practical collisions and short enough to be a manageable ID. Because it is derived only from content and position, the same input always produces the same ID — which is the entire basis of idempotent ingestion in §13. Change the chunk size, and the text of each chunk changes, so the IDs change too; that is expected and produces a new set of records.

`build_chunks` loops over pages, then over the chunks within each page, and adds `source`, `chunk_index`, and (when available) `page` to metadata. The `None` guard exists purely because Chroma rejects null metadata. `field(default_factory=dict)` gives each `Chunk` its own empty dict instead of sharing one mutable default across instances — a classic Python gotcha.

> Chroma rejects `None` metadata values; omit the key instead.

The rule generalises: validate metadata before it reaches the database. A single `None`, nested dict, or list can fail an entire batch upsert.

### 12.5 `embeddings.py`

This is the production version of the helpers in §6. It adds batching, retries, and reuse of a single client — the three things that matter once you embed thousands of chunks instead of six.

```python
import time
import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from .config import EMBED_MODEL, EMBED_DIM

_client = genai.Client()      # uses GEMINI_API_KEY from the environment

def _unit(vectors: list[list[float]]) -> list[list[float]]:
    # Required for gemini-embedding-001 at non-default dimensions.
    arr = np.asarray(vectors, dtype=np.float32)
    return (arr / np.linalg.norm(arr, axis=1, keepdims=True)).tolist()

def _config(task_type: str) -> types.EmbedContentConfig:
    return types.EmbedContentConfig(task_type=task_type,
                                    output_dimensionality=EMBED_DIM)

def _call(texts: list[str], task_type: str) -> list[list[float]]:
    result = _client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=_config(task_type),
    )
    # result.embeddings is a list of ContentEmbedding; .values holds the floats.
    return _unit([e.values for e in result.embeddings])

def _with_retry(fn, attempts: int = 5):
    for attempt in range(attempts):
        try:
            return fn()
        except genai_errors.APIError as exc:
            # 429 = rate limit / quota, 503 = overloaded. Other codes are not retryable.
            if getattr(exc, "code", None) not in (429, 503) or attempt == attempts - 1:
                raise
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("unreachable")

def embed_documents(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = [t.replace("\n", " ") for t in texts[i:i + batch_size]]
        out.extend(_with_retry(lambda b=batch: _call(b, "RETRIEVAL_DOCUMENT")))
    return out

def embed_query(text: str) -> list[list[float]]:
    """One-element batch, ready for Chroma's query_embeddings."""
    return _with_retry(lambda: _call([text], "RETRIEVAL_QUERY"))
```

Read it from the bottom up.

`embed_query` is the simplest: one text wrapped in a list, one API call, one vector in a list. The retry wrapper around it handles transient failures.

`embed_documents` slices the input with `range(0, len(texts), batch_size)` so a large corpus becomes a series of manageable requests. Replacing newlines with spaces keeps each item a single clean line. The subtle part is `lambda b=batch`: binding `batch` as a default argument captures its current value. Without that, the lambda would look up `batch` when it is finally called and every retry could use the wrong slice — a classic late-binding closure bug.

`_call` performs the actual SDK call and extracts `.values` from each returned `ContentEmbedding`. `_config` and `_unit` are unchanged from §6: same task type and dimensionality on both sides, same normalisation.

`_with_retry` loops up to five times. It catches only `genai_errors.APIError`, and inside that only status 429 (rate limit) and 503 (overloaded) are retried; a 400 or 401 is a bug in your request and retrying it just wastes time. `time.sleep(min(2 ** attempt, 30))` doubles the wait each time — 1, 2, 4, 8 seconds — with a 30-second cap. On the final attempt it re-raises instead of swallowing the error, so you find out that ingestion failed. One production caveat: this helper has no jitter and does not retry plain network exceptions, both of which you would add for a large-scale service.

> A `429` can mean *rate limit* (backoff helps) or *daily quota exhausted* (backoff won't help — wait for reset or tier up). Read the error message. Free-tier keys should keep batches modest.

Read the error message before assuming backoff will save you. A rate limit says "slow down"; a daily quota says "come back tomorrow".

#### 12.5.1 Optional: using `gemini-embedding-2` (multimodal)

This is a different embedding interface, not just a newer model name. Treat it as a separate backend with its own collection.

`gemini-embedding-2` is Google's newest embedding model. Two API differences matter:

1. **No `task_type` config.** Put the task instruction in the text itself.
2. **Multiple inputs in one `embed_content` call produce one aggregated vector**, so embed one text per call when you need one vector per chunk (or use the Batch API).

The second difference is the dangerous one. With `gemini-embedding-001`, a list of ten strings gives you ten vectors. With v2, the same call gives you one vector summarising all ten inputs. If you reuse the `embed_documents` batching loop unchanged, you will silently store one vector and try to pair it with ten texts. That is why the example embeds one document at a time.

```python
# Standalone example; do NOT mix these vectors with a gemini-embedding-001 collection.
from google import genai

client = genai.Client()

def doc_text(text: str, title: str | None = None) -> str:
    return f"title: {title or 'none'} | text: {text}"

def query_text(question: str) -> str:
    return f"task: search result | query: {question}"

doc = client.models.embed_content(model="gemini-embedding-2",
                                  contents=[doc_text("Refunds within 30 days.", "policy")])
qry = client.models.embed_content(model="gemini-embedding-2",
                                  contents=[query_text("Can I get my money back?")])
doc_vec = doc.embeddings[0].values       # auto-normalized
query_vec = qry.embeddings[0].values
```

`doc_text` and `query_text` put the intent into a small prefix, which plays the same role that `task_type` played for v001. The prefix style is part of the geometry now: use the same convention at index time and query time. The returned vectors are already normalised, so no `_unit` call is needed here. And because the embedding space is incompatible, these vectors must never enter a `gemini-embedding-001` collection.

Other task prefixes for v2: `task: question answering | query: …`, `task: fact checking | query: …`, `task: code retrieval | query: …`. Keep the prefix style consistent between indexing and querying, and give `gemini-embedding-2` its own collection (embedding spaces are incompatible with `gemini-embedding-001`).

### 12.6 `store.py`

This module is the Phase 3 heart of the pipeline: it turns chunks into persisted records and records back into ranked hits, while guarding against configuration mistakes and wasted API calls.

```python
import chromadb
from dataclasses import dataclass
from .config import CHROMA_PATH, COLLECTION, EMBED_MODEL, EMBED_DIM
from .embeddings import embed_documents, embed_query
from .chunking import Chunk

@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    distance: float
    @property
    def similarity(self) -> float:
        return 1 - self.distance

class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.client.get_or_create_collection(
            COLLECTION,
            metadata={"hnsw:space": "cosine", "embedding_model": EMBED_MODEL,
                      "embedding_dim": EMBED_DIM},
        )
        meta = self.collection.metadata or {}
        stored_model, stored_dim = meta.get("embedding_model"), meta.get("embedding_dim")
        if stored_model and stored_model != EMBED_MODEL:
            raise RuntimeError(f"Collection uses '{stored_model}', but config says '{EMBED_MODEL}'.")
        if stored_dim and stored_dim != EMBED_DIM:
            raise RuntimeError(f"Collection uses dim {stored_dim}, but config says {EMBED_DIM}.")

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 100) -> int:
        # skip chunks that are already stored (saves embedding cost)
        existing = set(self.collection.get(ids=[c.id for c in chunks], include=[])["ids"])
        new = [c for c in chunks if c.id not in existing]
        for i in range(0, len(new), batch_size):
            batch = new[i:i + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embed_documents([c.text for c in batch]),
                metadatas=[c.metadata for c in batch],
            )
        return len(new)

    def query(self, question: str, k: int = 5, where: dict | None = None,
              min_similarity: float = 0.0) -> list[Hit]:
        res = self.collection.query(
            query_embeddings=embed_query(question),
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = [Hit(i, d, m, dist) for i, d, m, dist in
                zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]
        return [h for h in hits if h.similarity >= min_similarity]

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def stats(self) -> dict:
        return {"count": self.collection.count(), "name": self.collection.name}
```

Work through the class method by method.

`Hit` repeats the small result type from §7.1. Its `similarity` property assumes cosine space, which is guaranteed by the collection configuration created in `__init__`.

`__init__` opens a persistent client, creates or reopens the collection with cosine space, and immediately checks the stored model name and dimension against the current config. Those checks are the defensive habit from §10 applied at the real boundary. If you changed the config after the collection was built, you get a clear error now rather than silent garbage later.

`add_chunks` is the idempotency workhorse. It first asks Chroma for the IDs that already exist, using `include=[]` because it only needs the ids field. It then keeps only the new chunks before embedding anything. That order matters: embedding is the expensive part, so you check first and call the API second. Batching the upserts keeps individual requests small. The return value is the count of genuinely new chunks, which is what the CLI reports.

`query` embeds the question, passes any metadata filter straight through to Chroma, converts the parallel result arrays into `Hit` objects, and applies `min_similarity`. This is the natural home for the threshold from §7.2: callers should not have to remember it.

`delete_source` deletes every record with a matching `source`, which is how an edited file is re-indexed in §13. `stats` is a tiny introspection helper used by the CLI.

### 12.7 `cli.py`

The CLI is thin orchestration: parse arguments, build one store, and dispatch to the right method. Keeping it thin is a design choice — the logic lives in modules you can unit-test without a terminal.

```python
import argparse
from .config import CHUNK_SIZE, CHUNK_OVERLAP
from .loaders import load_directory
from .chunking import build_chunks
from .store import VectorStore

def main():
    ap = argparse.ArgumentParser(prog="kb")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest"); ing.add_argument("directory", default="data", nargs="?")
    q = sub.add_parser("query"); q.add_argument("question"); q.add_argument("--k", type=int, default=5)
    q.add_argument("--source"); q.add_argument("--min-sim", type=float, default=0.25)
    sub.add_parser("stats")
    rm = sub.add_parser("delete"); rm.add_argument("source")

    args = ap.parse_args()
    store = VectorStore()

    if args.cmd == "ingest":
        total_new = 0
        for path, pages in load_directory(args.directory):
            if not pages:
                continue
            chunks = build_chunks(path.name, pages, CHUNK_SIZE, CHUNK_OVERLAP)
            added = store.add_chunks(chunks)
            total_new += added
            print(f"{path.name}: {len(chunks)} chunks, {added} new")
        print("Done. New chunks:", total_new, "| Total:", store.stats()["count"])

    elif args.cmd == "query":
        where = {"source": args.source} if args.source else None
        hits = store.query(args.question, k=args.k, where=where, min_similarity=args.min_sim)
        if not hits:
            print("No relevant results.")
        for h in hits:
            print(f"\n[{h.similarity:.3f}] {h.metadata.get('source')} "
                  f"p.{h.metadata.get('page', '-')}\n{h.text[:400]}")

    elif args.cmd == "stats":
        print(store.stats())
    elif args.cmd == "delete":
        store.delete_source(args.source); print("Deleted", args.source)

if __name__ == "__main__":
    main()
```

`argparse` subcommands give you four verbs: `ingest`, `query`, `stats`, and `delete`. Notice `nargs=\"?\"` on the ingest directory, which makes it optional with a default of `data`. The ingest branch loops over files, builds chunks, and asks the store to add only new ones; printing both total chunks and new chunks is what lets you *prove* idempotency on a second run. The query branch turns `--source` into a `where` filter, applies `--min-sim`, and prints a short excerpt of each hit with its source and page. `python -m src.cli` works because `src/__init__.py` makes `src` a package.

Run:

```bash
python -m src.cli ingest data
python -m src.cli query "What is the refund policy?" --k 3
python -m src.cli query "vacation days" --source handbook.pdf
python -m src.cli stats
```

Try the first ingest twice and watch the "new" count drop to zero. Then run a query with and without `--source` to see filtering in action. Those two checks cover the two most important behaviours in the whole pipeline.

---

## 13. Idempotent Ingestion & Updating Data


**Idempotent** = running the same operation twice yields the same state.

Idempotency is the property that makes retries safe. If a script crashes halfway through and you run it again, an idempotent operation leaves the system in exactly the state it would have reached with one clean run. Without it, every retry doubles your data and every measured count becomes meaningless. In a pipeline that costs API money per chunk, idempotency is also a budget control.

| Concern | Technique |
|---|---|
| Re-running ingest duplicates records | Deterministic IDs (content hash) + `upsert` |
| Re-embedding unchanged chunks costs money | Check which IDs exist first (done in `add_chunks`) |
| File was edited | Delete the old chunks for that `source`, then ingest again |
| File was removed | `delete(where={"source": name})` |
| Embedding model / dimension / task strategy upgraded | Create a **new collection** (e.g., `kb_gemini_v2`), re-ingest, switch over, then delete the old one |

Each row follows from the same idea: make the identity of a record something you can predict. A content hash is predictable; an auto-incrementing counter or a random UUID is not, because a rerun produces a different ID for the same text. Once IDs are stable, `upsert` turns "insert" into "make the store match this input".

The last row is the exception that proves the rule. A new embedding model produces a different geometry, so old IDs would be pointing at incompatible vectors. You cannot update those records in place; you build a new collection, re-ingest, switch callers over, and only then delete the old one. That is a blue/green migration for a vector index.

Pattern for re-indexing an edited file:

```python
store.delete_source("handbook.pdf")
store.add_chunks(build_chunks("handbook.pdf", load_file(Path("data/handbook.pdf")), 800, 100))
```

This pattern is simple and has a sharp edge: it deletes first and adds second. If embedding fails after the delete, the source is gone from the index until the next successful run. A safer sequence writes the new chunks into a fresh collection and swaps names once the write succeeds. For a local learning project the simple version is fine; for anything shared, plan the rollback before you need it.

Better: store a **file content hash** in metadata and only re-index when it changes.

A file hash is cheaper than re-embedding: one SHA-256 over the file bytes tells you whether anything changed. Store it per source (or per chunk) in metadata, compare it before ingestion, and skip the file entirely on a no-op run. The existing `make_chunk_id` already gives you per-chunk stability; the file hash adds a fast path at the file level.

---

## 14. Evaluating Retrieval Quality

This section is where the phase becomes engineering rather than demo-ware. Retrieval is measurable without any language model in the loop, so there is no excuse for shipping a knowledge base based on a few promising examples. Measure first, then decide whether to change chunking, the model, or the metric.

"It seems to work" is not engineering. Measure retrieval **before** adding an LLM on top.

A language model is very good at making a bad retrieval result sound plausible, which hides the real problem. If the answer is wrong, you need to know whether the right chunk was never retrieved or whether it was retrieved and misused. Evaluation answers that question with numbers.

### 14.1 Build an evaluation set

The quality of your metrics is capped by the quality of this set. It should look like real user questions, not like sentences copied from the documents — otherwise you are testing keyword overlap rather than semantic retrieval.

```python
# eval_set.py
EVAL_SET = [
    {"question": "How long do I have to request a refund?",   "expected_source": "policy",         "expected_text": "30 days"},
    {"question": "How do I recover my account?",             "expected_source": "faq",            "expected_text": "Forgot password"},
    {"question": "Is two-step login supported?",             "expected_source": "security-guide", "expected_text": "Two-factor"},
    # aim for 20–50 real-looking questions, ideally phrased differently from the docs
]
```

Each item has three parts. `question` is the input. `expected_source` tells you which document should have contributed. `expected_text` is a short phrase that proves the right chunk was found; using a substring instead of an exact answer keeps the check simple and robust. Phrase questions differently from the docs on purpose: "recover my account" should find a chunk that says "reset your password".

Twenty to fifty questions is enough to reveal trends. Keep the set in version control and add to it whenever production surfaces a failure — that turns bugs into regression tests.

### 14.2 Metrics

These three metrics answer different questions, and reporting only one of them gives an incomplete picture. Hit rate asks whether the answer is findable at all. MRR asks how high it was ranked. Precision asks how much noise came with it.

| Metric | Meaning |
|---|---|
| **Hit rate @k (Recall@k)** | % of questions where a correct chunk appears in the top-k |
| **MRR (Mean Reciprocal Rank)** | Average of `1/rank` of the first correct chunk (rewards ranking it high) |
| **Precision@k** | Fraction of the top-k that are relevant |

Imagine ten questions where the correct chunk is at rank 1 eight times, at rank 3 once, and missing once. With k=3, hit rate is 9/10 = 0.9. MRR is (8×1 + 1/3 + 0)/10 = 0.83. Precision varies with how many of the three returned chunks are genuinely relevant. Notice that hit rate cannot distinguish rank 1 from rank 3, while MRR can — which matters because chunks below the top are less likely to be used well by a generator.

```python
def evaluate(store, eval_set, k: int = 3) -> dict:
    hits, rr_total = 0, 0.0
    for item in eval_set:
        results = store.query(item["question"], k=k)
        rank = next((i for i, h in enumerate(results, start=1)
                     if item["expected_text"].lower() in h.text.lower()), None)
        if rank:
            hits += 1
            rr_total += 1 / rank
    n = len(eval_set)
    return {"hit_rate@k": hits / n, "mrr": rr_total / n, "k": k, "n": n}

print(evaluate(store, EVAL_SET, k=3))
```

The loop is deliberately simple. For each question it asks the store for `k` hits, scans for the first hit containing `expected_text`, and records the rank. `next(..., None)` returns `None` when no hit matches, which counts as a miss and contributes nothing to reciprocal rank. The substring test is a proxy for correctness, not a perfect one: a chunk might contain the phrase without answering the question. That is acceptable for a first metric, and it is why you should also read failures by hand in §14.4. `expected_source` is not used here; combining it with the text check would make the test stricter.

### 14.3 Experiments to run (and record in a table)

The table is a lab notebook. Change one variable per row and keep everything else fixed, otherwise you cannot attribute a change in score. That is also why each experiment needs its own collection: metric, dimension, and model are fixed at creation time, so a single collection cannot fairly compare them.

| Experiment | Hit@3 | MRR |
|---|---|---|
| chunk=300 / overlap=30 | | |
| chunk=800 / overlap=100 | | |
| chunk=1500 / overlap=200 | | |
| Embedding: gemini-embedding-001, 768-dim, RETRIEVAL_* tasks | | |
| Embedding: gemini-embedding-2, 768-dim, task prefixes | | |
| Embedding: all-MiniLM-L6-v2 (local baseline) | | |
| k=3 vs k=5 vs k=10 | | |

Each experiment needs its **own collection** (name it after the config). This builds the habit of data-driven tuning that sets strong engineers apart.

Naming collections after the configuration — for example `kb_g001_768_c800` — makes results reproducible later. Six months from now the name alone tells you what produced the number.

### 14.4 Failure analysis

Metrics tell you *that* retrieval failed; failure analysis tells you *why*. Look at the actual chunks for each miss rather than tweaking parameters blindly — most causes are visible in the text.

For each missed question, ask:
1. Is the answer actually in the data? (maybe not)
2. Was it split across two chunks? → larger chunk/overlap
3. Is the query phrased very differently? → try query rewriting (later phases)
4. Did the PDF parse badly? → inspect the raw chunk text
5. Did I use the right task type / prefix on the query side?
6. Is a bigger embedding dimension or a different model needed?

Work down this list in order. The first two questions are about your data, the next two about the query, and the last two about the embedding configuration. Starting at the bottom and changing models first is the expensive way to discover that a PDF table was parsed into nonsense.

---

## 15. Pinecone (Managed Cloud Vector DB)

Pinecone is the same idea with the operations taken away. You create an index, choose a dimension and metric, and then upsert and query over HTTP. Nothing about embeddings changes — the vectors still come from Gemini — but several API details do, and those details are what this section teaches.

Pinecone runs the infrastructure for you. Same concepts, different API. It doesn't care *who* produced the vector — only that the **dimension** and **metric** match. Here the vectors still come from Gemini.

What you gain is no server to run, automatic scaling, and features like namespaces. What you give up is local debugging, direct access to the storage files, and predictable cost at large scale. For learning, Chroma is the better teacher; for a production service without a database team, Pinecone is often the pragmatic choice.

### 15.1 Setup

You need two credentials for different jobs: `PINECONE_API_KEY` for the vector database and `GEMINI_API_KEY` for embeddings. Pinecone never creates vectors for you in this phase, so deleting one key does not remove the need for the other.

1. Create a free account at pinecone.io, create an API key.
2. `.env`: `PINECONE_API_KEY=...` (keep `GEMINI_API_KEY` too — you still need it for embeddings).
3. Install:

```bash
pip install pinecone
```

> The package was previously named `pinecone-client`; the current package is `pinecone`. Make sure you aren't mixing old tutorials with the new SDK.

The rename matters because most older tutorials use `pinecone-client` and call methods that no longer exist in the current SDK. Check `pip show pinecone` and the docs for your installed version before copying code from a blog post.

### 15.2 Create an index

An index is Pinecone's equivalent of a collection, and its dimension and metric are fixed at creation. The guard around `create_index` makes setup idempotent: rerunning the script finds the existing index and skips creation. `ServerlessSpec` chooses the cloud and region; pick one your plan allows, because creating in the wrong region is a common 4xx. `describe_index_stats()` is the sanity check that the index exists, has the dimension you expect, and — after ingestion — contains vectors.

```python
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

INDEX_NAME = "faq-demo"
DIM = 768                   # MUST equal EMBED_DIMENSIONALITY used with Gemini

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),   # pick an allowed region for your plan
    )

index = pc.Index(INDEX_NAME)
print(index.describe_index_stats())
```

Notice that `DIM = 768` must match the `EMBED_DIMENSIONALITY` used for the Gemini calls. Unlike Chroma, Pinecone will reject a vector of the wrong length outright, which is a helpful error but still a bug you have to fix by re-embedding.

### 15.3 Upsert

Here is the first real API difference. Chroma has a dedicated `documents` field; Pinecone stores vectors plus a metadata dictionary. If you want the original text back for display or for a RAG prompt, you must put it in the metadata yourself.

Pinecone stores **vectors + metadata**; the original text is *not* stored separately, so put the text (or a pointer to it) inside the metadata.

```python
vectors = embed_documents(texts)     # reuse the Gemini helper from §6

index.upsert(
    vectors=[
        {
            "id": s["id"],
            "values": vec,
            "metadata": {**s["meta"], "text": s["text"]},     # keep text for display/RAG
        }
        for s, vec in zip(snippets, vectors)
    ],
    namespace="faq",
)
```

`{**s["meta"], "text": s["text"]}` merges the existing metadata with the text under a new key. `zip(snippets, vectors)` keeps each vector paired with its source record — the same positional-alignment rule as Chroma's parallel lists. `namespace="faq"` places the records in a partition; queries must name the same namespace to see them. Batch large uploads in groups of roughly 100 and stay under the per-vector metadata size limit, or the request will be rejected.

Upsert in batches of ~100 vectors for large datasets. Metadata has a size limit per vector (check current limits).

### 15.4 Query

The query call mirrors Chroma's with different names: `vector` instead of `query_embeddings`, `top_k` instead of `n_results`, `filter` instead of `where`, and `include_metadata=True` to get your text back. The `[0]` pulls the single vector out of the one-element batch returned by `embed_query()`.

```python
res = index.query(
    vector=embed_query("Can I get my money back?")[0],   # [0] = first (only) query vector
    top_k=3,
    include_metadata=True,
    namespace="faq",
    filter={"topic": {"$eq": "billing"}},      # optional metadata filter
)
for m in res["matches"]:
    print(round(m["score"], 3), m["id"], m["metadata"]["text"])
```

> **Score semantics:** with the `cosine` metric Pinecone returns a **similarity** score (higher = better). Chroma returns a **distance** (lower = better). Don't mix them up!

Keep the inversion straight with a concrete example: a Chroma cosine distance of 0.31 corresponds to a similarity of about 0.69, and Pinecone would report roughly 0.69 as its score. If you copy a threshold from one system to the other without flipping it, you will filter out every good result.

### 15.5 Fetch, delete, namespaces

These three calls show why namespaces are useful: they give you isolated sections inside one index. A common pattern is one namespace per tenant or per environment, which mirrors a separate collection in Chroma. The `delete_all=True` form is powerful and should be guarded carefully — it is the equivalent of dropping a table's contents.

```python
index.fetch(ids=["s1"], namespace="faq")
index.delete(ids=["s1"], namespace="faq")
index.delete(delete_all=True, namespace="faq")
```

**Namespaces** partition one index into isolated sections (per tenant, per environment, per document set). Queries only see one namespace at a time.

### 15.6 Cleanup (free tier hygiene)

Managed indexes keep billing even when you are not using them. Deleting a scratch index at the end of a session is a small habit that prevents a surprising bill.

```python
pc.delete_index(INDEX_NAME)
```

### 15.7 Chroma vs Pinecone: side by side

Read this table as a translation dictionary. The concepts in the left column are the ones that matter; the right column is just syntax. The two rows that are *not* merely syntax are "stores raw text" and "score" — those change what you put into a record and how you interpret the result.

| Concept | Chroma | Pinecone |
|---|---|---|
| Container | `collection` | `index` (+ `namespace`) |
| Insert | `collection.upsert(ids, embeddings, documents, metadatas)` | `index.upsert(vectors=[{id, values, metadata}])` |
| Query | `collection.query(query_embeddings, n_results)` | `index.query(vector, top_k)` |
| Embedding source (this phase) | Gemini `client.models.embed_content` | Same Gemini embeddings |
| Stores raw text | Yes (`documents`) | No, put it in metadata |
| Score | Distance (lower better) | Similarity (higher better, for cosine) |
| Filter syntax | `where={...}` | `filter={...}` |
| Hosting | Local files / self-host | Fully managed |
| Dimension fixed at | First insert / collection metadata | Index creation |

---

## 16. Other Vector Stores (Awareness)

You are not expected to master these now. The goal is to recognize the situations in which each becomes the right answer, so that a future project does not default to whatever tool you happened to learn first.

You don't need to master these now. Know when they're appropriate:

A simple decision heuristic: use what you already run (pgvector if Postgres is central), use an embedded store while learning or prototyping (Chroma), use a managed service when operations are not your job (Pinecone), and use a dedicated engine when filtering, scale, or hybrid search become real requirements (Qdrant, Weaviate, Milvus). FAISS is a component you reach for when you are building the index yourself.

- **pgvector (Postgres):** keep embeddings in the same DB as users/orders; join vectors with relational data; one fewer service to run.

pgvector's advantage is transactional consistency: a permission change in your users table and a vector deletion happen in the same database. Its limits show up at very large vector counts and in the filtering features dedicated engines provide.
- **Qdrant / Weaviate / Milvus:** self-hosted or cloud engines with advanced filtering, hybrid search, and sharding. All can store Gemini embeddings.

These engines differ in details — filtering languages, hybrid search, clustering — but all of them accept the Gemini vectors you already know how to produce. Switching is mostly a change of client code, not a change of embedding strategy.
- **FAISS:** library for fast in-memory ANN; no metadata/persistence layer.

FAISS is excellent for benchmarking ANN algorithms and for systems where you deliberately build the surrounding storage yourself. It is a poor first choice for an application because you will end up writing metadata, persistence, and CRUD layers by hand.
- **Gemini File Search:** a managed RAG tool that handles chunking, embedding, and retrieval for you — great for production, but it hides the mechanics you're learning here.

Managed RAG tools trade transparency for speed of delivery. They are a reasonable production choice once you understand the mechanics — which is exactly what this phase is giving you. Before this phase, using one would have meant trusting a black box.
- **Hybrid search** (vector + keyword/BM25): improves queries with exact terms (product codes, names). Many DBs support it natively.

Hybrid search exists because vectors are good at meaning and bad at exact strings. A query for "model XJ-900" needs keyword matching, while "how do I return this?" needs semantics. Combining both usually beats either alone.

---

## 17. Capstone Project: Knowledge Base CLI

This project is the portfolio artifact of the phase. It forces you to combine retrieval, persistence, idempotency, filtering, and measurement into one system someone else can run — which is a very different skill from following a tutorial step by step.

**Objective:** A portfolio-grade, framework-free retrieval system with Gemini embeddings.

The "framework-free" constraint is deliberate. With no LangChain to hide the steps, your README and code have to show exactly how a query becomes vectors and then chunks.

**Requirements**

Read the requirements as a checklist of the phase's learning goals. Each one corresponds to a section you just completed.

1. Ingest PDFs/TXT/MD from a folder (§12 pipeline).
2. Persistent Chroma storage with cosine distance, model-name and dimension safety checks.
3. Idempotent ingestion (re-running costs nothing; edited files re-index cleanly).
4. Query command with `--k`, `--source` filter, and a similarity threshold.
5. Evaluation script that reports Hit@k and MRR on a 20+ question set.
6. README with architecture diagram, setup steps (including `GEMINI_API_KEY`, model name, dimensionality, and task types), example queries, and evaluation results table.
7. Unit tests for chunking and ID generation; mocked embedding function so tests don't call the Gemini API.

Requirement 7 is the one most people skip and the one that most signals engineering maturity. Mocking the embedder makes tests fast, free, and deterministic — and it forces your code to have a clean boundary around the API call.

**Stretch goals**

These are not extra chores; each one teaches a specific architectural lesson. Swapping embedders behind one interface teaches abstraction. A Pinecone backend teaches that storage is replaceable. File hashing teaches change detection. An answer command shows how little RAG actually adds on top of retrieval — the hard part is already done here.

- Add a final "answer" command: take the top-k chunks, build the grounded prompt from Phase 2 §12, call a Gemini chat model with `client.interactions.create(...)` (or `client.models.generate_content(...)`), and print the answer with source citations. (This is a complete RAG pipeline; Phase 4 formalizes and improves it.)
- Swap in a local `sentence-transformers` embedder behind the same `embed_documents` / `embed_query` interface and compare metrics.
- Add a `gemini-embedding-2` backend behind that interface (own collection / re-embed — embedding spaces are incompatible).
- Add file-hash-based change detection.
- Add a Pinecone backend behind a common `VectorStore` interface (abstract base class) so the CLI can switch via an environment variable.

**Definition of done**

The ten-minute test is a usability benchmark, not a formality. If a new user cannot get from a clone to a correct answer that quickly, some configuration is implicit in your head instead of written down. The evaluation table proves you compared alternatives rather than picking settings by intuition.

- A new user can clone, set `.env` (including `GEMINI_API_KEY`), run `ingest` then `query`, and see correct, cited results in under 10 minutes.
- Your evaluation table shows at least three configurations you compared.

---

## 18. Troubleshooting & Common Mistakes

Use this table as a diagnostic order of operations, not a list to skim only when something breaks. Work from the outside in: first authentication and connectivity, then configuration (model, dimension, metric), then data (chunks, metadata), and only then relevance. A surprising number of "retrieval is bad" reports turn out to be an invalid key or a stale collection.

| Symptom | Likely cause | Fix |
|---|---|---|
| `401` / `403` / "API key not valid" | Missing/wrong `GEMINI_API_KEY`, or project not verified | Create a key at <https://aistudio.google.com/apikey>, put it in `.env`, restart Python |
| `404 model_not_found` | Wrong model code | Use `gemini-embedding-001` or `gemini-embedding-2` exactly as named |
| `429` rate limit | Too many requests | Exponential backoff (§12.5); reduce batching |
| `429` daily quota exhausted | Free-tier quota used up | Wait for reset or tier up; backoff won't help |
| `InvalidDimensionException` / dimension mismatch | Queried with a different embedding model/dimension than stored | Same model + `EMBED_DIMENSIONALITY` for ingest and query; recreate collection if you changed either |
| Results look random | Mixed models, wrong metric, wrong task type, or bad chunks | Verify model, dimension, task type, use cosine, print chunks |
| Good chunks but poor ranking | Used `RETRIEVAL_DOCUMENT` for the query (or vice versa) | Use `RETRIEVAL_QUERY` for queries, `RETRIEVAL_DOCUMENT` for documents (or consistent v2 prefixes) |
| `gemini-embedding-2` returns one vector for a list of texts | v2 aggregates multiple inputs | Embed one text per call, or use the Batch API |
| Duplicates after re-running | Random/incrementing IDs | Deterministic hash IDs + `upsert` |
| `ValueError: ... metadata` | `None` / list / dict values in metadata | Use scalar values only; omit `None` |
| Stale answers after editing docs | Text updated but not the embedding | Re-embed on update, or delete & re-ingest |
| Nothing found though data exists | Filter too strict / typo in metadata key | Test `collection.get(where=...)` first |
| Distances > 1 and confusing | Default `l2` space | Create collection with `cosine` |
| Results always returned, even irrelevant ones | k-NN always returns k | Apply a similarity threshold |
| Data "disappears" between runs | Used `EphemeralClient` or a different `path` | Use `PersistentClient` with a fixed path |
| Slow ingestion | One API call per chunk | Batch texts in a single `embed_content` call with `gemini-embedding-001` (50–100/request) |
| High cost | Re-embedding unchanged files | Check existing IDs/hashes first |
| Pinecone 4xx on create | Wrong region/plan or dimension | Check allowed regions & dimension (must equal `EMBED_DIM`) |
| Chroma errors after upgrade | Storage format/API changed between versions | Pin versions; read the migration notes; re-ingest if needed |

When a row does not fit, isolate the layers. Call `embed_content` alone and print the vector length. Then call `collection.get()` with no filter and count the records. Then call `query()` with no filter and inspect distances. The first layer that surprises you is where to look. Keeping that order turns an afternoon of guessing into a ten-minute check.

---

## 19. Exercises

Do these in order the first time; the groups build on each other. For each one, predict the outcome before you run the code, then write down what actually happened. That small habit is what turns an exercise into evidence you can use later.

A note on the "under the hood" group: exercise 17 looks optional because it is not about an API, but it is the one that makes the opening table of this phase concrete. Measuring brute force against an index yourself is how the recall/latency trade-off stops being a sentence in a tutorial.

**Basics**
1. Run `core_task.py` and add 10 more snippets of your own; write 5 test queries and record the top result for each.
2. Query with the exact text of a stored snippet. What distance do you expect? Verify.
3. Create two collections with `l2` and `cosine`; compare distances for the same query. Explain differences.

**Gemini SDK & settings**
4. Print `len(result.embeddings[0].values)` with and without `output_dimensionality`. Confirm 3072 vs. 768.
5. Embed the same text with `task_type="RETRIEVAL_DOCUMENT"` and `task_type="RETRIEVAL_QUERY"`; compare the vectors. Why are they different?
6. Run the whole eval set once with `RETRIEVAL_QUERY` for queries and once with `RETRIEVAL_DOCUMENT` for queries; measure the Hit@3 drop.

**CRUD & metadata**
7. Add a `year` field; query only records with `year >= 2024`.
8. Update a document's text with and *without* updating its embedding; show how search behaves in each case.
9. Implement `delete_source()` and verify counts before/after.

**Pipeline**
10. Ingest a real 30+ page PDF. Print 10 random chunks and judge their quality; adjust cleaning/chunking.
11. Make ingestion idempotent; run it three times and prove the record count doesn't change.
12. Add a `file_hash` metadata field and skip unchanged files.

**Evaluation**
13. Create a 25-question evaluation set. Report Hit@1/3/5 and MRR for three chunk sizes.
14. Compare `gemini-embedding-001` vs. `gemini-embedding-2` (re-embed into a separate collection — the spaces are incompatible) and a local sentence-transformers model on the same set.
15. Pick 5 failed queries and write a short root-cause analysis.

**Cloud**
16. Reproduce the core task in Pinecone using a namespace; document the API differences from Chroma.

**Under the hood**
17. Compare query latency for brute-force NumPy vs. Chroma at 1k, 10k, and 50k synthetic random vectors (use `np.random`). Plot the results.

---

## 20. Phase 3 Checklist & Interview Questions

Use the checklist as a closed-book self-test. Try to explain each item out loud, from memory, before you check the section. If you can only recognise the idea when you reread it, you are not ready to build without the tutorial open.

### You're ready for Phase 4 (RAG pipeline) if you can…

- [ ] Explain why vector databases exist and what HNSW does at a high level
- [ ] Create persistent Chroma collections and choose the right distance metric
- [ ] Embed with the `google-genai` SDK (`client.models.embed_content`) and store/query **without any framework**
- [ ] Use `RETRIEVAL_DOCUMENT` for documents and `RETRIEVAL_QUERY` for queries (or task prefixes with `gemini-embedding-2`)
- [ ] Set `output_dimensionality` and renormalize reduced-dimension `gemini-embedding-001` vectors
- [ ] Interpret `query()` results (nested lists, distances vs. similarity)
- [ ] Perform add/upsert/get/update/delete operations correctly
- [ ] Use metadata filters (`where`, `$and`, `$in`) and design a metadata schema
- [ ] Build an idempotent ingestion pipeline with deterministic IDs
- [ ] Apply similarity thresholds
- [ ] Measure retrieval with Hit@k and MRR and compare configurations
- [ ] Describe the differences between Chroma and Pinecone usage
- [ ] Explain consequences of changing embedding models, dimensions, or task types

### Interview-style questions

For each question, aim for three layers: what the thing is, why it exists, and what breaks if you get it wrong. That structure is exactly what a good engineering answer sounds like, and most of these questions have a "what breaks" answer you have already seen in this phase — stale vectors, dimension mismatches, missing tenant filters, or k-NN returning irrelevant rows.

1. What does a vector database provide that a NumPy array of embeddings doesn't?
2. Explain approximate nearest neighbor search and the recall/latency trade-off.
3. What is HNSW, in simple terms?
4. Why must the same embedding model (and dimension) be used for indexing and querying?
5. Google's retrieval embeddings offer `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY`. Why use different task types, and what breaks if you mix them?
6. Distance vs. similarity: how do Chroma and Pinecone differ in what they return?
7. How would you handle updated or deleted documents in a vector index?
8. How do you prevent duplicate chunks when ingesting repeatedly?
9. How would you isolate data between customers in a multi-tenant RAG app?
10. Your retrieval returns irrelevant chunks. List five things you'd investigate.
11. How would you evaluate retrieval quality without any LLM involved?
12. When would you choose pgvector over a dedicated vector DB (and vice versa)?
13. What changes when you move from `gemini-embedding-001` to `gemini-embedding-2` (task types, aggregation, multimodal input, collection migration)?

### Further reading

Read these selectively rather than top to bottom. When a concept here feels shaky, go to the source that defines it — the Gemini docs for task types and normalization, the Chroma or Pinecone docs for exact API arguments, and the HNSW paper only if you want the graph construction details.

- Gemini Embeddings docs (aistudio.google.com/docs/embeddings): models, task types, dimensionality, normalization
- Gemini API key setup: <https://aistudio.google.com/apikey>
- Chroma + Google Gemini integration (docs.trychroma.com/integrations/embedding-models/google-gemini)
- Pinecone docs (docs.pinecone.io): quickstart, namespaces, metadata filtering
- HNSW paper: *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (Malkov & Yashunin)
- ANN-Benchmarks (ann-benchmarks.com)

---

### What's next?

You now understand the entire retrieval half of RAG from first principles. **Phase 4** connects retrieval to generation: the full RAG pipeline (retrieve → build grounded prompt → generate with Gemini → cite), prompt design, query rewriting, re-ranking, and answer evaluation. Phase 5 (LangChain) will then feel like convenient shorthand for code you've already written by hand.

When you reach Phase 5, remember that a framework's "vector store" and "retriever" objects are the same pieces you just assembled: an embedding call, a collection with a metric, a query, and a threshold. Nothing about that changes when a library wraps it.

**Previous:** [Phase 2](./phase-2-core-ai-concepts.md) · **Next:** [Phase 4 — Building RAG End to End](./phase-4-building-rag-end-to-end.md)
