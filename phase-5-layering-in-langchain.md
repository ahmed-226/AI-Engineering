# Phase 5: Layering in LangChain

## Table of Contents

1. [Learning Objectives](#1-learning-objectives)
2. [Why LangChain, and Why Now?](#2-why-langchain-and-why-now)
3. [Mental Model: Manual RAG vs LangChain](#3-mental-model-manual-rag-vs-langchain)
4. [Setup](#4-setup)
5. [Core Concept: Documents](#5-core-concept-documents)
6. [Document Loaders](#6-document-loaders)
7. [Text Splitters](#7-text-splitters)
8. [Embeddings and Vector Stores](#8-embeddings-and-vector-stores)
9. [Chat Models and Prompt Templates](#9-chat-models-and-prompt-templates)
10. [LCEL: LangChain Expression Language](#10-lcel-langchain-expression-language)
11. [Rebuilding Your RAG Pipeline with LCEL](#11-rebuilding-your-rag-pipeline-with-lcel)
12. [Returning Sources and Structured Output](#12-returning-sources-and-structured-output)
13. [Conversational RAG (Chat History)](#13-conversational-rag-chat-history)
14. [Streaming, Batching, Retries](#14-streaming-batching-retries)
15. [Debugging and Observability](#15-debugging-and-observability)
16. [Re-running Your Phase 4 Evaluation](#16-re-running-your-phase-4-evaluation)
17. [Best Practices and Pitfalls](#17-best-practices-and-pitfalls)
18. [Exercises and Mini-Project](#18-exercises-and-mini-project)
19. [Self-Check Checklist](#19-self-check-checklist)

---

## 1. Learning Objectives

By the end of this phase you will be able to:

- Explain what LangChain abstracts and what it does **not** magically fix.
- Load PDFs, Markdown, and web pages with **document loaders**.
- Split documents with `RecursiveCharacterTextSplitter` and `MarkdownHeaderTextSplitter`.
- Write reusable **prompt templates**.
- Compose pipelines with **LCEL** (`|`, `RunnablePassthrough`, `RunnableParallel`, `RunnableLambda`).
- Rebuild your Phase 4 RAG pipeline in ~40 lines and return answers **with sources**.
- Add conversation memory via query rewriting.
- Trace and debug chains.
- Re-use your Phase 4 evaluation set to prove the LangChain version is *at least as good*.
- Explain why the `Embeddings` adapter in §8 keeps this phase vector-compatible with Phase 4's `gemini-embedding-2` setup.

"Layering" here means putting a standardised interface on top of code you already understand. Nothing about retrieval, embeddings or prompting changes conceptually. What changes is that LangChain gives every piece the same shape — a `Runnable` you can call with `.invoke()`, `.batch()`, `.stream()` — so you can swap pieces and compose them without rewriting plumbing. Because you are using Gemini, the one provider-specific class you need to know is `ChatGoogleGenerativeAI`; everything else in this phase is provider-neutral.

### What "layering" means in this phase

"Layering" is not a new architecture and it is not a smarter model. It means wrapping each stage of the pipeline you already built in Phase 4 with a uniform interface, so that stages can be connected, swapped, and inspected the same way. Underneath the wrapper the work is identical: the same documents are split, the same `gemini-embedding-2` vectors are written to Chroma, the same cosine search runs, and the same system instruction grounds Gemini in retrieved text.

Concretely, the layer adds three things:

- **A common shape.** A loader, a splitter, a retriever, a prompt, and a chat model all become objects you can call with `.invoke()`. That is what makes `|` composition possible.
- **A common data contract.** Text in, `Document` objects out; `Document` objects in, vectors out; a string in, an answer out. Because every seam has a known type, you can replace one piece without touching its neighbours.
- **A common set of behaviours.** Streaming, batching, async execution, retries, and tracing are implemented once by the `Runnable` base class and inherited by every component.

What the layer does *not* do is make bad retrieval good. If the wrong chunk is in the prompt, LangChain will deliver that wrong chunk to Gemini with perfect reliability. The abstraction saves you plumbing, not judgement. That is why Phase 4 came first, and why §16 makes you re-run the same evaluation instead of assuming the refactor helped.

For your Gemini setup the boundary is especially clean. Two pieces are provider-specific — `ChatGoogleGenerativeAI` and the `GeminiEmbeddings` adapter in §8. Every other object in this phase is provider-neutral LangChain code. Keep those two pieces isolated and a model or SDK change stays a two-file edit.

### How to study this phase

Build the files in order: `config.py` → `store.py` → `loaders.py` → `splitting.py` → `chain.py` → `conversational.py` → `evaluate.py`. After each file, run its `if __name__ == "__main__"` block and print the intermediate value (a `Document`, a chunk, a retriever result). Do not wait until the end to debug — the whole point of LCEL is that each piece is independently inspectable. Keep Phase 4 open beside you: whenever this phase introduces a LangChain object, find the Phase 4 function that does the same job.

Read that as a dependency order, not a suggestion. `store.py` comes early because everything downstream needs a retriever; `evaluate.py` comes last because it needs the whole chain to exist before it can measure anything. If you jump straight to `chain.py` before you can print a retriever result, a failure might live in any of three files and you will not know which one.

The habit that pays off most here is printing the value at each seam. Print a `Document` after loading, a chunk after splitting, a `list[Document]` after retrieval, the formatted `<context>` string after `format_docs`, and the final prompt before it goes to Gemini. Five print statements turn a mysterious "wrong answer" into an obvious "wrong chunk" or "bad prompt" in seconds. This is the same debugging discipline Phase 4 taught you; LangChain does not replace it, it just gives you more seams to inspect.

---

## 2. Why LangChain, and Why Now?

The short answer to "why now?" is that you have just paid the cost of understanding the pipeline the hard way. Phase 4 made you write each stage yourself, so every arrow in the flow is a decision you have already made at least once. LangChain is worth learning at this point precisely because you can recognise what it is hiding. Learn it first and `as_retriever()` is a magic incantation; learn it second and it is a one-line shorthand for code you could still write by hand.

Because you built RAG by hand, you already know that it consists of: load ➔ split ➔ embed ➔ store ➔ retrieve ➔ prompt ➔ generate. LangChain provides:

| Benefit | Example |
|---|---|
| **Integrations** | 100s of loaders, vector stores, and model providers behind one interface |
| **Standard interfaces** | Swap Chroma for Qdrant, or one Gemini model for another, with a one-line change |
| **Composability** | Pipelines built from small "Runnables" with streaming, batching, async for free |
| **Ecosystem** | LangSmith tracing (§15.2), LangGraph agents (Phase 6) |

Read the table as four different kinds of value. *Integrations* save the most time: there is no reason to hand-write a PDF parser or a Chroma client when maintained versions exist. *Standard interfaces* save the most future work: the chain you write in §11 does not mention Chroma or Gemini, so changing either is a configuration edit. *Composability* changes how you structure code — instead of nested function calls you get a flat, readable pipeline that inherits streaming and batching. *Ecosystem* is the long-term payoff: tracing and agents are built on the same `Runnable` abstraction, so the skills transfer directly to Phase 6.

For your Gemini setup, the "standard interface" payoff is concrete: `ChatGoogleGenerativeAI` exposes the same `.invoke()` / `.stream()` / `.batch()` methods that any other LangChain chat model would. Changing `GEMINI_MODEL` in `.env` from `gemini-4-hydrogen` to `gemini-2.5-flash` does not touch a single line of chain code. That is the abstraction working as intended.

And the honest trade-offs:

- Extra abstraction can hide what's happening. This is why you learned the manual version first.
- The library evolves quickly. Old tutorials use deprecated APIs (`LLMChain`, `RetrievalQA`, `ConversationalRetrievalChain`). Prefer **LCEL** and the current docs.
- You don't *need* LangChain for every project. A 100-line manual pipeline is sometimes the better choice. Good engineers know when.
- The Gemini SDK itself has two generations. The current one is `google-genai` (`genai.Client()`); the older `google-generativeai` (`GenerativeModel`, `generate_content`) has different object names and will not work with the code below. `langchain-google-genai` uses the current SDK underneath.

Those trade-offs are not reasons to avoid LangChain; they are reasons to be deliberate about where it goes. The practical rule is to keep the framework at the orchestration layer and keep your domain decisions — chunking policy, metadata schema, refusal wording, evaluation — in ordinary modules you control. That is exactly how the files in this phase are arranged: `config.py`, `splitting.py`, and `evaluate.py` are plain Python; only `chain.py` and `conversational.py` are largely LangChain composition.

---

## 3. Mental Model: Manual RAG vs LangChain

| Your Phase 4 code | LangChain equivalent |
|---|---|
| `load_and_chunk_directory()` | Document loaders + text splitters |
| `Chunk` dataclass | `Document(page_content, metadata)` |
| `embed_texts()` / `prepare_query()` | A custom `GeminiEmbeddings(Embeddings)` adapter (§8) that calls the *same* `google-genai` code |
| Chroma client code | `Chroma` vector store (`langchain-chroma`) |
| `retrieve()` | `vectorstore.as_retriever(search_kwargs={"k": 4})` |
| `build_user_prompt()` | `ChatPromptTemplate` |
| `generate()` | `ChatGoogleGenerativeAI` (`langchain-google-genai`) |
| `answer_question()` | An LCEL chain: `retriever \| prompt \| llm \| parser` |

Read the table left to right as a translation exercise, not as a list of unrelated APIs. Each row is the same job done under a different name. Where your Phase 4 code called a function, LangChain usually calls a method on an object; where you passed a dictionary around, LangChain usually passes a `Document`. The arguments changed, but the dataflow did not — a question still goes in, a ranked set of text chunks comes back, and those chunks still end up inside a prompt.

The one row that needs a decision is embeddings. LangChain offers `GoogleGenerativeAIEmbeddings`, but its defaults (a different default model and `task_type` settings) do not match Phase 4's `gemini-embedding-2` + text-prefix format. Using it would silently put your data in a different vector space, so §8 wraps your existing embedding code in the two-method `Embeddings` interface instead. That is a normal, supported LangChain pattern — not a workaround.

Nothing new conceptually, just standardised parts and a composition syntax.

If that sentence feels too tidy, test it against the embeddings row. It is the one place where "standardised parts" is not quite free: LangChain's built-in Gemini embedding class makes different default choices from your Phase 4 code, and defaults in an embedding model are not cosmetic — they decide where every vector lands in space. The adapter in §8 exists to keep this one row honest. Everything else in the table really is a rename.

---

## 4. Setup

LangChain is split into several packages. Install only what you need.

```bash
pip install langchain langchain-core langchain-community langchain-text-splitters \
            langchain-chroma langchain-google-genai google-genai langsmith \
            pypdf beautifulsoup4 python-dotenv
```

| Package | Contains |
|---|---|
| `langchain-core` | Base abstractions: Runnables, prompts, messages, `Document`, `Embeddings` |
| `langsmith` | Tracing client and SDK for runs, feedback, datasets (§15.2) |
| `langchain-community` | Many third-party loaders/integrations |
| `langchain-text-splitters` | All text splitters |
| `langchain-chroma` | Chroma vector store integration |
| `langchain-google-genai` | `ChatGoogleGenerativeAI` and `GoogleGenerativeAIEmbeddings` |
| `google-genai` | Official Gemini SDK; imported directly by our embedding adapter |
| `pypdf`, `beautifulsoup4` | PDF and web loaders |

The package split looks bureaucratic until you notice what it buys you. `langchain-core` is the small, stable bottom layer that defines `Document`, `Runnable`, prompts, and embeddings — the vocabulary every other package shares. Everything above it is optional: you install `langchain-chroma` only if you use Chroma, `langchain-google-genai` only if you use Gemini, and a loader package only for the file types you actually ingest. Installing the whole ecosystem would pull in dozens of provider SDKs you will never call, each with its own version conflicts.

`langchain-google-genai` depends on `google-genai`, but we list both because `src/store.py` imports `from google import genai` directly — the same package Phase 4 used. Keeping one version of that SDK in the project avoids the classic "two Gemini SDKs installed" failure.

Project layout:

```
rag-langchain/
├── data/
│   ├── docs/               # .md files
│   └── pdfs/               # .pdf files
├── eval/golden_set.json    # reuse from Phase 4
├── src/
│   ├── config.py
│   ├── loaders.py
│   ├── splitting.py
│   ├── store.py
│   ├── chain.py
│   ├── conversational.py
│   └── evaluate.py
├── scripts/ingest.py
├── .env
└── requirements.txt
```

`.env` — the same keys you already use in Phases 2–4:

The layout follows one rule: one module per stage, so a stage can be tested or replaced on its own. `loaders.py` and `splitting.py` are ingestion; `store.py` is shared by ingestion and querying; `chain.py` and `conversational.py` are the online path; `evaluate.py` is the measuring stick. Keeping `config.py` separate matters more than it looks — by the end of the phase you will change model IDs, chunk sizes, and retrieval depth several times, and you want exactly one file to edit.

```
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-4-hydrogen
EMBEDDING_MODEL=gemini-embedding-2
```

`src/config.py`
```python
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIM = 768                # 768 / 1536 / 3072 for gemini-embedding-2
CHROMA_PATH = "chroma_lc"
COLLECTION_NAME = "docs"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
```

Reading the model IDs from `.env` rather than hardcoding them matters. Google ships new Gemini models frequently; your account's access may differ from someone else's. Current Gemini 4 codes include `gemini-4-carbon`, `gemini-4-neon` and `gemini-4-hydrogen`; older `gemini-2.5-flash` is often available as a cheaper fallback. Change one line in `.env`, restart Python, and the whole chain follows.

We pass `api_key=config.GEMINI_API_KEY` explicitly to the model in §9 and §11. LangChain also reads `GOOGLE_API_KEY` first and `GEMINI_API_KEY` as a fallback automatically, but being explicit means your course's existing `.env` works regardless of which variable name a particular LangChain version prefers.

> **Version note:** LangChain's APIs and import paths change between releases. If an import fails, check the official docs for your installed version. Pin versions in `requirements.txt` (`pip freeze`) once things work.

### 4.1 Name mapping: OpenAI/Anthropic tutorials → Gemini

This table is the quick answer to "why does that tutorial's code not work with my key?" Save it.

Most of the pain behind those questions comes from two changes that have nothing to do with LangChain itself. First, the Gemini SDK has two generations with different object names, so a tutorial written against the old `google-generativeai` package cannot be pasted into a `google-genai` project. Second, Gemini 3+ models return content as structured blocks rather than a plain string, so code that reads `response.content` as text produces something that looks like JSON instead of an answer. The table quietly handles both.

| A tutorial written for OpenAI / Anthropic says | Use here | Why it differs |
|---|---|---|
| `from langchain_openai import ChatOpenAI` | `from langchain_google_genai import ChatGoogleGenerativeAI` | Different provider package |
| `from langchain_anthropic import ChatAnthropic` | `from langchain_google_genai import ChatGoogleGenerativeAI` | Different provider package |
| `ChatOpenAI(model="gpt-...", temperature=0)` | `ChatGoogleGenerativeAI(model=config.LLM_MODEL, api_key=config.GEMINI_API_KEY)` | Model ID and key name are Gemini-specific; temperature is left at the API default for Gemini 3+/4 |
| `OpenAIEmbeddings()` / `HuggingFaceEmbeddings()` | `GeminiEmbeddings()` from `src/store.py` (§8) | Keeps Phase 4's `gemini-embedding-2` format |
| `GoogleGenerativeAIEmbeddings(model=...)` | Available, but see §8 before using it | Different default model / `task_type` → different vector space |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | `GEMINI_API_KEY` in `.env` | Get a key at <https://aistudio.google.com/apikey> |
| `model="gpt-4o"` | `model="gemini-4-hydrogen"` (or another ID from the docs) | Gemini model codes |
| `response.content` assumed to be a string | `response.text`, or let `StrOutputParser()` handle it | Gemini 3+ returns content *blocks* |
| `max_tokens=800` on every model | Usually omit it | Thinking models spend output tokens on reasoning; a low cap truncates answers |

---

## 5. Core Concept: Documents

LangChain needs a single currency that every stage agrees on, and that currency is `Document`. Loaders emit them, splitters split them, vector stores index them, retrievers return them, and your prompt formatter reads them. Once you accept that contract, the pipeline becomes a sequence of list-to-list transformations rather than a pile of special cases.

Everything in LangChain's data pipeline is a `Document`:

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Refunds are available within 30 days of purchase.",
    metadata={"source": "refund_policy.md", "section": "Eligibility"},
)
```

A `Document` is just two fields: the text to embed and a dictionary of facts about it. That is deliberately close to Phase 4's `Chunk` dataclass, so the mental jump is small. The important discipline is to keep `metadata` flat and predictable: Chroma only accepts strings, numbers and booleans as metadata values, and your citation code later will read `metadata["source"]` and `metadata["chunk_id"]` by name.

Loaders produce `Document`s, splitters transform lists of `Document`s into smaller `Document`s, and vector stores store/return them. Metadata flows through the entire pipeline, so keep it clean.

Think of `page_content` as the payload and `metadata` as the shipping label. The embedding model only ever sees the payload; the retriever and your citation code only ever read the label. That separation is why a prefix added at embed time (§8) does not appear in the chunk text displayed to the user — the label and payload travel together but are used by different consumers. If you ever find a chunk whose displayed text differs from what the model saw, inspect both fields: one of them has been transformed in place.

---

## 6. Document Loaders

A loader's job is narrower than it looks: it turns one external source into a list of `Document` objects and attaches whatever metadata the source naturally provides. It does not clean, chunk, or embed anything. Keeping that boundary clear helps when extraction looks wrong — a garbled table is a loader problem, while a cut-off sentence is a splitter problem (§7), and confusing the two sends you editing the wrong file.

### 6.1 Markdown / text files

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

md_loader = DirectoryLoader(
    "data/docs",
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    show_progress=True,
)
md_docs = md_loader.load()
print(len(md_docs), md_docs[0].metadata)   # {'source': 'data/docs/refund_policy.md'}
```

`DirectoryLoader` walks the folder and delegates each file to `TextLoader`. `loader_kwargs` is passed through to that inner loader, which is why `encoding` lives there rather than on the directory loader itself. The `source` metadata entry is added automatically.

Keeping markdown as raw text (rather than converting it) preserves the `#` headings, which lets `MarkdownHeaderTextSplitter` work later.

That is a small but real design choice. Converting Markdown to HTML and back would flatten the heading structure into formatting, throwing away the very signals §7.2 uses to keep sections intact. Raw text is also easier to diff, easier to inspect in a terminal, and cheaper to re-index when a document changes.

### 6.2 PDFs

```python
from langchain_community.document_loaders import PyPDFLoader

pdf_docs = PyPDFLoader("data/pdfs/handbook.pdf").load()
# One Document per PAGE; metadata includes 'source' and 'page'
print(len(pdf_docs), pdf_docs[0].metadata)
```

Loading a whole folder of PDFs:

```python
from langchain_community.document_loaders import PyPDFDirectoryLoader
pdf_docs = PyPDFDirectoryLoader("data/pdfs").load()
```

One `Document` per page is the useful default because page numbers become citations. It also means a very long page becomes one very long chunk candidate, which §7's size splitter will then break up.

The page number is doing double duty here. It is a citation a human can verify ("handbook.pdf, p. 12") and a stable key component for chunk IDs, so re-ingesting the same PDF overwrites the same vectors instead of adding duplicates. If you switched to one `Document` per file, you would lose both.

Print a sample before you trust any loader. A loader that silently returns an empty string is worse than one that crashes, because the pipeline will keep running and retrieval will quietly return nothing useful for that source.

**PDF reality check:**

- Scanned PDFs (images) return empty text. You need OCR (e.g. `unstructured`, Tesseract, or a cloud document-AI service).
- Multi-column layouts, headers/footers, and tables often extract badly. Always print a sample page and inspect it.
- Page numbers in metadata make great citations ("handbook.pdf, p. 12").

### 6.3 Web pages

```python
from langchain_community.document_loaders import WebBaseLoader

web_docs = WebBaseLoader(
    web_paths=[
        "https://docs.python.org/3/tutorial/introduction.html",
    ]
).load()
print(web_docs[0].metadata)
print(web_docs[0].page_content[:300])
```

Web pages carry navigation menus, cookie banners, and footers. Clean them by passing BeautifulSoup parse filters:

```python
import bs4
loader = WebBaseLoader(
    web_paths=["https://example.com/blog/post"],
    bs_kwargs={"parse_only": bs4.SoupStrainer(["article", "main"])},
)
```

`SoupStrainer(["article", "main"])` tells BeautifulSoup to parse only those tags, so the resulting `page_content` is the article body rather than the whole page chrome. Inspect a sample before indexing — silenced navigation text wastes embedding calls and pollutes retrieval.

> Be a good citizen: respect `robots.txt`, rate-limit, and check licensing/terms before scraping.

Web loading is the least deterministic source in this phase. A site can change its markup overnight, so the `SoupStrainer` filter that works today may drop the article body next month. Treat scraped content as a cache you refresh deliberately, not a live dependency, and keep the URL in `metadata["source"]` so a bad answer can be traced back to the page it came from.

### 6.4 A unified loader module

`src/loaders.py`
```python
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    DirectoryLoader, TextLoader, PyPDFDirectoryLoader, WebBaseLoader,
)


def load_all(
    md_dir: str = "data/docs",
    pdf_dir: str = "data/pdfs",
    urls: list[str] | None = None,
) -> list[Document]:
    docs: list[Document] = []

    if Path(md_dir).exists():
        docs += DirectoryLoader(
            md_dir, glob="**/*.md", loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        ).load()

    if Path(pdf_dir).exists():
        docs += PyPDFDirectoryLoader(pdf_dir).load()

    if urls:
        docs += WebBaseLoader(web_paths=urls).load()

    # Normalise metadata so downstream code can rely on 'source' being a short name
    for d in docs:
        d.metadata["source"] = Path(d.metadata.get("source", "unknown")).name \
            if not str(d.metadata.get("source", "")).startswith("http") \
            else d.metadata["source"]
    return docs
```

The `if Path(...).exists()` guards let you run the project with only one kind of source while you are learning. The normalisation loop matters for citations: without it, a Markdown file might be labelled `data/docs/refund_policy.md` while a web page is labelled with a full URL, and your source display becomes inconsistent. Anything that starts with `http` is left intact because a URL has no useful filename.

Notice that the normalisation happens once, centrally, rather than in each loader. That is the right place for it: every downstream consumer then gets the same `source` format, and adding a fifth loader later cannot silently break citations. If you find yourself writing the same metadata cleanup in two loaders, move it into this loop.

### 6.5 Other loaders worth knowing

`CSVLoader`, `JSONLoader`, `UnstructuredFileLoader` (many formats, includes OCR), `GitLoader`, `NotionDirectoryLoader`, `GoogleDriveLoader`, `ConfluenceLoader`. The pattern is always the same: `loader.load()` returns `list[Document]`. There's also `lazy_load()` for memory-efficient streaming of large corpora.

`lazy_load()` returns an iterator instead of a list, which keeps memory flat when a corpus is larger than RAM. It is a good habit for ingestion jobs, although the splitters in §7 expect a list, so you would typically `list(loader.lazy_load())` or feed batches through.

The choice between `load()` and `lazy_load()` is really a choice about memory. `load()` materialises every `Document` at once, which is fine for a few thousand pages and simple to debug. `lazy_load()` yields documents one at a time, which matters when the corpus is larger than RAM — but you must still batch them into a list before splitting, so the saving is bounded by your batch size.

---

## 7. Text Splitters

Splitting is where most RAG quality is decided, and it is the stage LangChain makes look most trivial. A few parameters — chunk size, overlap, separator order — quietly determine whether an answer lives in one retrievable chunk or is smeared across two that never rank high enough. Phase 4 made you choose these values by hand; here the same values live in `config.py` and the same trade-offs apply.

### 7.1 RecursiveCharacterTextSplitter (your default)

It tries to split on `"\n\n"`, then `"\n"`, then `" "`, then characters, keeping semantically related text together. It's the production-standard baseline and is equivalent to (a better version of) the chunker you wrote in Phase 4.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    add_start_index=True,        # adds 'start_index' to metadata
)
chunks = splitter.split_documents(docs)
print(len(docs), "docs ->", len(chunks), "chunks")
```

The separator order is the whole idea: paragraphs are the best natural boundary, so the splitter only falls back to lines, then spaces, then raw characters if a single paragraph is still too long. `add_start_index=True` records the character offset of each chunk in the original document, which is handy when you want to highlight the exact passage in the UI.

`chunk_overlap` is the other parameter worth understanding. Repeating 150 characters at the boundary means a sentence straddling two chunks appears in full in at least one of them, which raises the chance that retrieval captures it. The cost is duplication: more chunks, more vectors, more storage, and a slightly higher chance that near-identical text crowds the top-k results. The 800/150 values in `config.py` are a reasonable starting point, not a law — Phase 4's experiments are the right way to choose them for your corpus.

**Token-aware splitting** (LLM and embedding limits are in tokens, not characters):

```python
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=300, chunk_overlap=50
)
```
(Requires `pip install tiktoken`.)

`tiktoken` is OpenAI's tokenizer package, but it needs no API key and is usable as a rough proxy here. It is *not* Gemini's tokenizer, so treat the numbers as an approximation: `gemini-embedding-2` accepts up to 8,192 input tokens, and the simpler character-based config in `config.py` (800 characters ≈ 150–250 tokens) is already comfortably inside that limit. Use token-aware splitting only when you are pushing close to a limit; otherwise it adds a dependency for little gain.

### 7.2 MarkdownHeaderTextSplitter (structure-aware)

Splits by headings and stores the heading hierarchy in metadata, which is excellent for documentation.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)
size_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)


def split_markdown(doc):
    sections = header_splitter.split_text(doc.page_content)
    for s in sections:
        s.metadata = {**doc.metadata, **s.metadata}   # keep source + add h1/h2/h3
    return size_splitter.split_documents(sections)    # enforce max size
```

`{**doc.metadata, **s.metadata}` is a dict merge where the right-hand side wins on key collisions. Here that means the original `source` (and `page`, if any) survives, while the heading keys from the section splitter are added. `strip_headers=False` keeps the `#` lines in the text so the model still sees the heading when it reads a chunk.

Result: each chunk carries metadata such as `{"source": "setup.md", "h1": "Installation", "h2": "Linux"}`, which you can use for **filtering** and for **richer citations**.

The heading metadata is not just decoration. It lets you ask for "only the Installation sections" with a Chroma metadata filter, and it gives the model a hint about where a chunk sits in the document when it reads the formatted context. A chunk labelled `h1: Installation, h2: Linux` is easier to interpret than the same text with no context. That is why `strip_headers=False` matters: removing the `#` lines saves a handful of tokens but throws away orientation.

### 7.3 Two-stage pattern (very common)

1. Split by structure (headers/pages) to preserve meaning.
2. Enforce a max chunk size with the recursive splitter.

Why two stages? Structure-aware splitting alone can produce a section longer than the embedding input limit; size-only splitting alone can cut a section in half at an arbitrary point. Do structure first, then cap size, and you get both coherent chunks and a hard upper bound.

A useful way to remember the order is "meaning first, limits second". Structure carries the semantic boundary you want; size is only a technical constraint imposed by the embedding model. If you invert them — cap the size first, then try to infer structure — you will cut sections at arbitrary character positions and lose the very boundaries you were trying to preserve.

### 7.4 `src/splitting.py`

```python
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter,
)
from src import config

_header = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)
_recursive = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    add_start_index=True,
)


def split_documents(docs: list[Document]) -> list[Document]:
    out: list[Document] = []
    for d in docs:
        source = str(d.metadata.get("source", ""))
        if source.endswith(".md"):
            sections = _header.split_text(d.page_content)
            for s in sections:
                s.metadata = {**d.metadata, **s.metadata}
            out += _recursive.split_documents(sections)
        else:
            out += _recursive.split_documents([d])

    # Stable IDs for idempotent re-indexing
    counters: dict[str, int] = {}
    for c in out:
        key = str(c.metadata.get("source", "unknown")) + f"::p{c.metadata.get('page', 0)}"
        counters[key] = counters.get(key, 0) + 1
        c.metadata["chunk_id"] = f"{key}::{counters[key] - 1}"
    return out
```

The splitters are created once at module import, not on every call — they hold configuration but no per-document state, so reuse is safe and cheaper. The counter block is the idempotency mechanism: given the same source and page, chunk 0, 1, 2 get the same IDs on every run, so re-ingesting overwrites rather than duplicates. Note the caveat from Phase 4: if two different files have the same `Path(...).name`, their IDs collide. Use a fuller source key if your corpus has duplicate filenames.

> Chroma only accepts simple metadata values (str, int, float, bool). If a loader gives you lists or dicts, flatten them or use `langchain_community.vectorstores.utils.filter_complex_metadata`.

---

## 8. Embeddings and Vector Stores

A vector store asks its embedding function a very small question: "give me a vector for this string, and a vector for each of these strings." Everything else — persistence, similarity search, metadata filtering — is the store's job. That small contract is why a custom adapter can slot in cleanly. It is also why getting it wrong is so damaging: if the query vector and the document vectors are built by different rules, the store will faithfully return the nearest neighbours in a space that does not mean what you think it means.

This is the one section where being on Gemini changes the design. LangChain's current docs show `GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")`. That class is fine for a brand-new project, but two of its defaults clash with Phase 4:

1. It defaults to a specific model ID (with a `-preview` suffix in current docs) rather than the `gemini-embedding-2` in your `.env`.
2. It sends `task_type="RETRIEVAL_DOCUMENT"` / `"RETRIEVAL_QUERY"`. Those task types belong to the older `gemini-embedding-001`; `gemini-embedding-2` expresses intent through text prefixes instead (`title: ... | text: ...` and `task: search result | query: ...`).

Neither default is a bug in the library — they are sensible choices for a new project. They are wrong *here* because Phase 4 already fixed the coordinate system your golden set was measured against. An embedding model's default model ID and intent formatting are part of the vector definition, in the same way a unit of measurement is part of a physical reading. Changing either one is like measuring half your data in inches and the rest in centimetres and then comparing the numbers.

Swapping it in would put your vectors in a different space from Phase 4's, which would confound the comparison in §16. So we implement the two-method `Embeddings` interface around the exact `google-genai` calls you already validated.

`src/store.py`
```python
from google import genai
from google.genai import types
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src import config


class GeminiEmbeddings(Embeddings):
    """LangChain adapter around Phase 4's gemini-embedding-2 calls.

    Same model, same dimension, same text prefixes => same vector space.
    """

    def __init__(self) -> None:
        self._client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options={"api_version": "v1beta"},
        )

    @staticmethod
    def _prepare_query(query: str) -> str:
        return f"task: search result | query: {query}"

    @staticmethod
    def _prepare_document(text: str) -> str:
        return f"title: none | text: {text}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        result = self._client.models.embed_content(
            model=config.EMBEDDING_MODEL,
            contents=[types.Content(parts=[types.Part(text=t)]) for t in texts],
            config=types.EmbedContentConfig(
                output_dimensionality=config.EMBEDDING_DIM
            ),
        )
        if len(result.embeddings) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings, got {len(result.embeddings)}. "
                "Wrap every text in its own types.Content."
            )
        return [e.values for e in result.embeddings]

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._prepare_query(text)])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._prepare_document(t) for t in texts])


def get_embeddings() -> GeminiEmbeddings:
    return GeminiEmbeddings()


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=config.CHROMA_PATH,
        collection_metadata={"hnsw:space": "cosine"},
    )


def index_documents(chunks: list[Document]) -> None:
    vs = get_vectorstore()
    ids = [c.metadata["chunk_id"] for c in chunks]
    vs.add_documents(chunks, ids=ids)      # same IDs => overwritten, not duplicated
    print(f"Indexed {len(chunks)} chunks.")
```

Four things in that file are worth reading slowly:

- `Embeddings` is a LangChain base class with only two required methods: `embed_query(str) -> list[float]` and `embed_documents(list[str]) -> list[list[float]]`. Once you implement them, every LangChain vector store and retriever can use your object. This is the standard extension point, not a hack.
- `contents=[types.Content(parts=[types.Part(text=t)]) for t in texts]` is Phase 4's fix for the aggregation trap. With `gemini-embedding-2`, passing a bare `list[str]` produces **one** aggregated vector; one `types.Content` per string produces one vector per string. The count assertion turns a silent retrieval failure into a loud error.
- `_prepare_query` and `_prepare_document` encode the asymmetric prefix format. Queries and documents are meant to be embedded differently — that is a feature of `gemini-embedding-2`, and it must stay consistent with Phase 4. We use `title: none` because LangChain hands the adapter plain text without metadata; Phase 4 used the filename as the title. Both are valid formats; what matters is that Phase 5 is internally consistent, which it is because it re-indexes from scratch into `chroma_lc`.
- `collection_metadata={"hnsw:space": "cosine"}` matches Phase 4. Gemini embeddings are normalised, so cosine distance is the right metric. Changing the space after indexing would make existing vectors meaningless — set it when the collection is created.

The common thread in those four points is that none of them is visible from the outside. The class satisfies LangChain's interface perfectly either way. That is the danger: a wrong embedding adapter does not raise an exception, it just returns slightly different neighbours, and your answer quality drifts with no obvious cause. This is why the evaluation script in §16 exists — it is the instrument that tells you whether the invisible choices stayed the same.

If you ever do want the built-in class, use `GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview", output_dimensionality=768)` — but treat it as a migration: delete `chroma_lc`, re-ingest, and re-baseline your evaluation numbers. Never mix its vectors with this adapter's in one collection.

`scripts/ingest.py`
```python
from src.loaders import load_all
from src.splitting import split_documents
from src.store import index_documents

if __name__ == "__main__":
    docs = load_all(urls=["https://docs.python.org/3/tutorial/introduction.html"])
    print(f"Loaded {len(docs)} documents")
    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks")
    index_documents(chunks)
```

Run it as `python -m scripts.ingest` from the project root (with `src/` and `scripts/` as packages), the same import-path reasoning as Phase 4. Ingestion calls Gemini once per batch of chunks, so it is billable but happens rarely; querying only embeds one question at a time.

Notice that ingestion and querying use different prefixes. `index_documents` embeds chunks with the document prefix; `embed_query` embeds the question with the query prefix. They must be different because `gemini-embedding-2` was trained to place queries and documents in complementary positions. If you accidentally embed a query with the document prefix, you will still get results — just worse ones — which is exactly the kind of silent regression the adapter's two named methods are designed to prevent.

### 8.1 Retrievers

A **retriever** is any object that takes a string and returns `list[Document]`. It's also a Runnable, so it plugs straight into chains.

```python
vs = get_vectorstore()

# Plain similarity
retriever = vs.as_retriever(search_kwargs={"k": 4})

# MMR: relevance + diversity
mmr_retriever = vs.as_retriever(
    search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20, "lambda_mult": 0.5}
)

# Score threshold
thr_retriever = vs.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 4, "score_threshold": 0.3},
)

# Metadata filter
filtered = vs.as_retriever(search_kwargs={"k": 4, "filter": {"source": "pricing.md"}})

docs = retriever.invoke("What is the refund policy?")
```

`as_retriever()` is where a vector store becomes chain-compatible. The `search_kwargs` are passed through to Chroma. MMR first fetches `fetch_k` candidates then re-ranks them for a mix of relevance and diversity — useful when near-duplicate chunks crowd the top results. The score threshold filters by cosine **similarity**; with `hnsw:space=cosine`, Chroma returns a distance where lower is closer, and LangChain converts it for this retriever, so tune the threshold empirically rather than assuming a value. The `filter` form is a metadata filter applied during the query; treat it as a security boundary if you use it to restrict which tenant's documents can be retrieved.

The four retriever variants are not four levels of the same dial; they solve different problems. Plain similarity is the baseline and the one to compare against. MMR helps when the top results are near-duplicates and you want coverage. A score threshold helps when you would rather return nothing than return weak evidence — useful with a strict "answer only from context" prompt. A metadata filter is a hard constraint, not a ranking preference: use it for scope ("this tenant only") rather than relevance.

---

## 9. Chat Models and Prompt Templates

LangChain's chat model wrappers do two jobs: they translate a common message format into the provider's API, and they translate the provider's response back into a common `AIMessage`. For Gemini that translation has a few sharp edges — content blocks, thinking tokens, and a key variable name — but once the wrapper is configured, the rest of the code in this phase never mentions the SDK again. That isolation is the point.

### 9.1 Chat model

```python
from langchain_google_genai import ChatGoogleGenerativeAI

from src import config

llm = ChatGoogleGenerativeAI(
    model=config.LLM_MODEL,
    api_key=config.GEMINI_API_KEY,
    max_retries=2,
)
print(llm.invoke("Say hello in one sentence.").text)
```

`ChatGoogleGenerativeAI` is the LangChain wrapper around the current `google-genai` SDK. Three choices in that snippet deserve attention:

- `model=config.LLM_MODEL` reads `GEMINI_MODEL` from `.env`, so you can change models without editing code.
- `api_key=config.GEMINI_API_KEY` is explicit. LangChain would also find `GEMINI_API_KEY` in the environment as a fallback, but explicit is easier to debug. Note the parameter is named `api_key` here (not `google_api_key`, which belongs to the embeddings class).
- We do **not** set `temperature` or `max_tokens`. For Gemini 3.0+ the API defaults temperature to 1.0, and Google warns that forcing a low value can degrade reasoning or cause loops on complex tasks. Thinking models also spend output tokens on reasoning, so a small `max_tokens` can cut the answer off. If you are on a non-thinking model such as `gemini-2.5-flash` and want more deterministic output, you may set `temperature=0` explicitly.

We use `.text` rather than `.content` because Gemini 3+ returns `content` as a list of blocks (text plus thought signatures). `.text` gives you the plain string. Inside an LCEL chain, `StrOutputParser()` performs the same extraction for you.

The content-block detail is worth pausing on because it changes how you write code around the model. `AIMessage.content` is the raw provider payload; it may contain text, thought signatures, and other block types. `AIMessage.text` is the flattened, human-readable string derived from it. Reaching into `.content` and assuming it is a string works on older models and fails on newer ones in a way that looks like garbled output — a classic version-dependent bug that the `.text` property avoids entirely.

Swapping model *within Gemini* (`gemini-4-hydrogen` → `gemini-2.5-flash`) usually means changing only `.env`. The rest of the chain stays the same. That's the standard-interface payoff. Swapping to a completely different provider would mean changing the import and constructor here too — which is exactly why we centralise them in `get_llm()` in §11.

### 9.2 Prompt templates

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the provided context.\n"
     "If the answer is not in the context, say: "
     "\"I don't have enough information in the provided documents to answer that.\"\n"
     "Cite sources like [source]. Be concise."),
    ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
])

print(prompt.invoke({"context": "Refunds within 30 days.", "question": "Refund window?"}))
print(prompt.input_variables)   # ['context', 'question']
```

The `("system", ...)` tuple becomes a Gemini system instruction, and `("human", ...)` becomes the user turn. LangChain handles the mapping to the provider's native message format, so the same template would work on another chat model. The refusal sentence is written explicitly so that a "no answer" is a stable string you can detect in code rather than a paraphrase you have to guess.

Why templates beat f-strings: they're **Runnables** (composable), they validate required variables, support message roles/placeholders, and can be versioned and shared.

Treat the prompt as code you ship, not a string you improvise. It contains the grounding rule, the refusal sentence, the citation instruction, and the boundary markers around the context — every one of which affects evaluation. A template makes those decisions visible in one place, validates that `context` and `question` were actually supplied, and lets the same text be reused by the answering chain, the sources chain, and the structured-output chain in §12.

---

## 10. LCEL: LangChain Expression Language

LCEL is a small language for describing dataflow. It does not add capabilities to the components; it adds a consistent way to connect them. The reason that matters is compounding: a chain of four functions written by hand needs four pieces of glue code, each of which must be taught about streaming, batching, and errors. A chain of four Runnables needs none, because those behaviours live in the operator.

LCEL composes components with the `|` operator. Every component is a **Runnable** with a common interface:

| Method | Purpose |
|---|---|
| `.invoke(x)` | One input ➔ one output |
| `.batch([x1, x2])` | Many inputs in parallel |
| `.stream(x)` | Yield output incrementally |
| `.ainvoke / .abatch / .astream` | Async versions |

The `|` operator is just syntax for "feed the left output into the right input". Because each piece is a Runnable, the composed chain is also a Runnable and inherits all four methods automatically. That is why you get streaming and batching for free instead of writing loops and queues.

The four methods are not four separate implementations you write. They are four ways of running the same graph. `.invoke()` runs it once; `.batch()` runs it many times with a concurrency limit; `.stream()` yields pieces as they are produced; and the `a`-prefixed versions do all of that without blocking the event loop. When you see a chain advertised as "streamable" or "async-ready", this inheritance is what is meant — no one wrote a streaming version of your retriever.

### 10.1 The simplest chain

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"context": "Refunds within 30 days.", "question": "Refund window?"})
```

Data flow: `dict` ➔ prompt (formats messages) ➔ model (returns `AIMessage`) ➔ parser (extracts `str`).

`StrOutputParser()` matters on Gemini 3+ specifically: the raw `AIMessage.content` may be a list of content blocks, and the parser uses the message's `.text` property to extract the actual text. Without it, `chain.invoke()` would return an `AIMessage` object rather than a string.

The data shapes are as important as the operators. The prompt receives a dictionary and produces a list of formatted messages; the model receives that list and produces an `AIMessage`; the parser receives the message and produces a string. If you ever get a type error deep in a chain, print the output of each stage in turn — the failing boundary will be obvious, and the fix is usually a missing parser or a formatter applied at the wrong point.

### 10.2 Building blocks you must know

**`RunnablePassthrough`**: passes input through unchanged. `RunnablePassthrough.assign(...)` adds computed keys to a dict.

**`RunnableParallel`** (or a plain dict literal in a chain): runs branches on the same input and returns a dict.

**`RunnableLambda`**: wraps any Python function (a plain function placed after `|` is auto-wrapped).

```python
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

# Parallel: both branches receive the same input string
parallel = RunnableParallel(
    upper=RunnableLambda(lambda s: s.upper()),
    length=RunnableLambda(len),
)
print(parallel.invoke("hello"))   # {'upper': 'HELLO', 'length': 5}

# Assign: keep the original dict, add a new key
step = RunnablePassthrough.assign(double=lambda x: x["n"] * 2)
print(step.invoke({"n": 21}))     # {'n': 21, 'double': 42}
```

The dict literal used in §11 (`{"context": ..., "question": ...}`) is shorthand for `RunnableParallel`. Both branches see the same input — the question string — so the retriever branch can search while the passthrough branch preserves the original text for the prompt.

`RunnablePassthrough` looks useless until you need to keep the original input alive while other branches transform it. In the RAG chain the question must go both to the retriever (as a search string) and to the prompt (as the literal question text). Without a passthrough branch you would have to stash it in a variable outside the chain, which breaks composability and makes streaming awkward. `assign` is its companion: it adds derived keys while keeping all existing ones, which is how the sources chain in §12 carries `docs` forward to the answer and then to the API response.

### 10.3 Why LCEL instead of plain functions?

You get **streaming, async, batching, retries, fallbacks, and tracing** across the entire pipeline without writing any of that plumbing yourself. The cost is learning the syntax and the discipline to keep each step small and testable.

There is a real cost to this convenience. Debugging a composed chain means inspecting intermediate Runnables rather than stepping through ordinary function calls, and an error stack can be long. The mitigation is the same one used throughout this phase: build small chains, test each with `.invoke()`, and only then join them. LCEL rewards modular thinking; it punishes a single monolithic expression.

---

## 11. Rebuilding Your RAG Pipeline with LCEL

`src/chain.py`
```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from src import config
from src.store import get_vectorstore


def get_llm() -> ChatGoogleGenerativeAI:
    """One place for every Gemini model setting."""
    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        api_key=config.GEMINI_API_KEY,
        max_retries=2,
    )


SYSTEM = (
    "You answer questions using ONLY the provided context.\n"
    "If the answer is not in the context, say exactly: "
    "\"I don't have enough information in the provided documents to answer that.\"\n"
    "Cite sources using their ids, like [setup.md::2]. Be concise."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
])


def format_docs(docs) -> str:
    return "\n\n".join(
        f'<document id="{d.metadata.get("chunk_id", "?")}">\n{d.page_content}\n</document>'
        for d in docs
    )


def build_rag_chain():
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": config.TOP_K})
    llm = get_llm()

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    chain = build_rag_chain()
    print(chain.invoke("What is the refund policy?"))
```

Compare this file with Phase 4's `answer_question()` line by line and the correspondence is exact: the retriever is your Chroma query, `format_docs` is your context builder, `prompt` is your system-plus-user string, `llm` is your generation call, and the parser extracts the text you used to pull off the response object. What LangChain adds is the wiring — the dictionary that fans the question out to two branches and the `|` operators that connect the stages.

`get_llm()` is the single place where Gemini-specific constructor arguments live. If a future LangChain release renames `api_key` or you switch models, you edit one function. `build_rag_chain()` then contains no provider details at all — it just wires a retriever, a prompt, a model and a parser.

Read the chain aloud: *"Take the question. In parallel, send it through the retriever and formatter to get `context`, and pass it through unchanged as `question`. Fill the prompt, call the model, parse to a string."*

That sentence also explains the shape of the data at each step. The input is a bare question string. The first stage turns it into a two-key dictionary: `context` holds a formatted string of retrieved documents, `question` holds the original string. The prompt turns that dictionary into messages, the model into an `AIMessage`, and the parser into the final string answer. If you internalise that sequence, every chain in the remaining sections is a variation on it.

Compare to Phase 4's `answer_question()`: same logic, but now it's streamable, async-ready, and traceable. The refusal sentence in `SYSTEM` must stay identical to the one your evaluation code looks for (§12.2 adds a machine-readable flag as well).

---

## 12. Returning Sources and Structured Output

An answer without sources is a claim you cannot check. Phase 4 already attached chunk IDs to retrieved text; this section is about carrying that information through the LangChain composition and shaping the final output for an API consumer. Nothing about retrieval or generation changes — only what you keep and what you return.

### 12.1 Answer + retrieved documents

Production apps need to show *where* the answer came from. Use `assign` so you keep the retrieved docs next to the answer:

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from src.chain import get_llm, format_docs, prompt
from src.store import get_vectorstore
from src import config


def build_rag_chain_with_sources():
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": config.TOP_K})
    llm = get_llm()

    answer_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | prompt
        | llm
        | StrOutputParser()
    )

    return (
        RunnableParallel(docs=retriever, question=RunnablePassthrough())
        .assign(answer=answer_chain)
        .pipe(lambda x: {
            "answer": x["answer"],
            "sources": [
                {
                    "chunk_id": d.metadata.get("chunk_id"),
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page"),
                    "snippet": d.page_content[:200],
                }
                for d in x["docs"]
            ],
        })
    )

result = build_rag_chain_with_sources().invoke("What is the refund policy?")
print(result["answer"])
print(result["sources"])
```

The trick is that `answer_chain` receives a dict that already contains `docs` and `question`; `assign(context=...)` derives the context string from `docs` without discarding either key. After the answer is generated, `.pipe(...)` reshapes the final dict into an API-friendly `{answer, sources}` object. Note that `snippet` uses `page_content`, which is still the clean chunk text — our embedding adapter adds prefixes only at embed time, not to stored content.

The `.pipe(...)` call is doing presentation work, not model work. It runs after generation and reshapes the intermediate dictionary into exactly the fields a client needs, dropping the raw `Document` objects and keeping short snippets. Keeping this step separate matters: the chain that generates the answer is reusable for a CLI, a web endpoint, or an evaluation harness, each of which may want a different output shape. If you bake the response format into the generation chain, every consumer has to unpack it.

### 12.2 Structured output with Pydantic

For APIs you want predictable JSON, not free text:

```python
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnablePassthrough
from src.chain import get_llm, format_docs, prompt
from src.store import get_vectorstore
from src import config


class Answer(BaseModel):
    answer: str = Field(description="Answer grounded in the context")
    cited_ids: list[str] = Field(description="Ids of documents used")
    answerable: bool = Field(description="False if context lacks the answer")


retriever = get_vectorstore().as_retriever(search_kwargs={"k": config.TOP_K})
llm = get_llm()

structured_llm = llm.with_structured_output(Answer, method="json_schema")
structured_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | structured_llm
)
result: Answer = structured_chain.invoke("What is the refund policy?")
print(result.answerable, result.cited_ids)
```

`method="json_schema"` selects Gemini's native structured output, which constrains generation to the schema rather than asking nicely and parsing afterwards. It is the recommended method in the current LangChain Google GenAI docs and is more reliable than `function_calling`. The SDK transforms the Pydantic model into a Gemini-compatible JSON schema for you, so nested types and optional fields generally work.

This also gives you a clean, machine-readable `answerable` flag for refusal tracking — more robust than comparing a string to the refusal sentence in `SYSTEM`. If you use the flag, keep the prompt instruction too: the model still needs to know *when* to set it false.

The structured-output chain deliberately reuses the same `prompt` as the plain chain. That is not laziness: the model must receive the same grounding and refusal instructions whichever output format you ask for, otherwise the two versions can disagree about when to answer. What changes is the last component — `structured_llm` instead of `llm` plus a parser — and the fact that Gemini is constrained to produce JSON matching `Answer` rather than free text you parse after the fact.

---

## 13. Conversational RAG (Chat History)

**The problem:** follow-up questions like *"What about for enterprise customers?"* make a terrible search query. The retriever has no idea what "that" refers to.

**The standard fix:** a **query-rewriting (condense) step**. Rewrite the follow-up into a standalone question using the chat history, *then* retrieve.

There are two ways to handle history, and it is worth knowing why this phase chooses one. You could stuff the entire conversation into every prompt and let the model infer the referent, but then the retriever still searches using the bare follow-up ("What about enterprise customers?") and finds nothing about pricing tiers. Rewriting first fixes the search input; including the history in the answer prompt then lets the model phrase its response consistently with what was said earlier. The two uses of history are different and both are needed.

`src/conversational.py`
```python
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

from src import config
from src.chain import SYSTEM, format_docs, get_llm
from src.store import get_vectorstore

llm = get_llm()
retriever = get_vectorstore().as_retriever(search_kwargs={"k": config.TOP_K})

# 1) Rewrite follow-ups into standalone questions
condense_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question as a standalone question, using the chat "
     "history to resolve pronouns and references. Do NOT answer it. "
     "Return only the rewritten question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
condense_chain = condense_prompt | llm | StrOutputParser()

# Skip rewriting when there's no history (saves latency and cost)
standalone = RunnableBranch(
    (lambda x: not x.get("history"), lambda x: x["question"]),
    condense_chain,
)

# 2) Answer using retrieved context + history
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
])

conversational_rag = (
    RunnablePassthrough.assign(standalone_question=standalone)
    .assign(context=lambda x: format_docs(retriever.invoke(x["standalone_question"])))
    | answer_prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    history = []
    for q in ["What plans do you offer?", "Which of them include SSO?"]:
        a = conversational_rag.invoke({"question": q, "history": history})
        print(f"Q: {q}\nA: {a}\n")
        history += [HumanMessage(q), AIMessage(a)]
```

`RunnableBranch` picks the first branch whose condition is true. With no history we skip the rewrite call entirely — one less Gemini request and less latency on the first turn. `MessagesPlaceholder("history")` injects a list of message objects at that position in the prompt, which is how the model sees prior turns.

The rewrite step is itself an LLM call, so it costs latency and tokens on every follow-up. Skipping it on the first turn is a small optimisation that is easy to reason about: an empty history cannot resolve any references, so there is nothing to rewrite. For longer conversations the cost grows in the other direction — a very long history makes the condense call slower and can push the prompt toward the context limit — which is why the notes below recommend truncating or summarising old turns.

Notice that we import `get_llm()` from `src.chain` rather than constructing `ChatGoogleGenerativeAI` again. All four chains in this phase therefore share identical Gemini settings.

**Notes:**

- *You* own the history list. In a web API you'd store it per session (Redis, DB). LangGraph's checkpointers (Phase 6) handle this more elegantly.
- Long histories get expensive. Truncate to the last N turns or summarise older ones.
- Evaluate the rewrite step separately: print `standalone_question` for 20 follow-ups and check by eye.
- **Gemini 3+ thought signatures:** the API attaches encrypted reasoning signatures to the original `AIMessage`. If you later add tool calling, pass the *original* `AIMessage` objects back rather than rebuilding them from strings, or the API can reject the request. The text-only history above (`AIMessage(a)` where `a` is a string) is fine for this example because no tools are involved; revisit it when you add tools.

---

## 14. Streaming, Batching, Retries

The methods in this section are properties of the chain, not extra code you write around it. That is the practical payoff of LCEL: streaming, batching, concurrency control, retries, and fallbacks are declared on the composed object and applied uniformly to every stage. You do not implement a retry loop around the model call; you ask the chain to retry.

```python
chain = build_rag_chain()

# Streaming: show tokens as they arrive
for token in chain.stream("Explain the refund policy"):
    print(token, end="", flush=True)

# Batch: process many questions concurrently
answers = chain.batch(["Question 1?", "Question 2?", "Question 3?"],
                      config={"max_concurrency": 4})

# Async
# answer = await chain.ainvoke("...")

# Retries and fallbacks
robust = chain.with_retry(stop_after_attempt=3, wait_exponential_jitter=True)
# backup = build_rag_chain()      # after setting GEMINI_MODEL=gemini-2.5-flash
# robust = chain.with_fallbacks([backup])
```

Gemini-specific things to expect here:

- With a thinking model, the first streamed token may be delayed while the model reasons. That is normal; `usage_metadata["output_token_details"]["reasoning"]` will show the cost. Set `thinking_level="low"` on `ChatGoogleGenerativeAI` if latency matters more than depth (Gemini 2.5 uses `thinking_budget` instead).
- `max_concurrency` is bounded by your API quota (requests and tokens per minute). Start at 2–4; a 429 `RESOURCE_EXHAUSTED` means lower it, not that the chain is broken.
- The model already has `max_retries=2` from `get_llm()`, which handles transient failures inside a single model call. `chain.with_retry()` wraps the *whole chain*. Keep both counts small, or set one to zero, so you do not multiply retries.
- A fallback should be another Gemini model ID you actually have access to — `gemini-2.5-flash` is a common cheap choice. Change the model in `get_llm()` (add an optional `model` argument) rather than hardcoding a second constructor.

A useful mental model for the two retry mechanisms is "inside" versus "around". `max_retries` on the model retries a single failed API call, which is right for a transient network error or a brief 429. `with_retry()` retries the whole pipeline, including embedding and retrieval, which is useful when the failure could be anywhere but wasteful if only the model call is flaky. Layering both without thought multiplies attempts — three chain attempts times three model attempts is nine calls — so keep one small or disable it.

---

## 15. Debugging and Observability

Debugging a chain is the same activity as debugging the manual pipeline, with one added convenience: every intermediate is a Runnable you can invoke on its own. The tools below differ in how much they show you, not in what they are inspecting. Start with the cheapest — print the retrieved documents and the final prompt — and reach for tracing only when the problem is intermittent or lives inside a component you did not write.

### 15.1 Quick local debugging

```python
from langchain_core.globals import set_debug
set_debug(True)         # prints every step's input/output
chain.invoke("What is the refund policy?")
set_debug(False)
```

Or inspect intermediate pieces directly. This is the most underrated technique:

```python
q = "What is the refund policy?"
docs = retriever.invoke(q)
print(format_docs(docs))                  # what retrieval produced
print(prompt.invoke({"context": format_docs(docs), "question": q}).to_string())
```

Add one more check on Gemini: inspect the raw model message before the parser to see token usage and any safety feedback.

```python
msg = (prompt.invoke({"context": format_docs(docs), "question": q}) | get_llm()).invoke(q)
print(msg.text)
print(msg.usage_metadata)        # input_tokens, output_tokens, reasoning tokens
print(msg.response_metadata)     # finish_reason, safety_ratings, model_name
```

A `finish_reason` other than `STOP` or an unusually high `reasoning` token count explains many "truncated" or slow answers that look like prompt problems.

The final prompt deserves special attention because it is the last thing you control before Gemini responds. Print it with `prompt.invoke(...).to_string()` and read it as if you knew nothing about the question. If the retrieved chunks are buried under instructions, if IDs are missing, or if the refusal sentence contradicts the rest, the model's answer is a faithful response to a bad prompt rather than a failure of reasoning. This single check resolves a surprising share of "the model is wrong" reports.

### 15.2 LangSmith tracing

LangSmith is the observability half of the "Ecosystem" row in §2. It records a **trace** for every run: a tree of **spans**, one per step, each carrying its input, output, latency, token usage, and any error. It belongs in this phase rather than Phase 6 for the same reason streaming and batching belonged in §14 — every stage is already a `Runnable`, so LangChain emits spans for the composed chain without you writing a single logging call. The layer you built in §11 is what makes tracing free.

**Setup.** Create an account at <https://smith.langchain.com>, generate an API key, and add these to `.env` next to your Gemini keys:

```
GEMINI_API_KEY=AIza...
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=rag-langchain
```

`langsmith` normally arrives as a dependency of `langchain-core`; run `pip install -U langsmith` if `import langsmith` fails. Three details account for most "no traces appeared" reports:

- **Region.** Non-US accounts need `LANGSMITH_ENDPOINT` (for example `https://eu.api.smith.langchain.com` for EU or `https://apac.api.smith.langchain.com` for APAC). Without it the key is sent to the wrong API and authentication fails.
- **Project vs. agent address.** `LANGSMITH_PROJECT` is the classic destination and fits a plain LCEL chain like ours. Newer workspaces organised around registered agents use `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` instead; if your account gives you those, follow that scheme rather than setting both and wondering which one won.
- **Timing.** `src/config.py` calls `load_dotenv()` at import time. If traces still do not appear, export the variables in the shell before starting Python — some versions read them when the tracing client is first created.

Set `LANGSMITH_TRACING=false` to switch tracing off without changing code. That is useful for fast, quiet evaluation runs in §16.

**Your first trace needs no new code.** Run the chain from §11 exactly as it is:

```python
from src.chain import build_rag_chain

chain = build_rag_chain()
print(chain.invoke("What is the refund policy?"))
```

Open the `rag-langchain` project in LangSmith and you will see one root run with a nested tree. Span names vary slightly between LangChain versions, but the shape mirrors the chain:

| Stage in §11 | Span to look for | What it tells you |
|---|---|---|
| `{"context": ..., "question": ...}` | `RunnableParallel` / `RunnableSequence` | did both branches receive the bare question? |
| `retriever` | retriever / `Chroma` span | the search string, `k`, and the chunks returned |
| `format_docs` | `RunnableLambda` | the exact `<context>` string that was built |
| `ChatPromptTemplate` | `ChatPromptTemplate` | the formatted messages, including the system instruction |
| `ChatGoogleGenerativeAI` | `ChatGoogleGenerativeAI` | exact messages sent to Gemini, latency, token counts, finish reason, safety ratings |
| `StrOutputParser` | `StrOutputParser` | the final string returned to the caller |

Tracing is independent of the model provider: LangChain instruments `ChatGoogleGenerativeAI` the same way it would any other chat model, so the model span shows the exact request that went to Gemini. Open that span first for a slow or expensive answer; open the retriever span first for a wrong answer. Those are the same two checks §15.1 told you to print locally — a trace just preserves them for a run you did not watch.

**Label runs with tags and metadata.** Once several people or experiments share a project, you need a way to filter. `RunnableConfig` attaches tags and metadata to the root run *and all its children*, so one label covers the whole tree:

```python
from src import config
from src.chain import build_rag_chain

chain = build_rag_chain().with_config(
    run_name="rag-answer",
    tags=["phase5", config.LLM_MODEL],
    metadata={
        "model": config.LLM_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "top_k": config.TOP_K,
        "chunk_size": config.CHUNK_SIZE,
    },
)

answer = chain.invoke(
    "What is the refund policy?",
    config={"tags": ["cli"], "metadata": {"session_id": "demo-01"}},
)
```

`with_config(...)` fixes the labels on the chain object; the `config=` argument adds per-request labels such as a session ID. Keep values primitive and avoid raw personal data — put an opaque `user_id`, not an email, in metadata. Recording the model and chunk settings this way is what makes Exercise 6 measurable: filter on the `model` tag, then compare latency and token counts across the two runs instead of guessing which model felt faster.

Note the asymmetry: `run_name` renames only the runnable you invoke (nested components keep names like `ChatGoogleGenerativeAI`), while tags and metadata are inherited by every child span.

**Trace selectively.** Tracing costs a network call and stores full prompts, so you may not want every experimental invocation recorded. `tracing_context` overrides the environment variable for a block of code:

```python
import langsmith as ls

from src.evaluate import evaluate_retrieval

# A noisy evaluation loop: no traces, no upload
with ls.tracing_context(enabled=False):
    print(evaluate_retrieval())

# One-off deep debugging: force tracing on, with extra labels
with ls.tracing_context(enabled=True, tags=["debug"], metadata={"case": "bad-answer"}):
    print(chain.invoke("What is the refund policy?"))
```

`enabled=False` is also the right wrapper for unit tests that call the chain — otherwise every test run pollutes the project. The inverse is useful when you are debugging locally but have not enabled tracing globally.

**Keep the trace ID for support and feedback.** A user-reported bad answer usually arrives with no reproduction steps. If you log a trace ID next to the answer, the report arrives with the full trace attached. Generate the ID yourself so you know it before the call:

```python
from langsmith import Client, uuid7

q = "What is the refund policy?"
client = Client()
run_id = uuid7()                       # UUID v7 preserves time ordering
answer = chain.invoke(q, config={"run_id": run_id})
print(answer)
print(f"trace: {run_id}")              # log this, or return it to the UI

# Later, when the user clicks thumbs up / thumbs down:
thumbs_up = True                       # value from your UI
client.create_feedback(
    trace_id=run_id,                   # a root run's id is also its trace id
    key="helpful",
    score=1 if thumbs_up else 0,
    comment="CLI feedback",
)
```

`create_feedback()` also accepts `run_id=` if you want to critique a specific child span — score the retriever separately from the generator, for example. That is how real failures become a dataset: the trace holds the question, the retrieved chunks, and the prompt; the feedback says which part was wrong. §16 gives you a repeatable local metric; feedback on traced runs supplies the examples that metric was missing. (If your workspace uses agent addressing, the current SDK docs also ask for a resolved `session_id`.)

**Don't lose traces when a short script exits.** Tracing runs in a background thread. A CLI that prints one answer and exits can finish before the upload does. Flush explicitly in scripts such as `scripts/chat.py`:

```python
from langchain_core.tracers.langchain import wait_for_all_tracers

try:
    print(chain.invoke("What is the refund policy?"))
finally:
    wait_for_all_tracers()
```

In a long-lived FastAPI service (Phase 6) this is less of a problem, but it is a common cause of "it worked in the notebook, nothing showed up in LangSmith" for phase-5 scripts.

**Privacy and cost.** A trace contains the full prompt — which includes every retrieved chunk — and the full response. Treat it as sensitive: do not trace traffic containing secrets or personal text without a policy, and prefer IDs over raw values in tags and metadata. Check your plan's retention and usage limits before switching tracing on for a large batch. For this phase, leave it on while debugging and turn it off for bulk re-indexing and golden-set sweeps.

Use traces to answer: *Which step is slow? What exact prompt did the model see? Which chunks were retrieved for this bad answer?*

**Try it (10 minutes):** (1) enable tracing and run `chain.invoke()` once; (2) find the `ChatGoogleGenerativeAI` span and read its tokens and latency; (3) re-run with the `run_name`, `tags`, and `metadata` from the snippet above and filter the project by the `model` tag; (4) attach `create_feedback(..., key="helpful", score=1)` to that run. You should then be able to answer "which chunks did Gemini see for this bad answer?" without opening a debugger.

Local prints and traces answer different questions. A print tells you what one run did, at the point you chose to print it. A trace tells you the full history of a run — timing, token counts, exact inputs and outputs at every step — including runs you did not anticipate and cannot reproduce locally. That is why tracing is the production tool: a user-reported bad answer arrives with no print statements attached, but it does arrive with a trace ID.

---

## 16. Re-running Your Phase 4 Evaluation

This section is the contract that makes the whole phase honest. You changed the implementation of every stage; without a measurement you have only changed the code, and you cannot claim the new version is as good as the old one. The golden set you built in Phase 4 is the instrument that settles the question, and reusing it — unchanged — is what makes the comparison meaningful.

A refactor isn't done until you **prove nothing regressed**. Reuse the golden set:

`src/evaluate.py`
```python
import json
import statistics
from src.store import get_vectorstore
from src import config


def evaluate_retrieval(k: int = config.TOP_K, path: str = "eval/golden_set.json") -> dict:
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": k})
    data = [d for d in json.load(open(path, encoding="utf-8")) if d["relevant_sources"]]

    hits, recalls, rrs = [], [], []
    for item in data:
        relevant = set(item["relevant_sources"])
        retrieved = [d.metadata["source"] for d in retriever.invoke(item["question"])]
        found = relevant & set(retrieved)
        hits.append(1.0 if found else 0.0)
        recalls.append(len(found) / len(relevant))
        rr = next((1 / r for r, s in enumerate(retrieved, 1) if s in relevant), 0.0)
        rrs.append(rr)

    return {
        "n": len(data),
        f"hit_rate@{k}": round(statistics.mean(hits), 3),
        f"recall@{k}": round(statistics.mean(recalls), 3),
        "mrr": round(statistics.mean(rrs), 3),
    }


if __name__ == "__main__":
    print(evaluate_retrieval())
```

This measures retrieval only, so no Gemini generation call is made — it is fast and deterministic. Because `GeminiEmbeddings` uses the same model, dimension, prefixes and cosine space as Phase 4, the numbers here are genuinely comparable to your Phase 4 baseline. That is the payoff for the adapter decision in §8: if you had dropped in `GoogleGenerativeAIEmbeddings`, a score change would be impossible to attribute.

Read the three metrics as answers to three different questions. Hit Rate asks "did we find at least one relevant source at all?" Recall asks "what fraction of the relevant sources did we find?" MRR asks "how high up the list was the first relevant one?" A system can score well on one and poorly on another — high Hit Rate with low Recall means you usually find something relevant but miss most of the evidence, while low MRR means the right chunk is there but buried. That is why the script reports all three rather than a single number.

Compare with your Phase 4 numbers. Differences usually come from different chunk boundaries (header splitting) or metadata handling. Investigate rather than shrug.

Expect differences even though the embeddings are identical, because §7 changed the chunk boundaries. Header-aware splitting produces differently sized chunks than Phase 4's size-only chunker, and chunk boundaries are exactly what the retriever ranks. A rise or fall is therefore not automatically a LangChain win or loss; inspect a few changed queries and look at which chunks now rank first. If retrieval metrics hold, the refactor is behaviour-preserving and you can move on to generation evaluation with a clean baseline.

---

## 17. Best Practices and Pitfalls

The rules below are mostly consequences of one idea: an abstraction is useful in proportion to how little it hides that you still need to know. Keep the parts that encode your decisions — configuration, chunking, prompts, evaluation — in plain modules, and let LangChain own only the plumbing. Every guideline here is an application of that split.

**Do**

- Keep chains small and composable; test each piece on its own with `.invoke()`.
- Put prompts, model names, and chunking parameters in config, not scattered through code.
- Keep every Gemini-specific constructor argument inside `get_llm()`.
- Use deterministic chunk IDs so ingestion is idempotent.
- Keep the embedding adapter's prefixes and dimension in sync with Phase 4.
- Pin dependency versions; re-test after upgrades.
- Read the *current* docs. Don't copy code from blog posts older than a year without checking.

**Don't**

- Don't use LangChain for a task that's a single API call.
- Don't hide retrieval problems behind a bigger model. Measure first.
- Don't chain 10 components just because you can. Every abstraction is a debugging surface.
- Don't ignore deprecation warnings, because the API will change.
- Don't mix `GoogleGenerativeAIEmbeddings` vectors with the adapter's vectors in one collection.

The error table is worth reading even when nothing is broken. Each row is a failure mode that looks like something else: a wrong package looks like a broken install, a missing parser looks like a bad model, a changed embedding default looks like a regression in retrieval quality. Recognising the signature in advance saves the hour you would otherwise spend debugging the wrong layer — and that hour is the real tax of working through an abstraction you did not write.

**Common errors**

| Error | Cause | Fix |
|---|---|---|
| `ImportError` for `ChatGoogleGenerativeAI` | Wrong package | `pip install -U langchain-google-genai` |
| `API key not valid` / `401` | Missing or wrong key in `.env` | Set `GEMINI_API_KEY` at <https://aistudio.google.com/apikey>, restart Python |
| `404 model_not_found` | Model ID not available to your key | Change `GEMINI_MODEL` in `.env` to a documented, accessible ID |
| `ImportError` for a class | Package moved between versions | Check docs; install the right `langchain-*` package |
| Empty PDF text | Scanned PDF | OCR |
| Metadata error in Chroma | Non-primitive metadata values | Flatten / `filter_complex_metadata` |
| Duplicate results after re-ingest | Random IDs | Use stable `chunk_id`s |
| Retrieval suddenly meaningless | Embedding model / prefixes / dimension changed | Delete `chroma_lc` and re-ingest; keep Phase 4's format |
| One vector returned for a whole list of texts | Texts not wrapped in `types.Content` | Use the adapter's `_embed()` list comprehension |
| Answer looks like `[{'type': 'text', ...}]` | Old LangChain version not extracting content blocks | Upgrade, or use `RunnableLambda(lambda m: m.text)` instead of `StrOutputParser()` |
| 429 `RESOURCE_EXHAUSTED` | Quota exceeded | Lower `max_concurrency`, add backoff, check quota |
| Chain returns the prompt dict instead of a string | Missing parser | Add `StrOutputParser()` |
| Retriever gets a dict, not a string | Wrong input shape | Use `itemgetter("question") \| retriever` |

---

## 18. Exercises and Mini-Project

### Exercises

Do these in order. The first four build inspection skills, the fifth introduces structured output, and the last two force you to change a variable and re-measure. If you can only do three, do 2, 6, and 7: together they cover chunking decisions, model switching, and automated verification.

1. Load one PDF, one markdown folder, and one website. Print `len(docs)` and a sample `metadata` for each.
2. Compare `RecursiveCharacterTextSplitter` vs the two-stage markdown splitter on your eval set. Which wins on Hit Rate?
3. Add a `RunnableLambda` that logs retrieval latency and the retrieved chunk IDs.
4. Replace similarity search with MMR retrieval and measure the effect on precision.
5. Add `with_structured_output(Answer, method="json_schema")` to return `{answer, cited_ids, answerable}`.
6. Change `GEMINI_MODEL` in `.env` from `gemini-4-hydrogen` to another Gemini model you have access to (e.g. `gemini-2.5-flash`). Confirm nothing except `get_llm()`'s input changed, and re-run the evaluation.
7. Write 5 pytest tests for `format_docs`, `split_documents`, and the chain using a fake LLM (`langchain_core.language_models.fake_chat_models.GenericFakeChatModel`).

### Mini-project

Treat the mini-project as an integration test for everything in this phase. It deliberately crosses the boundaries between loaders, splitters, the embedding adapter, LCEL composition, conversational history, streaming, and evaluation — the seams that are easiest to get right in isolation and easiest to break when combined. The before/after comparison is not documentation busywork; it is the evidence that the layer you added did not cost you answer quality.

**"Multi-source Knowledge Assistant":** ingest PDFs + Markdown + 3 web pages; support follow-up questions; return answers with page/section citations; ship a CLI (`python -m scripts.chat`) that streams responses. Document before/after eval numbers versus your Phase 4 build. Keep all Gemini settings in `.env` and `get_llm()`, so switching models for the write-up is a one-line change.

---

## 19. Self-Check Checklist

- [ ] I can name the LangChain equivalent of each piece of my Phase 4 pipeline.
- [ ] I can load PDFs, Markdown, and URLs and inspect their metadata.
- [ ] I know when to use the recursive vs markdown-header splitter and why.
- [ ] I can read and write LCEL using `|`, `RunnablePassthrough`, `RunnableParallel`, `RunnableLambda`.
- [ ] My chain returns an answer **and** sources.
- [ ] I can explain what `ChatGoogleGenerativeAI` is and why `api_key` comes from `GEMINI_API_KEY`.
- [ ] I can explain why a custom `Embeddings` adapter keeps my vectors compatible with Phase 4.
- [ ] I implemented history-aware retrieval via query rewriting.
- [ ] I can debug a bad answer by inspecting retrieved docs and the final prompt.
- [ ] I can read a LangSmith trace of my chain and name the span that explains a bad or slow answer.
- [ ] I can tag a run and attach feedback to it, and explain when tracing should be turned off.
- [ ] I re-ran my golden-set evaluation and compared results with Phase 4.
- [ ] I can explain when *not* to use LangChain.

If any box above requires you to open the code to answer, revisit that section before starting Phase 6. Agents and production deployments multiply the number of moving parts, and they assume you can tell an orchestration problem from a retrieval problem on sight. The checklist is not a formality — it is the minimum vocabulary you need for the next phase to make sense.

**Previous:** [Phase 4](./phase-4-building-rag-end-to-end.md) · **Next:** [Phase 6: Production & Beyond](./phase-6-production-and-beyond.md)
