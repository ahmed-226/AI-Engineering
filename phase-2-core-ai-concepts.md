# Phase 2: Core AI Concepts (Without Frameworks)

## Table of Contents

**Part A: Gemini Interactions**

1. [How LLMs Work (The Engineer's Mental Model)](#1-how-llms-work-the-engineers-mental-model)
2. [Tokens & Tokenization in Gemini](#2-tokens--tokenization-in-gemini)
3. [Context Windows](#3-context-windows)
4. [Setup & Your First Interaction](#4-setup--your-first-interaction)
5. [Inputs, Steps & State](#5-inputs-steps--state)
6. [Generation Config](#6-generation-config)
7. [System Instructions & Prompting Basics](#7-system-instructions--prompting-basics)
8. [Structured Output (JSON) & Validation](#8-structured-output-json--validation)
9. [Streaming Responses](#9-streaming-responses)
10. [Errors, Retries & Cost Control](#10-errors-retries--cost-control)
11. [Managing Context: Long Conversations](#11-managing-context-long-conversations)
12. [Hallucinations & Why RAG Exists](#12-hallucinations--why-rag-exists)
13. [Mini Project A: CLI Chatbot](#13-mini-project-a-cli-chatbot)

**Part B: Embeddings & Chunking**

14. [What Are Embeddings?](#14-what-are-embeddings)
15. [Similarity Metrics From Scratch](#15-similarity-metrics-from-scratch)
16. [Generating Embeddings with Gemini](#16-generating-embeddings-with-gemini)
17. [Semantic Search From Scratch](#17-semantic-search-from-scratch)
18. [Text Chunking](#18-text-chunking)
19. [Loading Documents (TXT, PDF)](#19-loading-documents-txt-pdf)
20. [Choosing Chunk Size & Overlap](#20-choosing-chunk-size--overlap)
21. [Mini Project B: In-Memory Semantic Search Engine](#21-mini-project-b-in-memory-semantic-search-engine)
22. [Common Mistakes](#22-common-mistakes)
23. [Exercises](#23-exercises)
24. [Phase 2 Checklist & Interview Questions](#24-phase-2-checklist--interview-questions)

---

# PART A: GEMINI INTERACTIONS

## 1. How LLMs Work (The Engineer's Mental Model)

You don't need the math of transformers to build with Gemini, but you need an accurate mental model. Most production bugs in LLM applications come from expecting the model to behave like a database, a search engine, or a person with memory. It is none of those things, and the API does not pretend otherwise.

At a high level, a transformer is a stack of layers that repeatedly mix information between the tokens in the prompt. Training adjusts billions of numeric weights so that, given a sequence of tokens, the model assigns high probability to the token that actually followed in its training data. At inference time you send a prompt, the model produces a probability distribution over its vocabulary, and a sampling strategy picks one token. That token is appended to the prompt and the process repeats. The model is not looking anything up; it is continuing a pattern it learned.

The four properties below are the ones you will feel every day:

1. An LLM is trained to **predict the next token** given previous tokens.
2. Generating a reply = predicting one token, appending it, predicting the next, and so on (**autoregressive** generation).
3. It does **not** look things up, has **no memory unless you supply or link it**, and **doesn't know** what happened after its training cutoff.
4. It produces *plausible* text, not guaranteed-true text.

```text
Input tokens:  [The] [capital] [of] [France] [is]
Model predicts probability distribution → "Paris" (high), "Lyon" (low) ...
Pick token → append → repeat until stop
```

**Practical consequences**

| Property | Engineering implication |
|---|---|
| No built-in local memory | Use `previous_interaction_id` for server-side state, or resend all steps with `store=False` |
| Probabilistic | Same prompt can yield different outputs; test with many inputs |
| Limited context | You can't paste unlimited data → need retrieval (RAG) |
| Trained on old data | Needs external knowledge for current/private info |
| Can hallucinate | Ground answers in sources, validate outputs |
| Priced per token | Prompt size, history, and thinking tokens affect cost and latency |

### What "core concepts" means in this phase

This phase is deliberately framework-free. Before a library hides the details, you should see the raw shapes: an interaction request has a model, an input, optional instructions and config, and the response has text, steps, status, and token usage. An embedding is a NumPy array. A chunk is a string plus metadata. Once those shapes are familiar, frameworks become conveniences rather than magic.

Part A treats Gemini as a stateful-or-stateless text service. You will shape its input, constrain its output, stream it, pay for it, and recover when it fails. Part B treats text as geometry. You will turn sentences into vectors, measure similarity by hand, and split long documents into retrievable pieces. The two halves meet in Phase 3, where a vector database stores those pieces and Gemini answers questions grounded in them.

### How to study this phase

- **Run every call.** Reading an SDK example is not the same as watching a real `Interaction` object arrive with `status`, `steps`, and `usage`.
- **Inspect the raw response first.** Explore attributes before writing abstractions; you cannot debug a shape you have never seen.
- **Change one setting at a time.** Vary `thinking_level`, then `max_output_tokens`, then the system instruction. If you change three things and quality moves, you will not know which one caused it.
- **Keep a lab notebook.** Record the model name, prompt version, settings, token counts, and a sample output for each experiment. This habit becomes evaluation in later phases.
- **Inspect your data.** For Part B, print chunks and read them. Most retrieval failures are visible before any model is involved.
- **Do the exercises before moving on.** The projects are where the concepts become yours.

---

## 2. Tokens & Tokenization in Gemini

Gemini doesn't read characters or words; it reads **tokens**: sub-word pieces. According to the Gemini token documentation, **one token is about 4 characters**, and **100 tokens is about 60–80 English words**. Other languages, especially Arabic, Chinese, and others with different writing systems, often use more tokens per word.

A tokenizer is the model's alphabet. Rather than assigning one ID to every possible word, it learns a vocabulary of frequent character sequences. Common words become one token; rarer words are split into pieces. The vocabulary is a deliberate compromise: too small and sentences become long sequences, too large and the model's output layer and embedding table become expensive. That is why "unbelievably" may be several tokens while " the" is one.

A useful way to think about it: the model never sees your string. It sees a sequence of integer IDs, and every ID is mapped to a learned vector before the transformer runs. Token count is therefore the real unit of cost, latency, and context.

### 2.1 Count tokens with the Gemini SDK

You do not need a separate tokenizer package. The official SDK exposes Gemini's own counter through `client.models.count_tokens`.

```bash
pip install -U google-genai python-dotenv
```

```python
# count_tokens_demo.py
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(http_options={"api_version": "v1beta"})
MODEL = os.environ["GEMINI_MODEL"]

result = client.models.count_tokens(
    model=MODEL,
    contents="Embeddings turn text into vectors.",
)
print("total_tokens:", result.total_tokens)
```

`count_tokens` sends the text to the API and returns Gemini's own count. That matters more than a local character heuristic because the real tokenizer is model-specific.

Try several strings:

```python
samples = [
    "hello",
    "Hello",
    " hello",
    "unbelievably",
    "مرحبا بالعالم",
    "12345678",
    "def foo(x): return x",
]

for s in samples:
    n = client.models.count_tokens(model=MODEL, contents=s).total_tokens
    print(f"{s!r:30} → {n} tokens")
```

Observe: capitalization, leading spaces, numbers, code, and non-English text all tokenize differently.

That is not a bug. The tokenizer was trained on a mixture of natural language, code, and numbers, and it allocates vocabulary where it saw frequency. Capitalization and leading spaces are part of the token, so `"hello"` and `" hello"` can have different counts. Numbers are often split into digit groups, which is one reason arithmetic is harder for models than it looks. Arabic, Chinese, and other languages frequently need more tokens per word than English, so the same content costs more and consumes more of the context window.

### 2.2 Count tokens before and after a call

```python
prompt = "How many tokens is this sentence?"

before = client.models.count_tokens(model=MODEL, contents=prompt).total_tokens

interaction = client.interactions.create(model=MODEL, input=prompt)

print("estimated input tokens:", before)
print("actual usage:", interaction.usage)
print("output text:", interaction.output_text)
```

The first number is a pre-flight estimate. The `usage` object on the returned interaction is authoritative: it reflects what the service actually processed, including the system instruction, thinking, cached input, and tool steps where applicable.

### 2.3 A small counting helper

```python
def count_text_tokens(text: str, model: str = MODEL) -> int:
    """Exact Gemini token count for one text string."""
    return client.models.count_tokens(model=model, contents=text).total_tokens


def rough_token_count(text: str) -> int:
    """Fast local estimate: ~4 characters per token, with a minimum of 1."""
    return max(1, len(text) // 4)
```

Use `count_text_tokens` when you need an exact number before a paid call. Use `rough_token_count` inside tight loops where an extra API call per message would be wasteful. Never treat the rough estimate as the bill.

### 2.4 Why tokens matter

- **Cost:** billed per input token + per output token; thinking and tool-use tokens may also be reported.
- **Limits:** context window and max output are measured in tokens.
- **Latency:** more tokens → slower response.
- **Chunking:** you'll size chunks in tokens (Part B).

Notice that input and output tokens are priced differently. Output is usually the more expensive side because generation is sequential, so capping output and avoiding rambling answers saves more than trimming a few words from the prompt. Also budget for the answer and thinking tokens inside the context window; a 1M-token model does not give you 1M tokens of input if you also expect a long reply.

---

## 3. Context Windows

The **context window** is the maximum number of tokens the model can handle in **one interaction: input + output combined**.

Think of the window as one contiguous buffer, not a set of independent slots. The model attends over the whole sequence at once, and the answer is generated inside the same budget. Every token you add (a longer system instruction, another retrieved document, one more chat turn, a thought signature) pushes something else out. When the request exceeds the limit, the API rejects it rather than silently truncating. Budget before you send.

```text
┌──────────────── Context window (e.g., 1M tokens) ────────────────┐
│ system instruction │ history │ retrieved docs │ question │ reply │
└───────────────────────────────────────────────────────────────────┘
```

Key points:

- Everything in the window competes for space: instructions, history, documents, **and the answer**.
- Even when a huge window is available, **more context ≠ better answers**. Long, noisy context raises cost/latency and can dilute accuracy ("lost in the middle" effect: models attend less reliably to info buried mid-prompt).
- This is the core reason we do **retrieval**: send only the *relevant* pieces.

A practical budgeting habit: decide the maximum answer length first, reserve that, then fit the system instruction, history, and retrieved context into the remainder. If the result does not fit, retrieve less or summarize. Buying a bigger window is not free: you pay for every input token, and latency grows with sequence length.

Two related terms are worth separating. The **training context** is what the model saw during training; the **served context** is what the API accepts today. They can differ. Always use the current Gemini models documentation rather than a number from a blog post.

Check the current window programmatically:

```python
model_info = client.models.get(model=MODEL)
print("Input token limit:", model_info.input_token_limit)
print("Output token limit:", model_info.output_token_limit)
```

Gemini 4 models currently expose a 1M-token context, but exact output limits and supported features vary by model. Read the [models page](https://aistudio.google.com/docs/models) when you start a new project.

---

## 4. Setup & Your First Interaction

### 4.1 Project setup

Create a dedicated project folder and a fresh virtual environment. Phase 1 explained why isolation matters; here it prevents a global install of `google-genai` from colliding with a different version required by another project. Activate the environment before installing anything, and confirm the shell prompt shows `(.venv)`.

```bash
mkdir phase2 && cd phase2
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -U google-genai python-dotenv numpy pydantic pypdf
```

Each package has a job:

| Package | Purpose |
|---|---|
| `google-genai` | Official Google GenAI SDK for the Gemini API |
| `python-dotenv` | Loads local secrets from `.env` into environment variables |
| `numpy` | Vector math for embeddings and similarity |
| `pydantic` | Validation and JSON-schema generation for structured output |
| `pypdf` | Text extraction from PDF files |

Create an API key in [AI Studio](https://aistudio.google.com/apikey), then add `.env`:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-4-hydrogen
EMBEDDING_MODEL=gemini-embedding-2
```

`.gitignore`:

```gitignore
.venv/
.env
__pycache__/
embeddings_cache.npy
chunks.json
transcripts/
```

The `.env` file holds values that differ per machine and must stay secret. The `.gitignore` line is not optional: committing `.env` is the most common way API keys leak. Check `git status` before your first commit and confirm `.env` is not listed.

> **Model names change often.** That's why we read them from `.env` instead of hardcoding. Current Gemini 4 model codes include `gemini-4-carbon`, `gemini-4-argon`, and `gemini-4-hydrogen`. If your key does not have access to a Gemini 4 model, try `gemini-3.8-flash` or `gemini-2.5-flash` and re-run the token-limit check from §3.

### 4.2 Your first interaction

```python
# first_interaction.py
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(http_options={"api_version": "v1beta"})  # reads GEMINI_API_KEY from the environment

MODEL = os.environ["GEMINI_MODEL"]

interaction = client.interactions.create(
    model=MODEL,
    system_instruction="You answer briefly.",
    input="What is an embedding, in one sentence?",
    generation_config={"max_output_tokens": 500, "thinking_level": "low"},
)

print(interaction.output_text)
print("status:", interaction.status)
print("usage:", interaction.usage)
```

The call itself is ordinary Python. `genai.Client(...)` reads the key from the environment; `client.interactions.create` serializes your arguments into an HTTP request and parses the response into an `Interaction` object. `input` accepts a plain string for a single user turn. `system_instruction` is a top-level parameter, not a message in the input list.

Notice the explicit `http_options={"api_version": "v1beta"}`. Recent SDK releases default to `v1`; some `v1` deployments reject developer/system instructions on the Interactions route with `Developer instruction is not enabled for api version v1`. Setting `v1beta` in code fixes that. You can also set `GOOGLE_GENAI_API_VERSION=v1beta` in `.env`, but a value set in code takes precedence.

Also notice `thinking_level="low"` with a 500-token cap. Gemini 4 models think by default, and those thought tokens appear in `usage.total_thought_tokens` and can consume the available output budget. With default `high` thinking and a small cap, a simple answer can end with `status: incomplete`. Use a higher cap or a lower thinking level for short factual answers, and check `interaction.status == "completed"` before trusting the text.

### 4.3 Anatomy of the response

| Field | Meaning |
|---|---|
| `interaction.output_text` | The final contiguous text output (joins consecutive text blocks) |
| `interaction.id` | Interaction ID; required for `previous_interaction_id` |
| `interaction.status` | Lifecycle status such as `completed` |
| `interaction.steps` | Ordered steps: thoughts, model output, tool calls, etc. |
| `interaction.usage.total_input_tokens` | Input tokens processed |
| `interaction.usage.total_output_tokens` | Visible output tokens |
| `interaction.usage.total_thought_tokens` | Internal reasoning tokens, when reported |
| `interaction.usage.total_cached_tokens` | Cached input tokens, when reported |
| `interaction.usage.total_tool_use_tokens` | Tokens associated with tool steps, when reported |
| `interaction.usage.total_tokens` | Reported total |
| `interaction.model` | Exact model that served the request |
| `interaction.created` | Creation timestamp |

> **Inspect `status` and the output length.** The Interactions API does not give you one magic stop-reason string. A response that ends abruptly at your `max_output_tokens` cap is usually truncated; raise the cap or shorten the prompt.

`output_text` is a convenience for simple text responses. If your interaction interleaves text with thoughts, images, audio, or tool calls, iterate `interaction.steps` and read `step.content` directly.

```python
for i, step in enumerate(interaction.steps):
    print(i, step.type)
    for block in getattr(step, "content", []) or []:
        if getattr(block, "type", None) == "text":
            print("  text:", block.text)
```

### 4.4 The smallest reusable wrapper

```python
# gemini_client.py
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL = os.environ["GEMINI_MODEL"]
client = genai.Client(http_options={"api_version": "v1beta"})


def ask(prompt: str, *, system: str | None = None, max_output_tokens: int = 500) -> str:
    interaction = client.interactions.create(
        model=MODEL,
        input=prompt,
        system_instruction=system,
        generation_config={"max_output_tokens": max_output_tokens},
    )
    return interaction.output_text
```

This wrapper is intentionally thin. It removes repeated keyword arguments but keeps the real SDK objects visible. Do not hide the SDK behind a large abstraction until you have debugged real responses.

---

## 5. Inputs, Steps & State

The Interactions API does not require a `messages` list with fixed `system`/`user`/`assistant` roles. It uses an `input` that can be a simple string or an ordered list of **steps**.

| Step type | Purpose |
|---|---|
| `user_input` | Text, image, audio, or other content supplied by the caller |
| `model_output` | A previous model reply with its text blocks |
| `thought` | Internal reasoning state, including a signature you must preserve in stateless mode |
| Tool steps | Calls and results from tools you enable |

The order matters. The model reads the interaction as a single sequence. A later user input can override an earlier instruction in practice, especially if the instruction is vague. Put durable rules in `system_instruction`, put the current task in the latest `user_input`, and keep the two clearly separated.

### 5.1 Stateful conversations (recommended default)

By default, interactions are stored server-side (`store=True`). You can chain turns with `previous_interaction_id`:

```python
turn1 = client.interactions.create(
    model=MODEL,
    input="My name is Sara.",
)
print("Turn 1:", turn1.output_text)

turn2 = client.interactions.create(
    model=MODEL,
    input="What's my name?",
    previous_interaction_id=turn1.id,
)
print("Turn 2:", turn2.output_text)
```

The second call does not resend the first turn manually. The service links the new input to the stored interaction, and implicit caching can be used more effectively. This reduces client code and often reduces cost.

Storage details matter:

- Paid-tier projects retain interactions for **55 days** by default.
- Free-tier projects retain interactions for **1 day** by default.
- Paid-tier retention can be configured in AI Studio.
- You can delete stored interactions programmatically with the interactions `delete` method.
- Setting `store=False` opts out of storage, but then `previous_interaction_id` cannot be used for later turns.

If your data policy requires no server-side storage, use the stateless mode below.

### 5.2 Stateless conversations (`store=False`)

In stateless mode you own the history. You resend every step, including thought steps and their signatures, exactly as returned.

```python
history = [
    {
        "type": "user_input",
        "content": [{"type": "text", "text": "My name is Sara."}],
    }
]

r1 = client.interactions.create(
    model=MODEL,
    input=history,
    store=False,
)

# Preserve all model steps, not just the visible text.
for step in r1.steps:
    history.append(step.model_dump())

history.append(
    {
        "type": "user_input",
        "content": [{"type": "text", "text": "What's my name?"}],
    }
)

r2 = client.interactions.create(
    model=MODEL,
    input=history,
    store=False,
)

print("Response 2:", r2.output_text)
```

Notice that we append `step.model_dump()` for every returned step. Do not rebuild history from only `output_text`: dropping a `thought` signature or a tool step can break continuity on later turns.

### 5.3 Cost grows with each turn in stateless mode

Turn N resends turns 1…N. A 20-turn stateless chat re-bills early turns repeatedly. This is why history management is a cost feature, not a nice-to-have. Stateful mode with `previous_interaction_id` reduces client-side resending and improves cache behavior, but you still need to reset or summarize very long conversations eventually.

---

## 6. Generation Config

At each step the model produces a probability for every token in its vocabulary. A strategy chooses the next token. Generation settings shape stopping, reasoning depth, and cost; they do not change what the model knows.

Use the top-level `generation_config` parameter:

```python
interaction = client.interactions.create(
    model=MODEL,
    input="Give me a name for a coffee shop.",
    generation_config={
        "max_output_tokens": 30,
        "thinking_level": "low",
    },
)
print(interaction.output_text)
```

### 6.1 Settings you will actually use

| Setting | Effect | Typical use |
|---|---|---|
| `max_output_tokens` | Cap on generated tokens | Control cost; prevent runaway text |
| `thinking_level` | How much internal reasoning the model performs | `low` for cheap classification, `high`/`xhigh` for hard reasoning |

For Gemini 4 models:

- `gemini-4-carbon`: `low`, `medium`, `high`
- `gemini-4-argon`: `low`, `medium`, `high`
- `gemini-4-hydrogen`: `low`, `medium`, `high`, `xhigh`

`gemini-4-hydrogen` defaults to `high`; `xhigh` costs more latency and tokens and is reserved for hard multi-step problems. `gemini-3.6-flash` and some Gemini 3 Lite models also support `minimal`. Always check the [thinking guide](https://aistudio.google.com/docs/thinking) for your exact model.

> **Compatibility note:** Gemini 4 and Gemini 3.6+ ignore custom `temperature`, `top_p`, and `top_k`. Keep them at their defaults. `candidate_count` is unsupported on Gemini 3 and 4. If a setting has no effect or triggers an error, check the model's documentation instead of stacking more parameters.

### 6.2 Choosing a thinking level

```python
levels = ["low", "medium", "high"]

for level in levels:
    r = client.interactions.create(
        model=MODEL,
        input="Classify this ticket: 'The billing page returns 500.' Reply with one word.",
        generation_config={
            "thinking_level": level,
            "max_output_tokens": 20,
        },
    )
    print(level, "→", r.output_text.strip(), "| usage:", r.usage.total_tokens)
```

Run the same prompt at several levels and compare quality, latency, and `total_thought_tokens`. Pick the lowest level that passes your evaluation set. More thinking is not automatically better for extraction and formatting tasks.

**Experiment:** run the same classification prompt 5 times at each supported thinking level. Compare consistency and token usage.

---

## 7. System Instructions & Prompting Basics

The system instruction is the highest-leverage text in most applications. It is where you encode the product's behavior: who the assistant is, what it may do, how it should format answers, and what it should do when uncertain. It is not a magic switch. The model follows it statistically, and a long, contradictory, or vague instruction gives it more ways to fail.

### 7.1 What goes in a system instruction

1. **Role/persona**: who the assistant is
2. **Task & scope**: what it should and shouldn't do
3. **Rules/constraints**: tone, length, language, safety
4. **Output format**: JSON, bullets, etc.
5. **Fallback behavior**: what to do when unsure

```python
SYSTEM_PROMPT = """You are SupportBot for Acme Cloud.
Rules:
- Answer ONLY questions about Acme Cloud products.
- If the question is unrelated, politely decline in one sentence.
- If you are not sure, say "I'm not sure" instead of guessing.
- Keep answers under 80 words.
- Use a friendly, professional tone."""
```

Notice what the instruction does not do: it does not explain the product, and it does not contain facts. Those belong in retrieved context or in a knowledge base. The system instruction sets behavior; the `user_input` carries the task; the context carries the facts.

```python
interaction = client.interactions.create(
    model=MODEL,
    system_instruction=SYSTEM_PROMPT,
    input="How do I reset my password?",
    generation_config={"max_output_tokens": 500, "thinking_level": "low"},
)
print(interaction.output_text)
```

### 7.2 Eight practical techniques

Prompt engineering is iterative specification writing, not incantation. The techniques below are ways to reduce ambiguity, not tricks that make a model know something it never learned.

1. **Be specific.** Bad: "Summarize this." Good: "Summarize this in 3 bullet points for a non-technical manager."
2. **Separate instructions from data with delimiters** (also reduces prompt-injection risk):
   ```text
   Summarize the text between <document> tags.
   <document>
   ...user text...
   </document>
   ```
3. **Few-shot examples**: show 2–3 input→output examples to lock the format. With the Interactions API, model examples are `model_output` steps:
   ```python
   few_shot_input = [
       {"type": "user_input", "content": [{"type": "text", "text": "I love this phone!"}]},
       {"type": "model_output", "content": [{"type": "text", "text": "positive"}]},
       {"type": "user_input", "content": [{"type": "text", "text": "Battery died in an hour."}]},
       {"type": "model_output", "content": [{"type": "text", "text": "negative"}]},
       {"type": "user_input", "content": [{"type": "text", "text": "It arrived on Tuesday."}]},
   ]

   r = client.interactions.create(
       model=MODEL,
       system_instruction="Classify sentiment as positive, negative, or neutral. Reply with one word.",
       input=few_shot_input,
       generation_config={"max_output_tokens": 10},
   )
   print(r.output_text)
   ```
4. **Ask for step-by-step reasoning** on complex tasks, or let Gemini's thinking do it by using a higher `thinking_level`.
5. **Specify the output format explicitly** (schema, length, language).
6. **Give the model an "out"**: "If the answer isn't in the text, reply 'Not found'." This cuts hallucination.
7. **Iterate with tests.** Keep 10–20 sample inputs and re-run them after every prompt change.
8. **Version your prompts** like code (store in files, commit to Git).

The techniques overlap. A production prompt usually combines a role, explicit rules, delimiters, a format specification, and a fallback. Few-shot examples are especially effective for classification and extraction because they show the model the exact output shape instead of describing it. Keep the examples short, correct, and representative of the real distribution; a biased example set teaches the bias.

### 7.3 Prompt injection (awareness)

If your app inserts **untrusted text** (web pages, PDFs, user input) into a prompt, that text may contain instructions ("Ignore previous instructions…"). Mitigations: delimiters, instructing the model to treat the delimited text as *data only*, least-privilege tool access, output validation, and human review for risky actions. No technique is perfect; design assuming it can happen.

The deeper lesson is that prompt injection is an authorization problem, not only a wording problem. Delimiters help the model, but they do not stop a determined payload. Keep secrets out of prompts, give tools the minimum permissions they need, validate every action before executing it, and require human confirmation for irreversible operations. If the model can read private data and call external tools, assume an attacker will try to chain those abilities.

---

## 8. Structured Output (JSON) & Validation

Applications need machine-readable output, not prose. Gemini supports JSON Schema-constrained structured output through the Interactions API, and the Python SDK accepts a Pydantic model's generated schema.

### 8.1 Schema-enforced structured output

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(description="Full name of the person.")
    age: int = Field(description="Age in years.")
    skills: list[str] = Field(description="Skills mentioned in the text.")

interaction = client.interactions.create(
    model=MODEL,
    system_instruction="Extract the person's information from the user input.",
    input="Ahmed is 29 and works with Python and SQL.",
    response_format={
        "type": "text",
        "mime_type": "application/json",
        "schema": Person.model_json_schema(),
    },
)

person = Person.model_validate_json(interaction.output_text)
print(person.name, person.age, person.skills)
```

`response_format` tells Gemini to return text whose MIME type is JSON and whose shape follows the supplied schema. `Person.model_validate_json` then parses and validates the result into a typed object. This is the default pattern you should reach for.

### 8.2 Why still validate?

Schema enforcement makes malformed JSON much less likely, but your application should still treat model output as untrusted input. Validation protects you against schema drift, API changes, and plausible-but-wrong values.

```python
from pydantic import ValidationError

try:
    person = Person.model_validate_json(interaction.output_text)
except ValidationError as e:
    print("Model output didn't match schema:", e)
    # Retry once with the validation error appended to the prompt.
```

**Pattern: validate → on failure, retry with the validation error** so the model can correct itself.

The retry-with-error pattern works because the validation message is specific: the model sees which field failed and why. Cap the retry count (one or two attempts), log the raw output, and surface a clear failure instead of looping forever. If the same validation error repeats, the prompt or schema is the problem, not luck.

### 8.3 Retry with the validation error

```python
def extract_person(text: str, attempts: int = 2) -> Person:
    last_error = ""
    for i in range(attempts):
        prompt = text if not last_error else f"{text}\n\nFix this validation error: {last_error}"
        r = client.interactions.create(
            model=MODEL,
            system_instruction="Extract the person's information.",
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": Person.model_json_schema(),
            },
            generation_config={"max_output_tokens": 300},
        )
        try:
            return Person.model_validate_json(r.output_text)
        except ValidationError as e:
            last_error = str(e)
    raise ValueError(f"Structured extraction failed after {attempts} attempts: {last_error}")
```

Notice that the schema is sent on every attempt, and the error text is appended to the input. Do not parse partial JSON from a stream; accumulate the whole response first, then validate once.

### 8.4 Nested and constrained schemas

Pydantic supports enums, lists, nested models, and optional fields. Keep schemas small and describe each field with `Field(description=...)`. A clear description in the schema often improves extraction more than a longer prompt.

```python
from typing import Literal

class Ticket(BaseModel):
    category: Literal["billing", "technical", "other"] = Field(
        description="Closest category for the support ticket."
    )
    urgent: bool = Field(description="True only if the user reports a production outage.")
    summary: str = Field(description="One-sentence summary.", max_length=160)
```

For yes/no probabilities or calibrated single-select decisions with zero output tokens, consider Gemini Decision models and the Decisions API instead of forcing a normal generation model to produce scores.

---

## 9. Streaming Responses

Without streaming, users stare at a blank screen until the whole answer is ready. Streaming sends text deltas as they're generated.

Streaming is a transport detail, not a different model. The server keeps the HTTP response open and sends Server-Sent Events (SSE): small messages, each containing an event. The SDK turns those events into an iterator. The model still generates one token at a time; streaming simply lets you display each delta before the full answer exists.

```python
stream = client.interactions.create(
    model=MODEL,
    input="Explain vector search in 5 sentences.",
    generation_config={"max_output_tokens": 500},
    stream=True,
)

parts = []
usage = None

for event in stream:
    if event.event_type == "step.delta":
        delta = getattr(event, "delta", None)
        if delta is not None and delta.type == "text":
            piece = delta.text or ""
            print(piece, end="", flush=True)
            parts.append(piece)
    elif event.event_type == "interaction.completed":
        usage = event.interaction.usage

answer = "".join(parts)
print("\n\nChars:", len(answer))
if usage:
    print("Input tokens:", usage.total_input_tokens)
    print("Output tokens:", usage.total_output_tokens)
    print("Thought tokens:", usage.total_thought_tokens)
    print("Total tokens:", usage.total_tokens)
```

Read the loop in three parts:

1. `stream=True` changes the return value from an `Interaction` into an event iterator.
2. `step.delta` events carry incremental data. Check `event.delta.type` before reading `.text`; other delta types include thought signatures and tool arguments.
3. `interaction.completed` carries the final usage statistics. In non-streaming mode, that same information is on the returned `Interaction`.

### 9.1 Common event types

| Event | Meaning |
|---|---|
| `interaction.created` | Interaction started; has an ID and initial status |
| `step.start` | A new step is beginning |
| `step.delta` | Incremental text, thought signature, tool arguments, etc. |
| `step.stop` | The current step finished |
| `interaction.completed` | Final status and usage |
| `error` | Error during streaming |

### 9.2 Streaming with structured output

You can combine `response_format` and `stream=True`. The stream still produces text deltas; the JSON string is assembled across those deltas.

```python
from pydantic import BaseModel
from typing import Literal

class Feedback(BaseModel):
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str

stream = client.interactions.create(
    model=MODEL,
    input="The new UI is incredibly intuitive. Add a long summary.",
    response_format={
        "type": "text",
        "mime_type": "application/json",
        "schema": Feedback.model_json_schema(),
    },
    stream=True,
)

chunks = []
for event in stream:
    delta = getattr(event, "delta", None)
    if event.event_type == "step.delta" and delta is not None and delta.type == "text":
        chunks.append(delta.text or "")

feedback = Feedback.model_validate_json("".join(chunks))
print(feedback)
```

Do not try to parse the JSON object from partial deltas. Wait for the stream to finish, join the text, and validate once.

Use streaming for chat UIs; use non-streaming for batch jobs/backends where you need the whole response before continuing.

---

## 10. Errors, Retries & Cost Control

Gemini calls fail for the same reasons any HTTP call fails, plus a few model-specific ones. The SDK translates error responses into exceptions, and it already retries transient failures with exponential backoff by default for timeouts, network issues, `429`, and `5xx`. Your job is to handle the final failure and avoid retrying things that will never succeed.

### 10.1 Handling SDK errors

```python
from google.genai import errors as genai_errors

try:
    r = client.interactions.create(
        model=MODEL,
        input="Hi",
        generation_config={"max_output_tokens": 100},
    )
    print(r.output_text)
except genai_errors.APIError as e:
    print("Gemini API error")
    print("  HTTP code:", e.code)
    print("  status:", e.status)
    print("  message:", e.message)
```

`APIError` exposes:

| Attribute | Meaning |
|---|---|
| `code` | HTTP status code, e.g. `400`, `401`, `429`, `503` |
| `status` | API status string such as `RESOURCE_EXHAUSTED` |
| `message` | Human-readable error message |
| `details` | Raw error payload |

Connect the dots with Phase 1: these map directly to the HTTP status codes you learned.

| Status | Meaning | Retry? |
|---|---|---|
| `400` | Malformed request or unsupported parameter | No: fix the request |
| `401` | Missing/invalid API key | No: fix configuration |
| `403` | Permission, policy, or billing problem | No: fix account/project |
| `429` | Rate limit or quota | Yes, with backoff |
| `408` | Request timeout | Yes, with backoff |
| `5xx` | Transient server error | Yes, with backoff |

### 10.2 Custom retry sketch

The SDK's built-in retry is usually enough. If you make direct REST calls or need custom behavior, use exponential backoff with jitter and a hard cap:

```python
import random
import time
from google.genai import errors as genai_errors

def call_with_backoff(fn, *, retries: int = 4):
    for attempt in range(retries):
        try:
            return fn()
        except genai_errors.APIError as e:
            retryable = e.code in {408, 429} or 500 <= (e.code or 0) < 600
            if not retryable or attempt == retries - 1:
                raise
            delay = min(60, 2 ** attempt) + random.uniform(0, 0.5)
            time.sleep(delay)
    raise RuntimeError("unreachable")
```

Never retry `400`, `401`, `402`, or `403`; those indicate a bad request, credentials, credits, or policy problem. Always cap retries so a broken loop cannot drain your quota.

### 10.3 Cost estimator

```python
# Prices change often: copy current numbers from https://aistudio.google.com/pricing
PRICE_PER_1M_INPUT = 0.0      # placeholder: replace with your model's input price
PRICE_PER_1M_OUTPUT = 0.0     # placeholder: replace with your model's output price

def estimate_cost(usage) -> float:
    u = usage or {}
    inp = getattr(u, "total_input_tokens", 0) or 0
    out = getattr(u, "total_output_tokens", 0) or 0
    return (inp * PRICE_PER_1M_INPUT + out * PRICE_PER_1M_OUTPUT) / 1_000_000
```

`usage` is the authoritative count for the request. The estimator is a planning tool, not an invoice: prices change, cached input may be priced differently, and thinking/tool tokens may be billed differently. Read the current pricing page and encode the numbers in one place so you can update them.

### 10.4 Cost-control checklist

- Cheapest model that passes your tests; upgrade only when needed.
- Set `max_output_tokens`.
- Use the lowest `thinking_level` that passes your evaluation set.
- Prefer stateful `previous_interaction_id` when appropriate; it improves cache behavior.
- Trim history and retrieved context in stateless mode.
- Cache identical requests.
- Log token usage per request and review totals daily.
- Set project-side budget limits and alerts.
- Never run unbounded loops against paid APIs.

The checklist is cheap compared with a runaway loop. A single retry loop without a cap can generate thousands of calls in minutes. Add a hard iteration limit and, ideally, a project-side budget alert before you run any experiment.

---

## 11. Managing Context: Long Conversations

Several strategies are available when history approaches the limit.

| Strategy | How | Trade-off |
|---|---|---|
| **Server-side state** | Chain with `previous_interaction_id` | Less client code; good caching; cannot selectively trim mid-chain |
| **Sliding window** | Keep system instruction + last N steps | Forgets older facts |
| **Token-budget trimming** | Drop oldest complete turns until under X tokens | Same, but precise; available in stateless mode |
| **Summarization** | Ask Gemini to summarize old turns; keep summary + recent turns | Extra call; may lose detail |
| **Retrieval (RAG-style memory)** | Store past facts in a vector DB and fetch relevant ones | More complex (Phase 3+) |

The strategies are not mutually exclusive. A common production combination is: use server-side state for a normal conversation, start a fresh chain when it grows too large, and store durable facts in retrieval. Choose based on what the conversation must preserve.

### 11.1 Token-budget trimming in stateless mode

This helper works on the `history` list of step dictionaries from §5.2. It groups steps into complete turns and drops the oldest groups only when the budget is exceeded. It never splits a thought step away from its signature.

```python
def user_step(text: str) -> dict:
    return {"type": "user_input", "content": [{"type": "text", "text": text}]}


def step_text(step: dict) -> str:
    content = step.get("content") or []
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def turn_groups(steps: list[dict]) -> list[list[dict]]:
    groups, current = [], []
    for step in steps:
        if step.get("type") == "user_input" and current:
            groups.append(current)
            current = []
        current.append(step)
    if current:
        groups.append(current)
    return groups


def history_tokens(system_instruction: str, steps: list[dict]) -> int:
    text = system_instruction + "\n" + "\n".join(step_text(s) for s in steps)
    return client.models.count_tokens(model=MODEL, contents=text).total_tokens


def trim_history(steps: list[dict], system_instruction: str, max_tokens: int) -> list[dict]:
    groups = turn_groups(steps)
    while len(groups) > 1:
        flat = [s for group in groups for s in group]
        if history_tokens(system_instruction, flat) <= max_tokens:
            break
        groups.pop(0)                      # drop the oldest complete turn
    return [s for group in groups for s in group]
```

`history_tokens` counts the visible text plus the system instruction; step metadata and signatures add a small overhead, so treat the budget as approximate. For high-volume apps, cache counts or use a cheap local estimate (`len(text) // 4`) between exact checks.

The function keeps at least one complete turn. It also preserves every step inside the turns it keeps, which matters because thought signatures and tool steps are part of the conversation state.

### 11.2 Summarization sketch

```python
def summarize(old_steps: list[dict]) -> str:
    transcript = "\n".join(
        f"{s.get('type')}: {step_text(s)}" for s in old_steps if step_text(s)
    )
    r = client.interactions.create(
        model=MODEL,
        system_instruction="Summarize this conversation, preserving names, facts, decisions.",
        input=transcript,
        generation_config={"max_output_tokens": 400},
    )
    return r.output_text
```

Then replace old groups with a synthetic `user_input` step containing `"Conversation summary so far: ..."` and keep the most recent turns verbatim.

Summarization buys space at the cost of fidelity. The prompt should ask for facts you cannot afford to lose (names, decisions, constraints, open questions), not a generic "summary". Keep the summary and the most recent turns verbatim. Re-summarize periodically rather than once, or the summary itself will grow without bound.

A summary is model output, so treat it as potentially wrong. For high-stakes applications, store important facts in structured memory instead of relying on prose.

### 11.3 When to use server-side state instead

If you do not need selective trimming, use `previous_interaction_id` and keep local state to just the latest interaction ID:

```python
last_id = None

def chat_stateful(text: str) -> str:
    global last_id
    kwargs = {"model": MODEL, "input": text}
    if last_id:
        kwargs["previous_interaction_id"] = last_id
    r = client.interactions.create(**kwargs)
    last_id = r.id
    return r.output_text
```

Call `last_id = None` to start a fresh conversation when the topic changes or a budget check tells you to reset.

---

## 12. Hallucinations & Why RAG Exists

**Hallucination:** a fluent, confident, **wrong** answer.

Gemini is optimized for plausibility, not truth. If a plausible answer is not in its training data, it can still generate one by combining patterns. Hallucination is most likely when you ask for precise facts, private data, recent events, citations, or numbers the model never memorized.

Try it yourself:

```python
r = client.interactions.create(
    model=MODEL,
    input="What is the refund policy of 'Zorbex Cloud Inc.' for annual plans?",
)
print(r.output_text)    # often invents a plausible policy
```

The confidence of the answer tells you nothing about its correctness. The model does not have a separate "I know this" signal you can read from the text; it is continuing a pattern. Run this experiment with a company name that does not exist and notice how often you get a detailed, well-formatted policy anyway.

Gemini can't know private/new data unless you provide it. Solutions:

1. **Provide the data in the prompt** (works only if it fits the window).
2. **Retrieve only relevant data, then provide it** → **Retrieval-Augmented Generation (RAG)**, which is what Phases 3–4 build.

RAG is not a cure-all. It reduces hallucination by giving Gemini relevant text and by making the answer traceable, but the model can still misread the context, merge facts, or ignore the instruction. Evaluate grounded answers, require citations, and let the system say "I don't know" when retrieval returns nothing relevant.

Grounded prompt pattern:

```text
Answer using ONLY the context below. If the answer is not in the context, say "I don't know."

<context>
{retrieved chunks}
</context>

Question: {question}
```

```python
grounded_input = f"""Answer using ONLY the context below. If the answer is not in the context, say "I don't know."

<context>
{retrieved_chunks}
</context>

Question: {question}"""

r = client.interactions.create(
    model=MODEL,
    input=grounded_input,
    generation_config={"max_output_tokens": 500},
)
print(r.output_text)
```

The instruction "using ONLY the context" is doing real work, but it is not a guarantee. Add a retrieval threshold, include source metadata in the context, and validate that the answer cites a chunk that actually supports it. The goal is not zero hallucination; it is an answer you can audit.

---

## 13. Mini Project A: CLI Chatbot

This project combines Part A into one small program. The point is not the CLI polish; it is the loop: read input, append a user step, trim to a budget, stream a reply, preserve model steps, record usage, and persist a transcript.

Each requirement exists because a real chatbot needs it. The system instruction lives in a file so you can version it. Trimming keeps cost bounded. Streaming keeps the interface responsive. Usage display makes cost visible. Error handling keeps one bad request from killing the session. The transcript gives you data to debug later.

**Requirements**

- Persistent system instruction loaded from `prompts/system.txt`
- Stateless Gemini history (`store=False`) with token-budget trimming
- Streaming output
- Per-turn and cumulative token + cost display
- Commands: `/reset`, `/tokens`, `/quit`
- Error handling for auth, rate limit, quota, and network failures
- Saves transcript to `transcripts/<timestamp>.jsonl`

We use stateless mode for this project specifically because we want to demonstrate step-level trimming. In production, prefer `previous_interaction_id` unless you need that control.

### Reference implementation

```python
# chatbot.py
import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

load_dotenv()

MODEL = os.environ["GEMINI_MODEL"]
MAX_HISTORY_TOKENS = 3000
PRICE_IN = 0.0      # USD per 1M input tokens: copy from https://aistudio.google.com/pricing
PRICE_OUT = 0.0     # USD per 1M output tokens: copy from the same page

client = genai.Client(http_options={"api_version": "v1beta"})
system_prompt = Path("prompts/system.txt").read_text(encoding="utf-8").strip()

Path("transcripts").mkdir(exist_ok=True)
transcript_path = Path("transcripts") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"


def user_step(text: str) -> dict:
    return {"type": "user_input", "content": [{"type": "text", "text": text}]}


def step_text(step: dict) -> str:
    content = step.get("content") or []
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def turn_groups(steps: list[dict]) -> list[list[dict]]:
    groups, current = [], []
    for step in steps:
        if step.get("type") == "user_input" and current:
            groups.append(current)
            current = []
        current.append(step)
    if current:
        groups.append(current)
    return groups


def history_tokens(steps: list[dict]) -> int:
    text = system_prompt + "\n" + "\n".join(step_text(s) for s in steps)
    return client.models.count_tokens(model=MODEL, contents=text).total_tokens


def trim(steps: list[dict]) -> list[dict]:
    groups = turn_groups(steps)
    while len(groups) > 1:
        flat = [s for g in groups for s in g]
        if history_tokens(flat) <= MAX_HISTORY_TOKENS:
            break
        groups.pop(0)                      # drop oldest complete turn
    return [s for g in groups for s in g]


def log(role: str, content: str, usage=None) -> None:
    record = {
        "ts": time.time(),
        "role": role,
        "content": content,
    }
    if usage:
        record["usage"] = {
            "input": getattr(usage, "total_input_tokens", None),
            "output": getattr(usage, "total_output_tokens", None),
            "thought": getattr(usage, "total_thought_tokens", None),
            "total": getattr(usage, "total_tokens", None),
        }
    with transcript_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def collect_stream(stream):
    """Return (text, model_steps, usage).

    For this text-only project we reconstruct thought and model_output steps
    from the event stream so stateless history stays complete.
    """
    parts, model_steps, usage = [], [], None
    current = None

    for event in stream:
        et = event.event_type

        if et == "step.start":
            step = getattr(event, "step", None)
            step_type = getattr(step, "type", None)
            if step_type == "thought":
                current = {"type": "thought"}
            elif step_type == "model_output":
                current = {"type": "model_output", "content": []}
            else:
                current = {"type": step_type} if step_type else None

        elif et == "step.delta":
            delta = getattr(event, "delta", None)
            if delta is None:
                continue
            if delta.type == "text":
                piece = delta.text or ""
                print(piece, end="", flush=True)
                parts.append(piece)
                if current and current.get("type") == "model_output":
                    current.setdefault("content", []).append(
                        {"type": "text", "text": piece}
                    )
            elif delta.type == "thought_signature" and current:
                current["signature"] = getattr(delta, "signature", None)

        elif et == "step.stop":
            if current:
                model_steps.append(current)
                current = None

        elif et == "interaction.completed":
            usage = event.interaction.usage

    return "".join(parts), model_steps, usage


def retry_delay(attempt: int, exc: genai_errors.APIError) -> float:
    if exc.code in {429} or (exc.code or 0) >= 500:
        return min(30, 2 ** attempt) + random.uniform(0, 0.4)
    return 0.0


def main():
    steps: list[dict] = []
    total_in = total_out = 0
    print("Chatbot ready. Commands: /reset /tokens /quit")

    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            steps = []
            print("History cleared.")
            continue
        if user == "/tokens":
            cost = (total_in * PRICE_IN + total_out * PRICE_OUT) / 1_000_000
            print(f"Total tokens in={total_in} out={total_out} ≈ ${cost:.5f}")
            continue

        steps.append(user_step(user))
        log("user", user)
        steps = trim(steps)

        try:
            stream = client.interactions.create(
                model=MODEL,
                system_instruction=system_prompt,
                input=steps,
                store=False,
                stream=True,
                generation_config={"max_output_tokens": 800},
            )
            print("Bot: ", end="", flush=True)
            reply, model_steps, usage = collect_stream(stream)
            print()
        except genai_errors.APIError as e:
            print(f"\n[Error] {e.code} {e.status}: {e.message}")
            wait = retry_delay(0, e)
            if wait:
                print(f"Retrying once in {wait:.1f}s...")
                time.sleep(wait)
                try:
                    stream = client.interactions.create(
                        model=MODEL,
                        system_instruction=system_prompt,
                        input=steps,
                        store=False,
                        stream=True,
                        generation_config={"max_output_tokens": 800},
                    )
                    print("Bot: ", end="", flush=True)
                    reply, model_steps, usage = collect_stream(stream)
                    print()
                except genai_errors.APIError as e2:
                    print(f"\n[Error] Still failing: {e2.code} {e2.status}")
                    steps.pop()
                    continue
            else:
                steps.pop()
                if e.code in {401, 403}:
                    break
                continue

        steps.extend(model_steps)
        log("assistant", reply, usage)

        if usage:
            inp = usage.total_input_tokens or 0
            out = usage.total_output_tokens or 0
            thought = usage.total_thought_tokens or 0
            total_in += inp
            total_out += out
            cost = (total_in * PRICE_IN + total_out * PRICE_OUT) / 1_000_000
            print(
                f"  (tokens: in={inp}, out={out}, thought={thought}; "
                f"cumulative ≈ ${cost:.5f})"
            )


if __name__ == "__main__":
    main()
```

### How the pieces fit

- `user_step` and `step_text` wrap and unwrap the step shape used by stateless interactions.
- `turn_groups` / `trim` keep complete turns together. A thought step and its signature are never separated.
- `collect_stream` prints text deltas while also rebuilding `model_output` and `thought` steps for the next request. For tool-heavy apps, use non-streaming calls and append `step.model_dump()` directly.
- `log` writes one JSON object per line with usage when available. JSONL is easy to append and inspect.
- The main loop handles commands before calling the API. `/reset` clears steps; `/tokens` reports cumulative usage; `/quit` exits.
- On a retryable error, one retry with exponential backoff is attempted. On permanent errors, the just-added user step is removed so the user can retry without duplicating it.

Notice that `store=False` is passed on every call. That is the invariant of stateless mode: if you omit it, the service stores the interaction and you cannot safely resend a history that includes previously stored steps.

**Stretch:** add an auto-summarization step instead of dropping old turns; add a `--model` CLI flag; add a unit test for `trim()`.

---

# PART B: EMBEDDINGS & TEXT CHUNKING

Part A was about a service that maps text to text. Part B is about a representation that maps text to geometry. The shift is what makes retrieval possible: once meaning is a vector, "find relevant passages" becomes "find nearby vectors", and "split a document" becomes "choose the units you will embed".

> **Part B request-shape warning — read before the embedding examples.**
> With `google-genai` 3.6.1 on the `v1beta` endpoint, passing a bare `list[str]` as `contents=` makes the SDK send **one `Content` with several text parts**. The API returns **one embedding**, not one per string. This was reproduced with `gemini-embedding-2`: six input strings produced `len(result.embeddings) == 1` and a matrix of shape `(1, 768)`. Semantic search then returns only the first document, or the next loop fails with `IndexError`.
>
> From this point on, every example wraps each text explicitly with `types.Content(parts=[types.Part(text=t)])`, and checks that the number of returned embeddings matches the number of inputs. Treat this as an SDK/API request-shape trap observed with `gemini-embedding-2`; the fix belongs in your request code, not in the model.

## 14. What Are Embeddings?

An **embedding** is a list of numbers (a **vector**) that represents the *meaning* of a piece of text. Gemini's embedding models map text, images, video, audio, and documents into a high-dimensional space where **similar meanings are close together**.

The numbers are not designed to be read by humans. Each dimension is a learned feature, and no single coordinate has a clean label. What matters is relative position: texts used in similar contexts get similar vectors. This is learned from large corpora, usually with a contrastive objective that pulls paraphrases together and pushes unrelated text apart.

```text
"How do I reset my password?"      → [0.021, -0.113, 0.045, ... 3072 numbers]
"I forgot my login credentials"    → [0.019, -0.107, 0.051, ...]   ← close!
"Best pizza in Rome"               → [-0.300, 0.220, -0.010, ...]  ← far away
```

The example is illustrative, not literal; real vectors have hundreds or thousands of dimensions and the individual numbers are meaningless. The useful property is that the distance between vectors corresponds to semantic similarity well enough for retrieval.

**Why it's powerful:** keyword search misses "forgot credentials" when you search "reset password". Embedding search matches by *meaning*.

Keyword search is still valuable for exact names, IDs, and rare terms. Production systems often combine both (hybrid search); embeddings are not a replacement for lexical matching in every case.

Key facts:

| Fact | Consequence |
|---|---|
| Every embedding model has a fixed or configurable dimension | Store the dimension with the index |
| Embeddings from different models are NOT comparable | Never mix them |
| The same model must embed documents and queries | Otherwise scores are meaningless |
| Embedding models have input token limits | Chunk oversized documents first |
| Gemini Embedding 2 is multimodal | Text, image, video, audio, PDF in one space |
| `gemini-embedding-001` is text-only | Supports explicit `task_type` values |
| Embedding is cheaper than generation | You can embed large corpora affordably |

Two consequences follow. First, the model name and dimension are part of your index schema; store them with the vectors. Second, changing the embedding model means re-embedding the entire corpus. That is expensive, so treat the choice as a migration, not a configuration tweak.

Embeddings also have limits. They compress meaning, so they can blur distinctions ("not recommended" vs. "recommended"), and they may underperform on jargon, product codes, or languages underrepresented in training. Evaluate on your own data.

---

## 15. Similarity Metrics From Scratch

"Similar" needs a definition. A vector has a length (magnitude) and a direction. Cosine similarity compares direction only; dot product combines direction and length; Euclidean distance compares absolute position. For text embeddings, direction is usually the signal you want, which is why cosine is the default.

### 15.1 Cosine similarity

Measures the angle between vectors: 1 = same direction, 0 = unrelated, −1 = opposite.

```text
cos(a, b) = (a · b) / (‖a‖ · ‖b‖)
```

```python
import numpy as np

def cosine_similarity(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        raise ValueError("Cannot compute cosine similarity for a zero vector")
    return float(np.dot(a, b) / denom)

print(cosine_similarity([1, 2, 3], [2, 4, 6]))      # 1.0   (same direction)
print(cosine_similarity([1, 0], [0, 1]))            # 0.0   (orthogonal)
print(cosine_similarity([1, 0], [-1, 0]))           # -1.0  (opposite)
```

The first example returns 1.0 because the second vector is a scaled copy of the first; the angle is zero. The second returns 0 because the vectors are perpendicular. The third returns −1 because they point in opposite directions. These three cases are worth memorizing because they tell you how to interpret every score in between.

A zero vector has no direction, so the formula divides by zero. Real embeddings are not zero, but guard against it in user-supplied data.

### 15.2 Dot product & Euclidean distance

```python
def dot(a, b) -> float:
    return float(np.dot(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


def euclidean(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
```

| Metric | Range | Higher means | Notes |
|---|---|---|---|
| Cosine similarity | −1…1 | more similar | Ignores magnitude. Default for text. |
| Dot product | −∞…∞ | more similar | Equals cosine if vectors are normalized (unit length). |
| Euclidean (L2) distance | 0…∞ | **less** similar | Smaller = closer. |

> Gemini Embedding 2 returns normalized vectors at the default 3072 dimensions and auto-normalizes truncated dimensions such as 768/1536. With `gemini-embedding-001`, non-3072 dimensions need manual normalization if you want dot product to equal cosine.

Choose the metric that matches how the model was trained. For Gemini embeddings, cosine is a safe default. Do not mix metrics between indexing and querying; the ranking will be inconsistent.

### 15.3 Normalization

```python
def normalize(v):
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")
    return v / norm
```

`normalize` divides by the L2 norm. Normalizing twice is harmless because the norm of a unit vector is 1. Normalize once at write time and once at query time if the model does not already return unit vectors.

### 15.4 Batch similarity with matrices (fast)

```python
def cosine_matrix(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """query_vec: (d,)  doc_matrix: (n, d)  →  scores: (n,)"""
    q = normalize(query_vec)
    D = doc_matrix / np.linalg.norm(doc_matrix, axis=1, keepdims=True)
    return D @ q
```

This single matrix multiply is essentially what brute-force vector search does.

The matrix version is the same formula, vectorized. `D @ q` computes the dot product of every document vector with the query in one call. Normalizing rows with `axis=1, keepdims=True` keeps the shape `(n, 1)` so broadcasting works. This is O(n·d) work; for a few thousand documents it is instantaneous, and for millions you need an index (Phase 3).

---

## 16. Generating Embeddings with Gemini

Gemini provides two relevant embedding models:

| Model | Inputs | Task control | Input limit | Dimensions |
|---|---|---|---|---|
| `gemini-embedding-2` | Text, image, video, audio, PDF | Prompt prefixes | 8,192 tokens | 128–3072; recommended 768/1536/3072 |
| `gemini-embedding-001` | Text only | `task_type` config | 2,048 tokens | 128–3072; recommended 768/1536/3072 |

`gemini-embedding-2` is the latest model and the default choice in this phase. `gemini-embedding-001` remains useful for text-only pipelines that want explicit task types. Never compare vectors from the two models.

### 16.1 Basic embedding call

```python
# embed_demo.py
import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(http_options={"api_version": "v1beta"})
EMBED_MODEL = os.environ["EMBEDDING_MODEL"]     # gemini-embedding-2

result = client.models.embed_content(
    model=EMBED_MODEL,
    contents=[types.Content(parts=[types.Part(text="What is the meaning of life?")])],
)
assert len(result.embeddings) == 1

vec = np.array(result.embeddings[0].values, dtype=np.float32)
print("dimension:", len(vec))
print("first five:", vec[:5])
```

`result.embeddings` is a list in input order. Each item exposes `.values`, a list of floats. Convert to NumPy once and keep the order stable: if chunk `i` produced vector row `i`, that invariant is what makes search results correct. Notice that even one string is wrapped in a one-element list of `types.Content`; the request shape stays the same for one input and a batch.

### 16.2 Batching

```python
texts = ["cat", "dog", "tax law", "kitten"]

result = client.models.embed_content(
    model=EMBED_MODEL,
    contents=[types.Content(parts=[types.Part(text=t)]) for t in texts],
)
assert len(result.embeddings) == len(texts)

vectors = np.array([e.values for e in result.embeddings], dtype=np.float32)
print(vectors.shape)                        # (4, 3072) with default dimensions
```

Batching reduces HTTP overhead and is the difference between a slow ingest and a fast one. Providers cap the number of inputs and the tokens per input, so batch size is a tunable limit, not a magic constant. Keep a stable order when you flatten batches, or metadata and vectors will drift apart. The list comprehension is essential: `contents=texts` would collapse the batch into one embedding.

### 16.3 Task prefixes with `gemini-embedding-2`

For text-only retrieval, Google strongly recommends adding task instructions as prefixes. There is no `task_type` parameter on this model; you format the text itself.

```python
def prepare_query(query: str, task: str = "search result") -> str:
    return f"task: {task} | query: {query}"


def prepare_document(content: str, title: str | None = None) -> str:
    if title is None:
        title = "none"
    return f"title: {title} | text: {content}"
```

Common asymmetric formats:

| Use case | Query | Document |
|---|---|---|
| Search | `task: search result | query: ...` | `title: {title} | text: ...` |
| Question answering | `task: question answering | query: ...` | `title: {title} | text: ...` |
| Fact checking | `task: fact checking | query: ...` | `title: {title} | text: ...` |
| Code retrieval | `task: code retrieval | query: ...` | `title: {title} | text: ...` |

Symmetric formats use the same prefix for both sides:

| Use case | Format |
|---|---|
| Classification | `task: classification | query: ...` |
| Clustering | `task: clustering | query: ...` |
| Semantic similarity | `task: sentence similarity | query: ...` |

Use the task consistently. If documents are embedded with `task: search result | query: ...` style inputs, the query must use the matching query prefix. Using the wrong prefix does not crash; it quietly degrades retrieval.

For multimodal inputs, Google generally does **not** recommend prefixing the text portion, because it can hurt some cross-modal tasks. Prefixes are primarily for text-only embedding jobs.

### 16.4 Controlled dimensions

```python
from google.genai import types

result = client.models.embed_content(
    model=EMBED_MODEL,
    contents=[types.Content(parts=[types.Part(text="What is the meaning of life?")])],
    config=types.EmbedContentConfig(output_dimensionality=768),
)
assert len(result.embeddings) == 1

v = np.array(result.embeddings[0].values, dtype=np.float32)
print(len(v))       # 768
```

Smaller vectors save storage and speed up search, but they lose some separability. Store the dimension alongside the index; querying a 768-dimensional index with 3072-dimensional vectors is a shape error, and mixing dimensions is a correctness bug.

`gemini-embedding-2` auto-normalizes 768/1536 dimensions. If you use `gemini-embedding-001` with non-default dimensions, normalize manually:

```python
v = normalize(result.embeddings[0].values)   # helper from §15.3
```

### 16.5 `gemini-embedding-001` and `task_type`

```python
from google.genai import types

queries = ["How do I reset my password?"]
docs = ["To reset your password, click 'Forgot password' on the login page."]

q_res = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[types.Content(parts=[types.Part(text=prepare_query(q))]) for q in queries],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
)

d_res = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[types.Content(parts=[types.Part(text=t)]) for t in docs],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
)

assert len(q_res.embeddings) == len(queries)
assert len(d_res.embeddings) == len(docs)

q_vec = np.array(q_res.embeddings[0].values, dtype=np.float32)
d_vec = np.array(d_res.embeddings[0].values, dtype=np.float32)
print("similarity:", cosine_similarity(q_vec, d_vec))
```

Supported `task_type` values for `gemini-embedding-001` include `SEMANTIC_SIMILARITY`, `CLASSIFICATION`, `CLUSTERING`, `RETRIEVAL_DOCUMENT`, `RETRIEVAL_QUERY`, `CODE_RETRIEVAL_QUERY`, `QUESTION_ANSWERING`, and `FACT_VERIFICATION`. Use `RETRIEVAL_QUERY` for questions and `RETRIEVAL_DOCUMENT` for the passages they should match.

### 16.6 Robust batch embedder for `gemini-embedding-2`

```python
import time

def embed_texts(texts: list[str], *, batch_size: int = 64, task: str = "search result") -> np.ndarray:
    """Embed query-style text with gemini-embedding-2 task prefixes."""
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        prepared = [prepare_query(t, task=task) for t in batch]
        for attempt in range(5):
            try:
                # Wrap every text in its own Content: a bare list[str] would
                # collapse into one embedding.
                result = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=[
                        types.Content(parts=[types.Part(text=t)]) for t in prepared
                    ],
                    config=types.EmbedContentConfig(output_dimensionality=768),
                )
                all_vecs.extend(e.values for e in result.embeddings)
                break
            except genai_errors.APIError as e:
                retryable = e.code == 429 or (e.code or 0) >= 500
                if not retryable or attempt == 4:
                    raise
                time.sleep(min(30, 2 ** attempt))
        else:
            raise RuntimeError("Embedding failed after retries")
    if len(all_vecs) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(all_vecs)}")
    return np.array(all_vecs, dtype=np.float32)
```

This helper uses query prefixes. For documents, use `prepare_document` and a separate `embed_documents` helper; do not mix the two formats. Empty strings cause poor or invalid results, so filter them out before calling. Oversized documents must be chunked first.

For very large, latency-insensitive jobs, investigate the Gemini Batch API for embeddings. It offers higher throughput at a lower price, but it is an operational optimization, not a different mental model.

### 16.7 Experiment: see meaning in numbers

```python
words = ["king", "queen", "apple", "banana", "car", "automobile"]
V = embed_texts(words, task="sentence similarity")

for i, w in enumerate(words):
    scores = cosine_matrix(V[i], V)
    ranked = sorted(zip(words, scores), key=lambda x: -x[1])
    print(w, "→", [(n, round(float(s), 2)) for n, s in ranked[1:3]])
```

Expect `car ↔ automobile` and `apple ↔ banana` to rank highly: meaning, not spelling.

Expect semantic neighbors, not a perfect thesaurus. `car` and `automobile` should be close; `apple` and `banana` are both fruit, so they may be closer than `apple` and `car` without being synonyms. `king` and `queen` may or may not be each other's nearest neighbors depending on the model and corpus. Treat these results as a sanity check, not a proof of understanding.

---

## 17. Semantic Search From Scratch

Pure NumPy: no vector DB yet. This is the conceptual core of Phase 3.

The pipeline has four steps: embed the documents once, embed the query at search time, score every document against the query, and return the top k. That is all semantic search is at this stage. Everything a vector database adds later is an optimization or an operational feature: approximate indexes, persistence, filtering, and concurrency.

```python
# semantic_search.py
import numpy as np

documents = [
    "To reset your password, click 'Forgot password' on the login page.",
    "Our office is open Monday to Friday, 9am to 5pm.",
    "You can upgrade your subscription from the billing settings.",
    "Refunds are available within 30 days of purchase.",
    "Contact support at support@example.com for technical problems.",
]

titles = ["Login help", "Office hours", "Billing", "Refunds", "Support"]

# Documents use the document prefix; queries use the query prefix.
doc_prepared = [prepare_document(d, t) for d, t in zip(documents, titles)]
result = client.models.embed_content(
    model=EMBED_MODEL,
    contents=[
        types.Content(parts=[types.Part(text=doc)]) for doc in doc_prepared
    ],
    config=types.EmbedContentConfig(output_dimensionality=768),
)
doc_vectors = np.array([e.values for e in result.embeddings], dtype=np.float32)
assert doc_vectors.shape == (len(documents), 768), f"Unexpected shape: {doc_vectors.shape}"


def search(query: str, k: int = 3):
    q_vec = embed_texts([query])[0]
    scores = cosine_matrix(q_vec, doc_vectors)
    top = np.argsort(-scores)[:k]                           # highest first
    return [(documents[i], float(scores[i])) for i in top]


for q in ["I can't log in", "money back", "when are you open?"]:
    print(f"\nQ: {q}")
    for text, score in search(q):
        print(f"  {score:.3f}  {text}")
```

`doc_vectors` has shape `(5, 768)`. If you pass `doc_prepared` directly as `contents=`, the SDK collapses it into one `Content` and you get shape `(1, 768)`; the `assert` above catches that before search silently returns only the first document. `search` embeds the query into a `(768,)` vector, computes one score per document, and sorts descending. `np.argsort(-scores)` is a compact way to get indices from highest to lowest; the negative sign turns ascending argsort into descending order. `[:k]` then takes the best k.

Notice the limitations. Search always returns k results, even if every score is low. There is no threshold, no metadata filter, and no notion of "no answer". The documents are short, so each embedding is focused; with long documents, one vector would blur topics.

None of the queries share many words with the best match. Also try a query unrelated to every document and observe that scores are lower but **still produce a top-k**. Search always returns *something*, so you'll need score thresholds later.

This is also your first evaluation opportunity. Write a few queries with known best documents and check whether the expected one appears in the top 3. That is the seed of the hit-rate metric in §20.

---

## 18. Text Chunking

Chunking is the highest-leverage decision in a retrieval pipeline. The embedding model, the vector database, and the prompt all matter, but if the chunks are wrong, no amount of later sophistication will recover the missing context. A chunk is the unit you retrieve, cite, and send to the model; design it around the questions users will ask.

### 18.1 Why chunk?

1. **Embedding models have input limits.** `gemini-embedding-2` accepts 8,192 tokens; `gemini-embedding-001` accepts 2,048.
2. **One vector per document blurs meaning.** A 50-page PDF about 20 topics yields one "average" vector that matches nothing well. Small, focused chunks → precise matches.
3. **Gemini context is limited and costly.** You want to send the 3–5 most relevant paragraphs, not the whole manual.
4. **Citations:** chunks let you tell users exactly where an answer came from.

The common thread is that a chunk should be a coherent answer unit. If a user asks "what is the refund window?", the ideal chunk contains the policy sentence and enough surrounding context to interpret it. If the chunk is a random 800-character slice, the answer may be split across two chunks and neither one is sufficient.

### 18.2 The core trade-off

| Chunks too small | Chunks too big |
|---|---|
| Lose context ("It was approved" - what was?) | Mixed topics dilute the embedding |
| Many chunks → more storage/cost | Retrieval returns lots of irrelevant text |
| Answers fragmented across chunks | Wastes context window |

Common starting point: **200–500 tokens per chunk (~800–2000 characters), 10–20% overlap.** Then *measure* and tune (§20).

Overlap is insurance against bad boundaries. It costs storage and duplicates text in the index, so it is not free. Start with 10–20% and increase it when you see answers that reference a missing antecedent. Decrease it when duplicate results crowd out diverse chunks.

### 18.3 Strategy 1: Fixed-size character chunks with overlap

```python
def chunk_fixed(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]
```

Simple, but it can cut mid-sentence or mid-word.

`start += chunk_size - overlap` is the whole trick. Each chunk advances by the chunk size minus the overlap, so the last `overlap` characters of one chunk reappear at the start of the next. The function validates `overlap < chunk_size` because otherwise the loop would never advance. `.strip()` removes boundary whitespace; filtering empty chunks handles the tail. The weakness is that the cut points are arbitrary, so sentences and words can be split.

**Why overlap?** So a sentence cut at a boundary still appears whole in at least one chunk.

### 18.4 Strategy 2: Token-based chunks using Gemini's counter

Match the limits that matter (tokens, not characters):

```python
def chunk_by_gemini_tokens(text: str, max_tokens: int = 300, overlap: int = 40) -> list[str]:
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    # First split into character pieces, then trim each to a Gemini token budget.
    rough = chunk_fixed(text, chunk_size=max_tokens * 4, overlap=overlap * 4)
    chunks = []
    for piece in rough:
        n = count_text_tokens(piece)
        if n <= max_tokens:
            chunks.append(piece)
        else:
            # Rare fallback: shrink by characters until it fits.
            limit = len(piece)
            while count_text_tokens(piece[:limit]) > max_tokens and limit > 1:
                limit -= max(1, limit // 20)
            chunks.append(piece[:limit].strip())
    return [c for c in chunks if c]
```

This calls `count_text_tokens` (from §2.3) so the budget matches Gemini's tokenizer. It is more accurate than a character heuristic but makes extra API calls, so use it when precision matters, not in every tight loop. The boundaries are still not semantic; token chunking matches the model's limit, not the document's meaning.

### 18.5 Strategy 3: Recursive splitting (respect natural boundaries)

Try to split on paragraphs first, then lines, sentences, words, only falling back to smaller separators when needed. This is what popular frameworks do; here it is from scratch:

```python
def chunk_recursive(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", ""),
) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    def split(text: str, seps: tuple[str, ...]) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        sep, rest = seps[0], seps[1:]
        parts = text.split(sep) if sep else list(text)
        pieces, current = [], ""
        for part in parts:
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                if len(part) > chunk_size and rest:
                    pieces.extend(split(part, rest))     # part itself too large → go finer
                    current = ""
                else:
                    current = part
        if current:
            pieces.append(current)
        return pieces

    base = [p.strip() for p in split(text, separators) if p.strip()]

    # add overlap by prefixing each chunk with the tail of the previous one
    if overlap <= 0 or len(base) < 2:
        return base
    out = [base[0]]
    for prev, cur in zip(base, base[1:]):
        tail = prev[-overlap:]
        out.append((tail + " " + cur).strip())
    return out
```

Read the recursion from the top. If the text already fits, return it. Otherwise split on the coarsest separator. If a part fits in the current buffer, append it; if it does not, flush the buffer and start a new piece. If a single part is still too large, recurse with the next finer separator. The final `""` separator splits into characters, which guarantees termination.

The overlap step is a post-processing pass, not part of the recursion. It prefixes each chunk with the tail of the previous chunk, which restores some cross-boundary context. Note that this can make a chunk slightly larger than `chunk_size`, and it duplicates the boundary text in both chunks by design.

### 18.6 Strategy 4: Structure-aware chunking

Use the document's own structure: Markdown headings, HTML sections, PDF pages, code functions, FAQ question/answer pairs, legal clauses.

```python
import re

def chunk_markdown_by_heading(md: str) -> list[dict]:
    sections = re.split(r"(?m)^(#{1,3} .+)$", md)
    chunks, current_title = [], "Intro"
    for part in sections:
        if re.match(r"^#{1,3} ", part):
            current_title = part.lstrip("# ").strip()
        elif part.strip():
            chunks.append({"title": current_title, "text": part.strip()})
    return chunks
```

When a heading carries meaning, **prepend it to the chunk text** (e.g., `"Refund Policy: ..."`) to improve retrieval. This pairs naturally with Gemini Embedding 2's `title: ... | text: ...` document format.

`re.split` with a capturing group returns alternating text and headings, which is why the loop checks whether a part starts with `#`. The heading becomes metadata and can be prepended to the chunk text. This is often better than fixed-size chunking for documentation, because a section is already a meaningful unit.

### 18.7 Strategy 5 (awareness): Semantic & advanced chunking

- **Semantic chunking:** split where embedding similarity between adjacent sentences drops.
- **Parent-child / small-to-big:** embed small chunks for precision, but return the larger parent section to Gemini.
- **Contextual chunking:** prepend an LLM-generated summary of where the chunk sits in the document.

Learn the basics first; reach for these only if evaluation shows you need them.

These techniques are useful when the simple strategies fail on your evaluation set. Semantic chunking needs an embedding call per sentence, parent-child needs two levels of storage, and contextual chunking needs an interaction per chunk. Each adds cost and complexity; do not start there.

### 18.8 Always attach metadata

```python
from dataclasses import dataclass, field

@dataclass
class Chunk:
    id: str
    text: str
    source: str                      # file name
    title: str = "none"
    page: int | None = None
    index: int = 0                   # position within the source
    metadata: dict = field(default_factory=dict)
```

Metadata powers filtering ("only search the HR handbook"), citations, and debugging.

The `id` should be deterministic and stable across re-ingestion. `source`, `title`, `page`, and `index` make citations possible and feed Gemini's document prefix. `metadata` is the place for filters such as department, product, language, or access level. Store the embedding model name, dimension, and task prefix in the index identity too.

---

## 19. Loading Documents (TXT, PDF)

Document loading is deceptively hard because a file format is not a text format. A PDF stores positioned glyphs, not paragraphs; a DOCX stores styles and runs; a scanned page stores an image. Extraction is always lossy, and the quality of the extracted text sets the ceiling for retrieval. Spend time here before tuning embeddings.

### 19.1 Plain text / Markdown

```python
from pathlib import Path
text = Path("data/handbook.txt").read_text(encoding="utf-8")
```

`read_text(encoding="utf-8")` is explicit for a reason. The default encoding depends on the operating system, and a mismatch produces mojibake or a `UnicodeDecodeError`. If a file is not UTF-8, detect its encoding deliberately; do not guess by trial and error.

### 19.2 PDF with `pypdf`

```python
from pypdf import PdfReader

def load_pdf(path: str) -> list[dict]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages

pages = load_pdf("data/sample.pdf")
print(len(pages), pages[0]["text"][:300])
```

`PdfReader` gives you page objects. `extract_text()` can return `None` or an empty string for pages that contain only images, so `or ""` prevents a crash. The `page` number is 1-based here, which is what users expect in a citation. Skip empty pages rather than embedding whitespace.

### 19.3 PDF pitfalls

| Problem | Symptom | Fix |
|---|---|---|
| Scanned PDF (images) | Empty text | OCR (e.g., Tesseract / cloud OCR) |
| Multi-column layouts | Scrambled reading order | Layout-aware parsers (e.g., `pdfplumber`, `pymupdf`) |
| Tables | Flattened garbage | Table extraction tools; convert to Markdown |
| Headers/footers on every page | Repeated noise in chunks | Strip repeating lines |
| Hyphenation/line breaks | `inter-\nnational` | Clean-up regex |
| Ligatures/odd encodings | Weird characters | Normalize with `unicodedata.normalize` |

Each row is a data-quality problem, not a model problem. A scanned PDF needs OCR before anything else; a multi-column PDF may need a layout-aware parser; tables may need a dedicated extractor. Headers and footers repeat on every page, so they become high-frequency noise in the index. Hyphenation and ligatures are cosmetic until they split a word the user searches for.

### 19.4 Cleaning text

```python
import re
import unicodedata

def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"-\n(\w)", r"\1", t)            # join hyphenated line breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()
```

`unicodedata.normalize("NFKC", t)` normalizes compatibility variants (for example, full-width characters), so equivalent forms become comparable. The hyphen regex joins a word broken across a line, but it also removes a real hyphen at a line break; that is usually the right trade-off for prose and the wrong one for code. The whitespace regexes collapse runs of spaces and excessive blank lines. Cleaning should be conservative: every transformation can destroy a distinction your users care about.

**Always print a few chunks and read them.** Eyeballing your data catches most RAG problems.

Read for meaning, not just for characters. A chunk that looks clean can still be a table flattened into nonsense or a header repeated ten times. If you would not want to read it as an answer, do not embed it.

### 19.5 Page-aware chunking pipeline

```python
import hashlib

def build_chunks(path: str, chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    chunks = []
    for p in load_pdf(path):
        title = Path(path).stem
        for j, piece in enumerate(chunk_recursive(clean_text(p["text"]), chunk_size, overlap)):
            cid = hashlib.md5(f"{path}|{p['page']}|{j}|{piece}".encode()).hexdigest()
            chunks.append(
                Chunk(
                    id=cid,
                    text=piece,
                    source=Path(path).name,
                    title=title,
                    page=p["page"],
                    index=j,
                    metadata={"embed_model": EMBED_MODEL, "dimension": 768},
                )
            )
    return chunks
```

Deterministic IDs (a hash) make re-ingestion **idempotent** (re-running doesn't create duplicates). This matters in Phase 3.

The pipeline is: load pages, clean each page, chunk recursively, attach page/title/source metadata, and compute a deterministic ID. Hashing `path|page|index|text` means the same input produces the same ID on every run, so re-ingestion can upsert instead of duplicating. If the text changes, the ID changes, which is exactly what you want: it is a new chunk.

Note that this function depends on `load_pdf`, `clean_text`, `chunk_recursive`, `Chunk`, and `EMBED_MODEL` from earlier sections. In a real module, import them explicitly rather than relying on notebook state.

---

## 20. Choosing Chunk Size & Overlap

There is no universal best value. **Measure.**

"Measure" means build a small retrieval evaluation before tuning. Chunk size affects two things at once: whether the right passage is retrievable, and how much irrelevant text you send to the model. A setting that maximizes hit rate can still be a bad choice if it triples the number of chunks and the context cost.

### 20.1 Build a tiny evaluation set

Create 10–20 questions whose answers you know and note *which passage* contains each:

```python
eval_set = [
    {"question": "How long do I have to request a refund?", "expected_snippet": "30 days"},
    {"question": "How do I recover my account?", "expected_snippet": "Forgot password"},
    # ...
]
```

The expected snippet is deliberately short and distinctive. Long snippets make the hit test brittle because a chunk may contain the answer in a slightly different form. Ten to twenty questions is enough to reveal large differences, not enough to detect small ones; treat the results as directional.

### 20.2 Hit-rate@k experiment

```python
def embed_documents_for_index(chunks: list[Chunk]) -> np.ndarray:
    prepared = [prepare_document(c.text, c.title) for c in chunks]
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[types.Content(parts=[types.Part(text=t)]) for t in prepared],
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    assert len(result.embeddings) == len(chunks)
    return np.array([e.values for e in result.embeddings], dtype=np.float32)


def hit_rate(chunks: list[Chunk], eval_set: list[dict], k: int = 3) -> float:
    vecs = embed_documents_for_index(chunks)
    hits = 0
    for item in eval_set:
        q = embed_texts([item["question"]])[0]
        top = np.argsort(-cosine_matrix(q, vecs))[:k]
        if any(item["expected_snippet"].lower() in chunks[i].text.lower() for i in top):
            hits += 1
    return hits / len(eval_set)


for size, ov in [(300, 30), (600, 80), (1000, 150), (1500, 200)]:
    chunks = [
        Chunk(id=str(i), text=t, source="doc", title="Handbook")
        for i, t in enumerate(chunk_recursive(full_text, size, ov))
    ]
    print(
        f"size={size:5} overlap={ov:4} chunks={len(chunks):4} "
        f"hit@3={hit_rate(chunks, eval_set):.2f}"
    )
```

`hit_rate` embeds every chunk on each call, which is fine for an experiment and wasteful for repeated runs. Cache the document vectors outside the function. The function counts a hit if any of the top-k chunks contains the expected snippet. That measures retrieval, not answer quality: a chunk can contain the snippet and still not answer the question well.

Read the whole line of output, not just the hit rate. A smaller chunk size often improves hit rate because each chunk is more focused, but it increases the number of chunks and the chance that an answer is split. A larger size may retrieve the right region but include more noise.

Pick the setting with a good hit rate *and* reasonable chunk count/cost.

### 20.3 Rules of thumb

| Content type | Suggested start |
|---|---|
| FAQ / short Q&A | One chunk per Q&A pair |
| Technical docs / manuals | 300–500 tokens, structure-aware |
| Legal / contracts | Clause-level, larger overlap |
| Chat logs / transcripts | By speaker turns or time windows |
| Source code | By function/class |
| Long narrative text | 500–800 tokens with 10–15% overlap |

These are starting points, not laws. A FAQ with one question per chunk is naturally structured; a legal contract may need clause-level chunks with larger overlap; source code should split on function boundaries. When in doubt, inspect examples from your own corpus and let the evaluation decide.

---

## 21. Mini Project B: In-Memory Semantic Search Engine

This project is the bridge between the hand-built primitives and Phase 3's vector database. You will build the full "ingest → chunk → embed → search" pipeline with plain Python and NumPy, then replace the storage layer with ChromaDB later.

**Objective:** Build the full "ingest → chunk → embed → search" pipeline in memory, preparing for Phase 3 where you replace the in-memory store with ChromaDB.

The architecture is deliberately simple: a loader produces pages, a chunker produces `Chunk` objects, an embedder produces a matrix, and a search function scores a query against that matrix. Persistence is two files: a NumPy array for vectors and JSON for metadata. That is enough to demonstrate the full pipeline without a server.

**Features**

- Load all `.txt`, `.md`, and `.pdf` files from `data/`
- Clean → chunk (recursive) with metadata
- Embed in batches with Gemini Embedding 2 prefixes
- Cache embeddings to disk (`embeddings_cache.npy` + `chunks.json`) so you don't pay twice
- CLI: `python search.py "your question" --k 5`
- Print score, source file, title, page, and a text preview

Each feature exists for a reason. Loading multiple formats forces you to handle extraction differences. Caching prevents paying to embed the same text twice. The CLI keeps the interface small enough to test. Printing the source and page turns a search result into a citation.

### Skeleton

```python
# search.py
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CACHE_VEC, CACHE_META = Path("embeddings_cache.npy"), Path("chunks.json")


def ingest(data_dir: str = "data") -> tuple[list[Chunk], np.ndarray]:
    chunks: list[Chunk] = []
    for path in sorted(Path(data_dir).glob("**/*")):
        if path.suffix.lower() == ".pdf":
            chunks += build_chunks(str(path))
        elif path.suffix.lower() in {".txt", ".md"}:
            text = clean_text(path.read_text(encoding="utf-8"))
            title = path.stem
            for j, piece in enumerate(chunk_recursive(text)):
                cid = hashlib.md5(f"{path}|{j}|{piece}".encode()).hexdigest()
                chunks.append(
                    Chunk(id=cid, text=piece, source=path.name, title=title, index=j)
                )

    vectors = embed_documents_for_index(chunks)
    np.save(CACHE_VEC, vectors)
    CACHE_META.write_text(
        json.dumps([c.__dict__ for c in chunks], ensure_ascii=False),
        encoding="utf-8",
    )
    return chunks, vectors


def load_cache() -> tuple[list[Chunk], np.ndarray]:
    meta = json.loads(CACHE_META.read_text(encoding="utf-8"))
    return [Chunk(**m) for m in meta], np.load(CACHE_VEC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--reindex", action="store_true")
    args = ap.parse_args()

    if args.reindex or not CACHE_VEC.exists():
        chunks, vectors = ingest()
        print(f"Indexed {len(chunks)} chunks.")
    else:
        chunks, vectors = load_cache()

    if args.query:
        q = embed_texts([args.query])[0]
        scores = cosine_matrix(q, vectors)
        for i in np.argsort(-scores)[:args.k]:
            c = chunks[i]
            page = f" page {c.page}" if c.page else ""
            print(f"\n[{scores[i]:.3f}] {c.source}{page} — {c.title}")
            print(c.text[:300] + ("..." if len(c.text) > 300 else ""))


if __name__ == "__main__":
    main()
```

How the pieces fit:

- `ingest` walks `data/`, dispatches by suffix, and builds chunks with stable IDs. It embeds all chunk texts with the **document** prefix and writes both vectors and metadata.
- `load_cache` reconstructs `Chunk` objects from JSON and loads the matrix. The order of `chunks` must match the order of rows in `vectors`; that is the invariant that makes `chunks[i]` correspond to `vectors[i]`.
- `main` parses the CLI, builds the index if needed, embeds the query with the **query** prefix, scores, and prints the top k.

The skeleton assumes the helpers from earlier sections (`Chunk`, `build_chunks`, `clean_text`, `chunk_recursive`, `embed_documents_for_index`, `embed_texts`, `cosine_matrix`, `prepare_document`) are imported or defined in the same file. In a real project, put those helpers in modules and import them explicitly.

### Stretch goals

- Add a similarity threshold ("no relevant results found").
- Add a final step that sends the top 3 chunks plus the question to Gemini using the grounded prompt from §12, and prints the answer with sources. (Congratulations: you've built RAG by hand.)
- Compare `gemini-embedding-2` and `gemini-embedding-001` on your eval set, remembering that they require different prefixes/config and produce incompatible spaces.
- Write unit tests for `chunk_fixed` and `chunk_recursive` (no overlap > size, no empty chunks, text coverage preserved).

The threshold is the most important stretch goal. Without it, every query returns something, and the model may answer from an irrelevant chunk. The hand-built RAG step is the payoff: retrieve top 3, build the grounded prompt from §12, call Gemini, and print citations. Once that works, you understand the core of Phases 3–6.

---

## 22. Common Mistakes

Most of these mistakes are violations of an invariant: the model is stateful only if you link or resend state, embeddings are model-specific, chunks are retrieval units, and model output is untrusted. Group them in your head by layer: configuration, context management, embeddings, data quality, and output validation.

| Mistake | Why it hurts | Fix |
|---|---|---|
| Hardcoding model names/keys | Breaks when models change; security | `.env` configuration |
| Ignoring an output cap | Silent truncated answers | Set and inspect `max_output_tokens` |
| Raising `temperature` on Gemini 4 | Setting is ignored; false sense of control | Use `thinking_level` |
| Dropping thought steps in stateless mode | Breaks conversation continuity | Append every `step.model_dump()` |
| Forgetting `store=False` in stateless mode | Service stores state unexpectedly | Pass it on every call |
| Resending whole docs every turn | Huge cost | Trim/summarize/retrieve |
| Mixing embedding models | Meaningless similarity scores | One model per index; store model name in metadata |
| Passing a bare `list[str]` to `embed_content` | SDK sends one `Content`, so you get **one** embedding | Wrap each text with `types.Content(parts=[types.Part(text=t)])`; assert counts match |
| Embedding queries with a different prefix than docs | Same | Match the task format exactly |
| Not normalizing `gemini-embedding-001` outputs | Poor ranking with dot product | Normalize manually or use cosine |
| Chunking without reading chunks | Garbage in, garbage out | Print and inspect |
| No overlap, no metadata | Lost context, no citations | Add both |
| Trusting model JSON blindly | Crashes in production | Validate with Pydantic |
| Embedding empty strings | Poor or invalid results | Filter first |
| Re-embedding on every run | Wasted money | Cache by content hash |
| One giant prompt with untrusted text | Prompt injection | Delimiters + validation |

The meta-mistake is treating Gemini as a deterministic function. It is a probabilistic service with a context window, a price, and failure modes. Build the same defenses you would build around any external API: configuration, timeouts, retries, validation, logging, and tests.

---

## 23. Exercises

Do these in order. The interaction exercises build intuition for reasoning depth and structure; the token exercise makes cost concrete; the embedding exercises make geometry concrete; the chunking exercises connect data quality to retrieval. Write down your results; the numbers are more useful than a feeling of understanding.

**Gemini interactions**

1. Run the same prompt at `thinking_level` `low`, `medium`, and `high` five times each. Document differences in quality, latency, and `usage.total_thought_tokens`.
2. Build a function `classify(text) -> Literal["billing","technical","other"]` using few-shot `model_output` steps; test on 20 handwritten examples and report accuracy.
3. Create an extraction pipeline from messy text (emails) to a validated Pydantic model, with one automatic retry on validation failure.
4. Set `max_output_tokens` low enough to truncate a long answer, then detect the truncation by inspecting output length and usage.
5. Compute the cost of a 10-turn conversation with and without history trimming. Do it once stateless and once with `previous_interaction_id`.

For exercise 2, keep the test set fixed across prompt variants; otherwise you are measuring the test set, not the classifier. For exercise 3, log the first validation error and confirm the retry actually changes the output.

**Tokens**

6. Compare token counts of the same sentence in English and your native language using `client.models.count_tokens`. Explain the differences.

The point of exercise 6 is not the exact ratio. It is to see that tokenization is language-dependent and that cost estimates built only on English will be wrong for your users.

**Embeddings**

7. Implement cosine similarity, dot product, and Euclidean distance yourself; verify that dot product equals cosine for normalized Gemini vectors.
8. Embed 30 sentences across 3 topics using `task: sentence similarity | query: ...`; reduce to 2-D with PCA (`sklearn.decomposition.PCA`) and plot with matplotlib. Do the topics cluster?
9. Find a pair of sentences with high lexical overlap but different meaning, and a pair with low overlap but same meaning; show the scores.
10. Compare `gemini-embedding-2` and `gemini-embedding-001` on the same 10 queries. Record dimension, input limit, setup effort, and hit@3.

For exercise 8, label the points by topic and look for overlap. If the clusters are mostly clean, the embedding captures the distinction; if not, try a different task prefix before blaming the visualization. For exercise 9, the pair with high lexical overlap but different meaning is the clearest demonstration that embeddings are not keyword matching.

**Chunking**

11. Implement the four chunkers on the same PDF; compare number of chunks, average size, and hit@3 on your evaluation set.
12. Write a function that detects and removes repeating header/footer lines across PDF pages.

For exercise 11, compare hit@3 and average chunk size together. A chunker that wins on hit rate but produces three times as many chunks may not be the practical winner.

**Capstone:** Finish Mini Project B including the "hand-made RAG" stretch goal.

---

## 24. Phase 2 Checklist & Interview Questions

The checklist is a self-assessment, not a reading list. Check a box only if you can do the thing without notes. If you cannot, return to the section and do the corresponding exercise; re-reading alone will not close the gap.

### You're ready for Phase 3 if you can…

- [ ] Explain tokens, context windows, and why they affect cost/quality
- [ ] Count tokens with `client.models.count_tokens` and read `interaction.usage`
- [ ] Call Gemini with the official `google-genai` SDK and read `status`, `steps`, and usage fields
- [ ] Explain server-side state (`previous_interaction_id`) vs. stateless mode (`store=False`)
- [ ] Set `max_output_tokens` and an appropriate `thinking_level`
- [ ] Write clear system instructions with format rules and few-shot steps
- [ ] Get validated structured output with `response_format` + Pydantic
- [ ] Stream responses and handle `APIError` correctly
- [ ] Trim or summarize conversation history under a token budget
- [ ] Explain hallucination and how grounding reduces it
- [ ] Explain what an embedding is and compute cosine similarity by hand
- [ ] Generate embeddings with `gemini-embedding-2` using correct task prefixes and one `types.Content` per input
- [ ] Explain when `gemini-embedding-001` and `task_type` are useful
- [ ] Implement semantic search with NumPy only
- [ ] Implement ≥3 chunking strategies and justify overlap
- [ ] Load PDFs, clean text, and attach metadata to chunks
- [ ] Evaluate chunk settings with a small test set

The interview questions are deliberately open-ended. Practice answering each in 60–90 seconds, with one concrete example from your projects. An answer that names a trade-off is stronger than a definition.

### Interview-style questions

1. Why does a chatbot need `previous_interaction_id` or a resendable `steps` list?
2. What happens when the context window is exceeded? How do you prevent it?
3. When would you choose `thinking_level=low` vs. `high` or `xhigh`?
4. Why chunk documents instead of embedding them whole?
5. What are the downsides of too-small and too-large chunks?
6. Why must queries and documents use the same embedding model and task format?
7. Cosine similarity vs. dot product vs. Euclidean distance?
8. How would you reduce hallucinations in a Q&A bot?
9. How do you get reliable JSON from Gemini?
10. What is prompt injection, and how do you mitigate it?
11. How would you choose between `gemini-embedding-2` and `gemini-embedding-001`?
12. How would you evaluate whether your chunking is good?

If you can answer 9 of 12 confidently, you are ready for Phase 3. The remaining three are good candidates for a short written note.

### Further reading

- [Gemini API documentation](https://aistudio.google.com/docs)
- [Getting started](https://aistudio.google.com/docs/get-started)
- [Interactions API](https://aistudio.google.com/docs/interactions-overview)
- [Text generation](https://aistudio.google.com/docs/text-generation)
- [Streaming interactions](https://aistudio.google.com/docs/streaming)
- [Understand and count tokens](https://aistudio.google.com/docs/tokens)
- [Structured outputs](https://aistudio.google.com/docs/structured-output)
- [Embeddings](https://aistudio.google.com/docs/embeddings)
- [Thinking guide](https://aistudio.google.com/docs/thinking)
- [Models](https://aistudio.google.com/docs/models)
- [Troubleshooting](https://aistudio.google.com/docs/troubleshooting)
- [API errors](https://aistudio.google.com/docs/api-errors)
- "Lost in the Middle: How Language Models Use Long Contexts" (research paper)
- MTEB leaderboard (Hugging Face) for general embedding-model background

Read the primary Gemini docs for the exact SDK shape, then skim papers for ideas, not proofs. The MTEB leaderboard is useful background, but your own evaluation set is the only leaderboard that matters for your data.

---

**Previous:** [Phase 1](./phase-1-prerequisites-and-foundations.md) · **Next:** [Phase 3 — Vector Databases (Hands-On)](./phase-3-vector-databases.md)
