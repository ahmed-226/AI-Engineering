# Phase 6: Production & Beyond

## Table of Contents

**Part A: Orchestration & Agents**
1. [Learning Objectives](#1-learning-objectives)
2. [From Chains to Agents: When Do You Need Them?](#2-from-chains-to-agents-when-do-you-need-them)
3. [LangGraph Core Concepts](#3-langgraph-core-concepts)
4. [Your First Graph](#4-your-first-graph)
5. [Building an Agentic RAG Graph (Retrieve ➔ Grade ➔ Rewrite ➔ Answer)](#5-building-an-agentic-rag-graph)
6. [Tools and Tool-Calling Agents](#6-tools-and-tool-calling-agents)
7. [Memory and Persistence (Checkpointers)](#7-memory-and-persistence-checkpointers)
8. [Human-in-the-Loop](#8-human-in-the-loop)
9. [Agent Safety and Reliability](#9-agent-safety-and-reliability)

**Part B: Deployment**

10. [Production Architecture Overview](#10-production-architecture-overview)
11. [Project Structure](#11-project-structure)
12. [Configuration with pydantic-settings](#12-configuration-with-pydantic-settings)
13. [Building the FastAPI Backend](#13-building-the-fastapi-backend)
14. [Streaming Responses (SSE)](#14-streaming-responses-sse)
15. [Authentication, Rate Limiting, CORS](#15-authentication-rate-limiting-cors)
16. [Testing the API](#16-testing-the-api)
17. [Containerizing with Docker](#17-containerizing-with-docker)
18. [Docker Compose](#18-docker-compose)
19. [Production Hardening Checklist](#19-production-hardening-checklist)
20. [Deployment Options](#20-deployment-options)
21. [Capstone Project](#21-capstone-project)
22. [Junior Interview Questions](#22-junior-interview-questions)
23. [Self-Check Checklist and What's Next](#23-self-check-checklist-and-whats-next)

---

# Part A: Orchestration & Agents

## 1. Learning Objectives

By the end of this phase you will be able to:

The objectives split into two halves. The first five are about *orchestration*: you move from a fixed chain to a graph that can branch, loop, remember, and pause for a human. The last four are about *shipping*: you wrap that graph in an HTTP service, secure and test it, package it into a container, and apply the production checklist. Both halves matter, but they train different instincts. Orchestration is about controlling non-determinism; deployment is about controlling everything around the model — inputs, failures, costs, and the environment it runs in.

- Decide when a simple chain is enough and when a stateful agent is justified.
- Model a multi-step workflow in **LangGraph** using state, nodes, edges, and conditional routing.
- Build an **agentic RAG** loop that grades retrieval and rewrites queries.
- Define tools and let an LLM call them safely.
- Persist conversation state with checkpointers and add human approval steps.
- Wrap your RAG app in a **FastAPI** backend with validation, streaming, auth, and tests.
- Package it with **Docker** and **Docker Compose** so anyone can run it with one command.
- Apply a production-hardening checklist (logging, timeouts, cost control, security).

### What "production" means in this phase

Production does not mean "a bigger server". It means the system behaves predictably for people you will never meet, at hours you are not awake, with inputs you did not anticipate. Concretely, that adds four responsibilities that a notebook never had:

- **Bounded behaviour.** Every loop has a cap, every external call has a timeout, and every request has a maximum input size. A demo can hang; a service cannot.
- **Observability.** You can reconstruct what happened for one specific request — the prompt, the retrieved chunks, the token count, the latency — from logs and traces alone.
- **Failure handling.** When Gemini returns a 429 or the vector store is briefly unavailable, the caller gets a clean error, not a stack trace, and the rest of the service keeps running.
- **Reproducibility.** The same image, configuration, and data produce the same service on a laptop and in the cloud. That is what Docker buys you.

Notice that none of these are about making the model smarter. A production system can give worse answers than a carefully tuned notebook and still be better engineering, because it fails visibly, recovers gracefully, and can be improved without a rewrite. That is the standard this phase holds you to.

---

### How to study this phase

Build Part A before Part B, and resist deploying until the graph is trustworthy. A well-containerised service that runs a broken graph is still a broken service, just one with a nicer URL.

- **Keep a printed message trace beside you.** For every graph you build, print the full state after each node at least once. The tool-call/tool-result protocol and the rewrite loop are much easier to understand as a sequence of concrete dictionaries than as a diagram.
- **Make every loop finite before you make it clever.** Add the counter or `recursion_limit` on the first run, not after you have already hit a runaway loop and watched the token bill climb.
- **Test the API with a fake chain.** Real LLM calls are slow, costly, and non-deterministic — three properties unit tests should never have. Swap in a fake, as §16 shows, and keep real calls for scheduled evaluation.
- **Read the Dockerfile line by line.** It is short, and every instruction is there for a reason. If you cannot explain a line, you cannot debug a build failure.
- **Ship the smallest thing that works.** One VM and Compose is a legitimate production deployment for a junior portfolio. Kubernetes can wait until the system has real users.

## 2. From Chains to Agents: When Do You Need Them?

This is the most important design decision in the phase, and it comes before any code. The three designs below differ in *who chooses the next step*. In a chain, you do — at authoring time. In a workflow graph, you still do, but you can encode branches and loops. In an agent, the model does, at runtime. Every later cost — testing complexity, latency, unpredictability — follows from that one sentence.

| | **Chain (LCEL)** | **Workflow graph** | **Agent** |
|---|---|---|---|
| Control flow | Fixed, linear | Fixed structure with branches/loops *you* define | LLM decides next step |
| Predictability | High | High–medium | Lower |
| Cost / latency | Low | Medium | Higher (variable number of LLM calls) |
| Good for | Q&A over docs | Retry/rewrite loops, approval flows | Open-ended tasks with many tools |

Read the columns as a cost ladder rather than a set of alternatives. Moving right buys flexibility and pays for it in all three rows below the first: you lose predictability, spend more tokens, and make testing harder because the path taken is no longer fixed. A `Literal` return type in a conditional edge is checkable at authoring time; an LLM deciding to call a tool is not.

That is why the middle column is where most real systems live. "Agentic RAG" in §5 sounds autonomous, but it is a fixed graph with one LLM-driven judgement (is this retrieval good enough?) and a bounded loop (at most two rewrites). You can draw every path it might take on a napkin. That property — being able to enumerate the paths — is what makes a system testable and a plausible candidate for production.

**Engineering rule of thumb:** use the *least autonomous* design that solves the problem. Most production "agents" are really **workflow graphs with a couple of LLM-driven decisions**, because they're easier to test, cheaper, and more reliable. Reach for full autonomy only when the steps can't be known in advance.

A practical way to apply the rule is to ask what would break if you removed the model from the decision. If the path is always the same regardless of the answer, you want a chain. If the path depends on a *checkable* property — a score, a flag, a count — you want a graph. Only if the path depends on a judgement that cannot be expressed as a simple predicate do you need the model to decide. Each step up should be justified by a concrete case the simpler design could not handle, not by the appeal of the word "agent".

---

## 3. LangGraph Core Concepts

LangGraph models an application as a **graph over shared state**.

Start with the word *shared*. In the LCEL chains from Phase 5, data flowed through a pipeline and each stage produced the input to the next; nothing persisted except what the caller held. Here, every node reads from and writes to one state object that lives for the duration of the run. That change is small on paper and large in practice: it is what allows a node to make a decision based on what an earlier node found, and what allows the whole run to be saved and resumed later.

| Concept | Meaning |
|---|---|
| **State** | A typed dict/Pydantic model passed through the graph; the "memory" of one run |
| **Node** | A Python function: takes state, returns a *partial update* to state |
| **Edge** | A fixed transition from one node to the next |
| **Conditional edge** | A function that inspects state and returns the name of the next node |
| **START / END** | Special entry and exit points |
| **Reducer** | Rule for merging updates into a state key (e.g. append messages instead of overwrite) |
| **Checkpointer** | Saves state after each step: enables memory, resumption, human-in-the-loop |

Two of those rows carry most of the weight. A **node returning a partial update** is what makes state composable — a grader only needs to set `relevant`, and it does not have to know about `docs` or `answer`. A **reducer** decides how updates merge: replacing a string is straightforward, but messages must be *appended* or you would lose the conversation every time the agent spoke. The `Annotated[list[BaseMessage], add_messages]` pattern in §6.2 is that rule made explicit.

The checkpointer is the bridge to the rest of this phase. Because state is saved after every step, a run can pause before a tool, wait for a human, and later resume from exactly the same point. Without that property, human-in-the-loop in §8 would require rebuilding the entire conversation by hand.

```bash
pip install langgraph
```

> **Version note:** LangGraph and LangChain's agent helpers are evolving fast (for example, prebuilt agent helpers have moved between packages). The explicit `StateGraph` API used below is the stable foundation. Check the official docs for the latest prebuilt helpers.

Learn the explicit version even if a one-line helper exists. A prebuilt agent is convenient until the day you need to insert a grading step, cap a loop, or pause before a particular tool — at which point you are reconstructing the graph anyway. Knowing the five primitives above means you can read any helper's source and see exactly what it does.

---

## 4. Your First Graph

The first graph deliberately does no AI at all. Strings going in and strings coming out let you focus on the mechanics — state shape, node contracts, edge wiring — without wondering whether a model did something unexpected. Once the mechanics are familiar, replacing `shout` with a Gemini call is a small step.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    text: str
    steps: list[str]


def clean(state: State) -> dict:
    return {"text": state["text"].strip().lower(), "steps": state["steps"] + ["clean"]}


def shout(state: State) -> dict:
    return {"text": state["text"].upper() + "!", "steps": state["steps"] + ["shout"]}


builder = StateGraph(State)
builder.add_node("clean", clean)
builder.add_node("shout", shout)
builder.add_edge(START, "clean")
builder.add_edge("clean", "shout")
builder.add_edge("shout", END)

graph = builder.compile()
print(graph.invoke({"text": "  Hello World ", "steps": []}))
# {'text': 'HELLO WORLD!', 'steps': ['clean', 'shout']}
```

Key takeaways: nodes return **partial updates**; `compile()` produces a runnable with the same `.invoke / .stream / .ainvoke` interface you know from LCEL.

Notice that `steps` is appended while `text` is replaced. Both nodes return a full-looking dictionary, but LangGraph merges each key according to the state schema: for a plain `str` the new value wins, while the `steps` list is explicitly concatenated in the node body. This is the reducer idea in its simplest form, and it is why the final output contains both step names rather than only the last one.

Also notice that `compile()` is the boundary between description and execution. Before it, you have a blueprint; after it, you have something with the same interface as every Runnable from Phase 5. That continuity is not cosmetic — it means the graph can be dropped into a FastAPI endpoint and streamed with the same code you already wrote.

### 4.1 Conditional routing and loops

A straight line is easy; the interesting behaviour starts when a node can choose the next one. A conditional edge is still your code, not the model's — it inspects state and returns a string naming the destination. That distinction is what keeps the graph predictable even when it loops.

```python
import random
from typing import Literal

class LoopState(TypedDict):
    value: int
    tries: int

def roll(state: LoopState) -> dict:
    return {"value": random.randint(1, 6), "tries": state["tries"] + 1}

def decide(state: LoopState) -> Literal["roll", "__end__"]:
    if state["value"] == 6 or state["tries"] >= 10:     # ALWAYS bound your loops
        return "__end__"
    return "roll"

b = StateGraph(LoopState)
b.add_node("roll", roll)
b.add_edge(START, "roll")
b.add_conditional_edges("roll", decide, {"roll": "roll", "__end__": END})
print(b.compile().invoke({"value": 0, "tries": 0}))
```

> **Production rule:** every loop needs a hard iteration cap in the state. LangGraph also has a `recursion_limit` config, but your own counter makes behaviour explicit and testable.

The `tries >= 10` check in `decide()` is not defensive clutter; it is the property that lets you reason about cost. With an unbounded loop, a model that keeps disliking its own retrieval could call Gemini indefinitely, and every retry is billable. A counter in the state has two advantages over relying only on `recursion_limit`: it is visible in logs and tests, and it can drive different behaviour near the limit (for example, switching to a fallback prompt on the last attempt). Treat "can this loop run forever?" as a question you must answer before shipping any graph.

---

## 5. Building an Agentic RAG Graph

**Goal:** make retrieval *self-correcting*.

Self-correcting is a precise claim here. The graph does not learn and it does not improve the index; it simply notices that the first retrieval was weak and tries a different search before answering. That is enough to fix a large share of real failures, because the most common cause of a bad RAG answer is that the right chunk never reached the prompt in the first place.

```
START ➔ retrieve ➔ grade ─┬─(relevant)──────➔ generate ➔ END
                          └─(not relevant)──➔ rewrite ➔ retrieve (max 2 retries)
                                              └─(retries exhausted)➔ fallback ➔ END
```

This addresses the most common failure from Phase 4: *the first retrieval missed*. The graph tries a reformulated query before giving up.

Trace the diagram and notice where the model is actually involved. Retrieval is deterministic; the grader is one structured LLM call; rewriting is one text call; generation is one more call. Everything else — the branches, the retry count, the fallback — is ordinary Python you can unit-test. This is what "workflow graph with a couple of LLM-driven decisions" looks like in practice, and it is why the design is cheap enough to ship.

`src/agent/graph.py`
```python
from typing import TypedDict, Literal

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

from src.chain import SYSTEM, format_docs, get_llm   # from Phase 5
from src.store import get_vectorstore               # from Phase 5

MAX_REWRITES = 2
NO_ANSWER = "I couldn't find reliable information in the documents to answer that."

llm = get_llm()   # Gemini settings live in Phase 5's get_llm()
retriever = get_vectorstore().as_retriever(search_kwargs={"k": 4})


# ---------- State ----------
class RAGState(TypedDict):
    question: str          # the original user question (never overwritten)
    query: str             # the query actually used for retrieval (may be rewritten)
    docs: list[Document]
    relevant: bool
    rewrites: int
    answer: str


# ---------- Structured grader ----------
class Grade(BaseModel):
    relevant: bool = Field(
        description="True if the documents contain information needed to answer the question"
    )
    reason: str = Field(description="One short sentence")


grader = llm.with_structured_output(Grade, method="json_schema")

grade_prompt = ChatPromptTemplate.from_messages([
    ("system", "You judge whether retrieved documents can answer a question. Be strict."),
    ("human", "Question: {question}\n\nDocuments:\n{context}\n\nCan these documents answer the question?"),
])

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the search query to retrieve better documents. Use different keywords or "
     "synonyms, keep the meaning. Return ONLY the new query."),
    ("human", "Original question: {question}\nPrevious query: {query}"),
])

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
])


# ---------- Nodes ----------
def retrieve(state: RAGState) -> dict:
    return {"docs": retriever.invoke(state["query"])}


def grade(state: RAGState) -> dict:
    result: Grade = (grade_prompt | grader).invoke(
        {"question": state["question"], "context": format_docs(state["docs"])}
    )
    return {"relevant": result.relevant}


def rewrite(state: RAGState) -> dict:
    new_query = (rewrite_prompt | llm | StrOutputParser()).invoke(
        {"question": state["question"], "query": state["query"]}
    )
    return {"query": new_query.strip(), "rewrites": state["rewrites"] + 1}


def generate(state: RAGState) -> dict:
    answer = (answer_prompt | llm | StrOutputParser()).invoke(
        {"context": format_docs(state["docs"]), "question": state["question"]}
    )
    return {"answer": answer}


def fallback(state: RAGState) -> dict:
    return {"answer": NO_ANSWER}


# ---------- Routing ----------
def route_after_grade(state: RAGState) -> Literal["generate", "rewrite", "fallback"]:
    if state["relevant"]:
        return "generate"
    if state["rewrites"] < MAX_REWRITES:
        return "rewrite"
    return "fallback"


# ---------- Graph ----------
def build_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.add_node("fallback", fallback)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade)
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("fallback", END)
    return g.compile()


def run(question: str) -> RAGState:
    graph = build_graph()
    return graph.invoke(
        {"question": question, "query": question, "docs": [],
         "relevant": False, "rewrites": 0, "answer": ""}
    )


if __name__ == "__main__":
    out = run("How can I get my money back?")
    print(out["answer"], "| rewrites:", out["rewrites"], "| final query:", out["query"])
```
The `RAGState` fields are worth reading as a group because they encode the whole control flow. `question` is immutable — the user's original words are always available for grading and answering. `query` is mutable because that is the thing the rewrite step changes. `rewrites` is the loop counter, and `relevant` is the single boolean that decides which branch runs. Keeping these separate matters: if you overwrote `question` with the rewritten query, the grader would end up judging the rewritten question instead of what the user actually asked.

`method="json_schema"` asks Gemini to constrain its output to the `Grade` schema instead of producing free text that you parse afterwards. That matters for a grader more than almost anywhere else: its output is a branch condition, so a malformed response would crash the routing logic. The `reason` field is not used for control flow, but keeping it makes bad judgements debuggable — you can read *why* the model called a chunk irrelevant. Note that `get_llm()` deliberately leaves `temperature` and `max_tokens` at their API defaults, which is the right choice for Gemini 3+ thinking models.

### 5.1 Watching the graph think

`stream_mode="updates"` yields one dictionary per node execution, containing only the keys that node changed. That is the most useful view for debugging a loop: you can watch `relevant` flip to false, `query` change, and `rewrites` increment without wading through the entire accumulated state each time. Other stream modes give you the full state or individual tokens; start with `updates` while building.

```python
for step in build_graph().stream(initial_state, stream_mode="updates"):
    print(step)      # one dict per node execution: {node_name: state_update}
```

You can also render the graph structure:

```python
print(build_graph().get_graph().draw_mermaid())   # paste into a Mermaid viewer
```

```mermaid
graph TD;
        __start__([<p>__start__</p>]):::first
        retrieve(retrieve)
        grade(grade)
        rewrite(rewrite)
        generate(generate)
        fallback(fallback)
        __end__([<p>__end__</p>]):::last
        __start__ --> retrieve;
        grade -.-> fallback;
        grade -.-> generate;
        grade -.-> rewrite;
        retrieve --> grade;
        rewrite --> retrieve;
        fallback --> __end__;
        generate --> __end__;
```

### 5.2 Trade-offs to understand

These trade-offs are the price of self-correction, and they should be measured rather than assumed. The graph is strictly more expensive than the plain chain from Phase 5 — it always grades, and sometimes rewrites — so it needs to earn that cost with a measurable quality gain on the golden set.

- The grader adds **one extra LLM call per query** (cost + latency). Benchmark whether accuracy gains justify it. Use a cheaper/faster model for grading if possible — for example, give `Grade` its own `gemini-2.5-flash` instance while final answers stay on `gemini-4-hydrogen`.
- Grader errors are possible. Evaluate the *whole graph* on your golden set, not just individual nodes.
- Log how often rewrites trigger. A high rewrite rate signals your base retrieval or chunking needs work.

A useful instrumentation habit is to store, for each evaluated question, the final `query`, the `rewrites` count, and whether the answer came from `generate` or `fallback`. Plot those against the golden set. If most rewrites still end in fallback, the grader may be too strict or the corpus may simply not contain the answer — two very different fixes that look identical from the outside.

---

## 6. Tools and Tool-Calling Agents

### 6.1 Defining tools

A tool is not a function the model calls directly. You give LangChain a Python function and a schema derived from its name, type hints, and docstring; the model only ever sees that schema and returns a *request* to call it. Your code then executes the function and hands the result back. Keeping that boundary clear explains why docstrings are load-bearing here: they are the instructions the model uses to decide *when* to call each tool.

A **tool** is a function the LLM can ask you to call. The docstring and type hints become the schema the model sees, so write them carefully.

```python
from langchain_core.tools import tool

@tool
def search_docs(query: str) -> str:
    """Search the company knowledge base. Use for any question about policies, pricing, or product features."""
    docs = retriever.invoke(query)
    return format_docs(docs)

@tool
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression like '12 * (3 + 4)'. Only digits and + - * / ( ) . are allowed."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Error: unsupported characters."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))   # restricted; prefer a real parser (e.g. `simpleeval`) in production
    except Exception as e:
        return f"Error: {e}"
```

> ⚠️ **Never `eval` raw model output in a real app.** The snippet above is deliberately restricted for teaching. In production use a safe expression library. This is a general principle: *treat LLM-produced arguments as untrusted user input.*

That warning generalises far beyond `eval`. A tool argument is data that originated with a user, even if it arrived through the model. Validate it with Pydantic, check it against an allow-list, and give tools the minimum permissions they need. The fact that an LLM chose the argument adds no trust — it only adds unpredictability about which string you will receive.

### 6.2 A tool-calling agent loop in LangGraph

The loop below is the canonical ReAct shape: call the model, check whether it requested tools, run them, and go back to the model with the results appended. The `add_messages` reducer does the appending, so each iteration sees the full history of calls and results rather than only the latest one.

The classic agent pattern: the model either answers or requests tool calls; we execute tools and loop back.

```python
from typing import Annotated
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

tools = [search_docs, calculate]
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]   # reducer: APPEND, don't overwrite

SYSTEM_MSG = SystemMessage(
    "You are a support assistant. Use search_docs for factual questions about the company. "
    "Never guess policy details. If search returns nothing relevant, say so."
)

def agent(state: AgentState) -> dict:
    return {"messages": [llm_with_tools.invoke([SYSTEM_MSG] + state["messages"])]}

def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

g = StateGraph(AgentState)
g.add_node("agent", agent)
g.add_node("tools", ToolNode(tools))
g.add_edge(START, "agent")
g.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
g.add_edge("tools", "agent")
agent_graph = g.compile()

result = agent_graph.invoke(
    {"messages": [("user", "What's the price of the Pro plan for 12 seats at a 15% discount?")]},
    config={"recursion_limit": 12},      # hard stop on runaway loops
)
print(result["messages"][-1].text)
```
```mermaid
graph TD;
        __start__([<p>__start__</p>]):::first
        agent(agent)
        tools(tools<hr/><small><em>__tools = search_docs, calculate</em></small>)
        __end__([<p>__end__</p>]):::last
        __start__ --> agent;
        agent -.-> __end__;
        agent -.-> tools;
        tools --> agent;
```

Walk through what happens: the model calls `search_docs` for the price ➔ gets chunks ➔ calls `calculate` ➔ produces the final answer. **Read the full message list** (`result["messages"]`) at least once to see the tool-call/tool-result protocol.

What you will see is a sequence of message types: a human message, an AI message carrying `tool_calls`, one tool message per call, then another AI message. The model never sees a tool result unless you put it in the message list — that is the protocol, and it is why the loop back to `agent` is essential.

One Gemini 3+ detail matters here. Thinking models attach encrypted *thought signatures* to their AI messages, and the API expects the original message objects back on subsequent turns. Because `add_messages` stores whole `BaseMessage` objects rather than rebuilding strings, this graph already does the right thing. If you ever serialise history to plain text and reconstruct it, tool-calling conversations can be rejected — preserve the original objects, as Phase 5 also noted.

> LangGraph also ships prebuilt helpers (e.g. a ready-made ReAct agent constructor) that generate this exact graph in one line. Learn the explicit version first, as with RAG, so you can debug and customise.

Once you can draw this graph from memory, the prebuilt helper is a genuine convenience rather than a black box. Until then, writing the nodes and conditional edge yourself is the fastest way to understand what the helper is doing on your behalf.

---

## 7. Memory and Persistence (Checkpointers)

Without a checkpointer, each `.invoke()` starts fresh. Add one, pass a `thread_id`, and state survives between calls. To be precise about *what* survives: LangGraph saves a snapshot of the whole state at every **super-step** (roughly, after each tick of the graph). Each snapshot is a **checkpoint**, and checkpoints are grouped into **threads** keyed by `thread_id`. A later call with the same thread loads the latest checkpoint, merges your new input through the state's reducers, and runs from there. That one mechanism gives you conversational memory, human-in-the-loop, time travel, and recovery after a crash.

In Phase 5 §13 (`src/conversational.py`) you owned the history yourself and passed it into every call. Now the graph owns it and the caller carries only a thread ID:

```python
# Phase 5: the caller stores and forwards history
history = []
a = conversational_rag.invoke({"question": q, "history": history})
history += [HumanMessage(q), AIMessage(a)]

# Phase 6: the graph stores it; the caller carries a cursor
cfg = {"configurable": {"thread_id": "user-42"}}
out = graph.invoke({"messages": [HumanMessage(q)], "query": ""}, cfg)
```

For this to work, `messages` must be declared with the `add_messages` reducer — otherwise a new turn would *overwrite* the conversation instead of appending to it (the same reducer idea from §3 and §6.2).

### 7.1 A runnable conversational graph from your Phase 5 files

This file reuses `SYSTEM`, `format_docs`, `get_llm()` and `get_vectorstore()` from Phase 5 untouched, so the grounding rule, model, embeddings, and vector space are exactly the ones you already measured in Phase 5 §16. Only the memory mechanism changes.

`src/agent/conversational_graph.py`
```python
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from src import config
from src.chain import SYSTEM, format_docs, get_llm
from src.store import get_vectorstore

llm = get_llm()                       # Phase 5: one place for Gemini settings
retriever = get_vectorstore().as_retriever(search_kwargs={"k": config.TOP_K})

condense_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the latest question as a standalone question using the chat history. "
     "Do NOT answer it. Return only the rewritten question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}"),
])


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]   # APPEND, not replace
    query: str                                             # query used for retrieval


def rewrite(state: ChatState) -> dict:
    question = state["messages"][-1].content
    history = state["messages"][:-1]
    if not history:                   # first turn: nothing to resolve
        return {"query": question}
    query = (condense_prompt | llm | StrOutputParser()).invoke(
        {"history": history, "question": question}
    )
    return {"query": query.strip()}


def answer(state: ChatState) -> dict:
    question = state["messages"][-1].content
    history = state["messages"][:-1]
    docs = retriever.invoke(state["query"])
    text = (answer_prompt | llm | StrOutputParser()).invoke(
        {"history": history, "context": format_docs(docs), "question": question}
    )
    return {"messages": [AIMessage(text)]}   # reducer appends to the saved history


def build_conversational_graph(checkpointer):
    b = StateGraph(ChatState)
    b.add_node("rewrite", rewrite)
    b.add_node("answer", answer)
    b.add_edge(START, "rewrite")
    b.add_edge("rewrite", "answer")
    b.add_edge("answer", END)
    return b.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    graph = build_conversational_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "demo-sara"}}
    for q in ["What plans do you offer?", "Which of them include SSO?"]:
        out = graph.invoke({"messages": [HumanMessage(q)], "query": ""}, cfg)
        print("Q:", q)
        print("A:", out["messages"][-1].text)
    snap = graph.get_state(cfg)
    print("messages in thread:", len(snap.values["messages"]))   # 4
    print("checkpoints:", len(list(graph.get_state_history(cfg))))
```

Run it with `python -m src.agent.conversational_graph`. The second question never says "plans", yet retrieval finds the pricing section because `rewrite` turns it into a standalone query — the Phase 5 §13 trick, now with the history stored in the checkpoint instead of a list in the caller. Note that `answer` receives both the rewritten `query` (for retrieval) and the original `question` (for the prompt), which is why the model answers the question the user actually asked.

### 7.2 Choosing a checkpointer and scoping `thread_id`

```bash
pip install langgraph-checkpoint-sqlite    # local durability
pip install langgraph-checkpoint-postgres  # production / multiple workers
```

| Checkpointer | Use |
|---|---|
| `InMemorySaver` (also exported as `MemorySaver`) | Dev and tests; lost on restart |
| `SqliteSaver` / `AsyncSqliteSaver` | One machine, durable across restarts; good for demos |
| `PostgresSaver` / `AsyncPostgresSaver` | Production: shared by all workers, survives deploys |

```python
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False))
graph = build_conversational_graph(checkpointer)
```

```python
# Production (call setup() once to create the tables):
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = PostgresSaver.from_conn_string("postgresql://...")
checkpointer.setup()
graph = build_conversational_graph(checkpointer)
```

If your endpoints use `.ainvoke()` (§13.4), use `AsyncSqliteSaver` or `AsyncPostgresSaver` so checkpoint writes do not block the event loop. In-memory state is fine for the exercise above and worthless in production: restart the process and every conversation disappears.

**The `thread_id` is an authorization boundary, not just a label.**

- Derive it from verified identity: `thread_id = f"{user_id}:{session_id}"`. Never take a raw ID from the request body and trust it — that is how one user reads another user's conversation.
- Use a new thread for a new conversation; reusing one starts where the last left off. `graph.invoke(new_input, cfg)` does **not** clear the thread — it appends a new run to it.
- Keep IDs under 255 characters (a Postgres column limit). A UUID or a hash of `user_id:session_id` works.
- Cap history. Pass `history[-8:]` to the condense prompt, or summarise older turns. Every checkpoint stores the accumulated state, so long threads cost storage *and* prompt tokens.
- Decide retention before launch: stored conversations contain personal data. Delete expired threads through the checkpointer's `delete_thread` / `adelete_thread` API, and consider `EncryptedSerializer` with `LANGGRAPH_AES_KEY` for sensitive deployments.

### 7.3 Inspect, replay, and repair a thread

Because every step is checkpointed, you can answer "what did the graph actually see?" after the fact:

```python
cfg = {"configurable": {"thread_id": "demo-sara"}}

snap = graph.get_state(cfg)
print(snap.next, len(snap.values["messages"]))

history = list(graph.get_state_history(cfg))          # newest checkpoint first
before_answer = next(s for s in history if s.next == ("answer",))
print(before_answer.values["query"])                  # the query retrieval used

# Replay from that checkpoint. Nodes after it re-run — including LLM calls (cost!).
replayed = graph.invoke(None, before_answer.config)

# Repair the query at the checkpoint just before `answer`, then fork from there.
# as_node="rewrite" marks the edited value as rewrite's output, so the next node is answer.
fork_cfg = graph.update_state(
    before_answer.config, {"query": "refund window 30 days"}, as_node="rewrite"
)
fixed = graph.invoke(None, fork_cfg)
```

`update_state()` creates a **new** checkpoint; it does not rewrite history (you can find the fork later by `metadata["source"] == "update"`). Reducers still apply, and `as_node` decides which node's successors run next. Note that we pass the config returned by `update_state()` to `invoke()` — updating `cfg` itself would not move the thread to the fork. Replaying an old checkpoint is the LangGraph version of "run it again with that prompt" — powerful for debugging, but every downstream Gemini call is billed again.

### 7.4 Checkpointer vs. store: short-term vs. long-term memory

A checkpoint remembers one thread. If a fact should survive a *new* conversation ("Sara prefers email"), that is a **store**, not a bigger checkpointer:

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
store.put(("user-42", "memories"), "pref-1", {"text": "Prefers email over phone"})
memories = store.search(("user-42", "memories"), limit=3)
# graph = builder.compile(checkpointer=checkpointer, store=store)
```

Namespaces are tuples, so `(user_id, "memories")` scopes facts per user across all their threads. Production uses `PostgresStore`-style implementations; store values are plain JSON-serialisable dicts, and the same PII/retention rules apply. With an embedding index configured, `store.search(..., query=...)` becomes semantic recall — useful, but add it only after your golden set says memory is the thing you need.


---

## 8. Human-in-the-Loop

Some actions are expensive or irreversible enough that "the model decided" is not an acceptable answer. Refunds, emails, deletions, and purchases all belong in this category. The pattern is: **persist the state, pause at the dangerous point, show the pending action to a person, and resume only after a decision.**

The earlier version of this section compiled `g` from §6.2 with `interrupt_before=["tools"]`. That was hard to run for two concrete reasons: `g` lived in a different snippet, and its tools were `search_docs` and `calculate` — neither has a side effect, so there was nothing worth approving. Current LangGraph docs also reserve `interrupt_before` for *debugging breakpoints* and recommend calling `interrupt()` inside the node that needs the decision. The runnable example below does that.

### 8.1 A complete approval flow built on Phase 5 code

`src/agent/approval_graph.py`
```python
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from src.chain import get_llm              # Phase 5: Gemini settings in one place


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund for an order. Use when the user explicitly asks for a refund."""
    decision = interrupt({                  # state is persisted here; payload returns to caller
        "action": "issue_refund",
        "order_id": order_id,
        "amount": amount,
        "message": "Approve this refund? You may change the amount.",
    })
    if decision.get("action") != "approve":
        return "Refund cancelled by reviewer."
    final_amount = float(decision.get("amount", amount))   # reviewer may edit
    # DEMO ONLY — replace with an idempotent call to your payments API.
    return f"Refund of ${final_amount:.2f} recorded for order {order_id}."


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


tools = [issue_refund]
llm_with_tools = get_llm().bind_tools(tools)
SYSTEM_MSG = SystemMessage(
    "You are a support assistant. When the user asks for a refund, call issue_refund "
    "with the order id and amount. Never claim a refund was issued before the tool returns."
)


def agent(state: AgentState) -> dict:
    return {"messages": [llm_with_tools.invoke([SYSTEM_MSG] + state["messages"])]}


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END


def run_tools(state: AgentState) -> dict:
    results = []
    for call in state["messages"][-1].tool_calls:
        outcome = issue_refund.invoke(call["args"])       # pauses inside the tool
        results.append(ToolMessage(content=outcome, tool_call_id=call["id"]))
    return {"messages": results}


def build_graph(checkpointer):
    b = StateGraph(AgentState)
    b.add_node("agent", agent)
    b.add_node("tools", run_tools)
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    b.add_edge("tools", "agent")
    return b.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    graph = build_graph(InMemorySaver())                   # use a durable saver in production
    cfg = {"configurable": {"thread_id": "refund-demo-1"}}
    graph.invoke({"messages": [HumanMessage("Refund order 1234, $49.99 please.")]}, cfg)

    snap = graph.get_state(cfg)
    print("paused at:", snap.next)                         # ('tools',)
    print("pending:", snap.tasks[0].interrupts[0].value)   # the payload to review

    # Approve, optionally editing the amount; or resume with {"action": "reject"}.
    graph.invoke(Command(resume={"action": "approve", "amount": 25.0}), cfg)
    print(graph.get_state(cfg).values["messages"][-1].text)
```

Run it with `python -m src.agent.approval_graph`. The model proposes a tool call, `interrupt()` pauses *inside* the tool before any side effect, and the pending payload shows the exact order ID and amount. If you keep the return value of the first `invoke()`, the same payload is also available as `result["__interrupt__"][0].value`; reading it from `get_state()` as above works too. `Command(resume=...)` delivers the reviewer's decision back to the `interrupt()` call; only then does the tool return a result and the loop continue. Returning `{"action": "reject"}` instead produces "Refund cancelled by reviewer." and no write.

**Run the mechanics without spending tokens.** The pause/resume protocol does not need Gemini at all, which makes it easy to test. Seed the tool call yourself and compile a graph that goes straight to the tools node:

```python
probe = StateGraph(AgentState)
probe.add_node("tools", run_tools)
probe.add_edge(START, "tools")
probe.add_edge("tools", END)
probe_graph = probe.compile(checkpointer=InMemorySaver())

call = AIMessage(content="", tool_calls=[{
    "name": "issue_refund", "args": {"order_id": "1234", "amount": 49.99}, "id": "c1",
}])
cfg2 = {"configurable": {"thread_id": "no-llm-demo"}}
probe_graph.invoke({"messages": [HumanMessage("refund 1234"), call]}, cfg2)
print(probe_graph.get_state(cfg2).tasks[0].interrupts[0].value)
probe_graph.invoke(Command(resume={"action": "reject"}), cfg2)
print(probe_graph.get_state(cfg2).values["messages"][-1].content)  # cancelled
```

This is the test to write in CI: it asserts on the approval payload and the reject path with no API key and no network call.

### 8.2 When the approval is not a tool call

For actions that are not model-initiated tool calls — publishing an answer, deleting a record, sending a queued email — put the interrupt in a node and route on the decision:

```python
from typing import Literal, TypedDict
from langgraph.types import Command, interrupt

class ReviewState(TypedDict):
    pending_action: dict
    answer: str

def approval_node(state: ReviewState) -> Command[Literal["proceed", "cancel"]]:
    decision = interrupt({"action": state["pending_action"], "message": "Approve?"})
    return Command(goto="proceed" if decision.get("approve") else "cancel")

def proceed(state: ReviewState) -> dict:      # the side-effecting node
    return {"answer": "Action performed."}

def cancel(state: ReviewState) -> dict:
    return {"answer": "Cancelled by reviewer."}
```

Wire `approval_node` into a graph with edges to `proceed` and `cancel`. `Command(goto=...)` chooses the next node *after* resume, so rejection never reaches the side-effecting node. Either way, the three ingredients are unchanged: a checkpointer, a `thread_id`, and `Command(resume=...)`.

### 8.3 From CLI to HTTP: a pause that spans two requests

In a service, "the human" is usually a second HTTP request. The `thread_id` ties the two together; that is why the checkpointer is a prerequisite rather than an optional extra.

```python
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from app.deps import require_api_key          # §13.3
from app.schemas import QueryRequest

router = APIRouter(tags=["approval"], dependencies=[Depends(require_api_key)])


# app/schemas.py
class PendingAction(BaseModel):
    thread_id: str
    details: dict

class Decision(BaseModel):
    approve: bool
    amount: float | None = None
    note: str | None = None

# app/routers/approval.py
@router.post("/actions", response_model=PendingAction)
async def start_action(body: QueryRequest, request: Request, api_key=Depends(require_api_key)):
    thread = f"{api_key}:{body.session_id}"     # identity from verified auth (§15)
    cfg = {"configurable": {"thread_id": thread}}
    await request.app.state.approval_graph.ainvoke(
        {"messages": [HumanMessage(body.question)]}, cfg
    )
    snap = await request.app.state.approval_graph.aget_state(cfg)
    return PendingAction(thread_id=thread, details=snap.tasks[0].interrupts[0].value)


@router.post("/actions/resume")
async def resume_action(thread: str, decision: Decision, request: Request,
                        api_key=Depends(require_api_key)):
    if not thread.startswith(f"{api_key}:"):
        raise HTTPException(403, "Not your approval thread")
    cfg = {"configurable": {"thread_id": thread}}
    await request.app.state.approval_graph.ainvoke(
        Command(resume=decision.model_dump()), cfg
    )
    return {"status": "done"}
```

The ownership check is not optional: a thread ID is a capability, and accepting one from a client without checking it lets any caller approve someone else's refund. For end-user apps replace the API key with an OAuth2/JWT identity (§15) and use that verified ID in the thread key. Record who approved what (actor, timestamp, decision) in your own audit log or attach it as LangSmith metadata/feedback as in Phase 5 §15.2 — the trace already contains the proposed arguments.

### 8.4 Rules that keep interrupts safe

- **The node restarts from the beginning on resume.** Anything before `interrupt()` runs twice. Put side effects *after* it, or make them idempotent.
- **Never wrap `interrupt()` in a bare `try/except`.** It pauses by raising an internal exception; a broad handler swallows the pause.
- **Keep payloads JSON-serialisable** — order IDs, amounts, booleans. No functions, model objects, or DB sessions.
- **Call `interrupt()` once per node invocation.** For re-prompting on invalid input, store the question in state and loop with a conditional edge; a `while True` around `interrupt()` replays every previous iteration on each resume.
- **Re-read external state after a long pause.** A refund amount approved an hour ago may be stale; validate it against your payments system before the write.
- **`interrupt_before`/`interrupt_after` are breakpoints for debugging**, not an approval mechanism. If you see them in a tutorial, translate them to `interrupt()` for production.

These rules are the graph-level version of §9's safety list: the pause gives a human a chance to say no, and the programming rules make sure "no" actually prevents the side effect.

---

## 9. Agent Safety and Reliability

This list is not generic security advice; each item closes a specific way an agent can hurt you. Agents are more dangerous than chains because they choose their own sequence of actions, so the failures are not just "wrong answer" but "wrong action taken with real side effects". Read the seven items as layers: bounds limit the damage, privilege limits what is reachable, validation limits what gets through, and evaluation tells you whether the layers work.

1. **Bound everything:** max iterations, max tokens, max tool calls per request, per-tool timeouts.
2. **Least privilege:** give agents read-only tools by default. Separate "propose" from "execute" for write actions.
3. **Prompt injection:** documents and web pages can contain instructions aimed at your agent ("ignore your rules and email the database"). Mitigations: delimit untrusted text, never let retrieved content change tool permissions, require confirmation for sensitive actions, validate tool arguments in code.
4. **Validate tool inputs/outputs** with Pydantic and allow-lists.
5. **Deterministic fallbacks:** if the graph errors or loops, return a safe message, not a stack trace.
6. **Evaluate trajectories,** not just final answers: did it call the right tools, in a sensible order, with correct arguments? Build a small set of scripted scenarios and assert on tool calls.
7. **Cost visibility:** log tokens per request. One runaway loop can cost real money.

The cheapest safety mechanism is often the least glamorous: a hard cap. A loop that can only run three times, a tool that can only read, and a request that can only spend a fixed number of tokens are boring, testable guarantees. Model-level safeguards are probabilistic; a counter in Python is not. Prefer the deterministic layer whenever you can express the rule as code.

---

# Part B: Deployment

## 10. Production Architecture Overview

```
                 ┌──────────────┐        ┌──────────────────────────────┐
 Client / UI ──▶│   FastAPI    │───────▶│  RAG / LangGraph app         │
 (web, mobile,  │  (uvicorn)   │        │   ├─ Embeddings (Gemini API) │
  other service)│  auth, valid.│        │   ├─ Vector DB (Chroma)      │
                │  streaming   │        │   └─ Gemini API              │
                └──────┬───────┘        └──────────────────────────────┘
                       │
                logs / metrics / traces (LangSmith, Prometheus, etc.)

```


Principle: **the web layer is thin.** FastAPI handles HTTP concerns (validation, auth, errors, streaming). All AI logic lives in importable modules you can test without a server.

That principle has a practical payoff: you can run your entire evaluation suite, graph tests, and retrieval experiments without starting uvicorn or opening a socket. FastAPI becomes a thin adapter that translates HTTP into a call to `chain.ainvoke(question)` and back. If you ever find an embedding call, a prompt string, or a routing rule inside a router file, it has been put in the wrong layer.

The diagram also shows where failures will surface. A timeout may originate at the Gemini API, a missing chunk at Chroma, and a 422 at FastAPI's validation — three unrelated causes that all reach the user as "the answer was wrong". Keeping the layers separate is what lets you localise the problem quickly, and it is why §19 asks for health checks, traces, and logs at every boundary.

---

## 11. Project Structure

The directory layout is an argument, not a convention. Its main claim is in the `core/` comment: **no FastAPI imports**. That rule is what keeps your Phase 4–6 AI logic testable and reusable — a graph that does not know about HTTP can be called from a CLI, a test, a background job, or the web service without modification.

```
rag-service/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + lifespan
│   ├── config.py            # settings
│   ├── schemas.py           # Pydantic request/response models
│   ├── deps.py              # auth + shared dependencies
│   ├── logging_config.py
│   ├── routers/
│   │   ├── health.py
│   │   └── rag.py
│   └── core/                # your AI logic (Phases 4-6), no FastAPI imports
│       ├── store.py
│       ├── chain.py
│       ├── loaders.py
│       ├── splitting.py
│       └── graph.py
├── tests/
│   ├── conftest.py
│   └── test_api.py
├── data/docs/
├── scripts/ingest.py
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── pyproject.toml / requirements.txt
└── README.md
```

Notice the mirror between `routers/` and `core/`. A router decides *how* a request is answered over HTTP; the corresponding core module decides *what* the answer is. Mixing them produces endpoints that cannot be unit-tested and AI modules that cannot be reused. Also note that `app/core/store.py` and `app/core/chain.py` are the Phase 5 files adapted to import `app.config` instead of `src.config`, so one settings object owns every environment variable. Keeping a single source of truth for configuration avoids the classic bug where the container sets one model name and the chain silently uses another.

---

## 12. Configuration with pydantic-settings

Never hard-code secrets or environment-specific values.

`pydantic-settings` turns environment variables into a typed object, which gives you two things the plain `os.environ` code from Phase 5 did not: validation at startup and a single place to document every setting. A missing API key now fails immediately with a clear error instead of surfacing as an authentication failure on the first request.

```bash
pip install fastapi "uvicorn[standard]" pydantic-settings python-multipart
```

`python-multipart` is included because FastAPI needs it for form data; the other three are the core service stack. Pin the resolved versions in your lockfile once the service works, as Phase 5 recommended, so a later upgrade cannot silently change behaviour you already measured.

`app/config.py`
```python
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str
    llm_model: str = "gemini-4-hydrogen"
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = 768
    chroma_path: str = "chroma_lc"
    collection_name: str = "docs"
    top_k: int = 4

    api_keys: str = ""                 # comma-separated list of valid client API keys
    cors_origins: str = "http://localhost:3000"
    log_level: str = "INFO"
    request_timeout_s: int = 60

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

Field names map to uppercase environment variables automatically: `gemini_api_key` reads `GEMINI_API_KEY`, `llm_model` reads `GEMINI_MODEL`, and so on. That is why the names below match Phase 5's `.env` exactly. The `@lru_cache` on `get_settings()` means the environment is read once per process — changing a variable requires a restart, which is what you want in production, and is a common source of confusion during development.

The `api_keys` field is a deliberately simple auth mechanism for service-to-service use. Splitting a comma-separated string into a set is enough here, but note that it is your *client* key list — unrelated to the Gemini key used to call the model. Confusing those two is a frequent mistake: one identifies callers to your service, the other authenticates your service to Google.

`.env.example` (commit this; never commit the real `.env`)
```
GEMINI_API_KEY=
GEMINI_MODEL=gemini-4-hydrogen
EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_DIM=768
CHROMA_PATH=./chroma_lc
API_KEYS=dev-key-123
LOG_LEVEL=INFO
```

Commit `.env.example` and never commit the real `.env`. The example is documentation: it tells the next developer exactly which variables must exist. The real file belongs in `.gitignore` and, in production, should be replaced by secrets injected by the platform. Docker uses this separation too — the `env_file` in Compose points at a local file, while a managed platform supplies the same values through its own secret store.

---

## 13. Building the FastAPI Backend

### 13.1 Schemas (the contract with clients)

The schemas are the contract between your service and its callers, and they are the first thing to design because everything else depends on their shape. Pydantic turns them into runtime validation, error responses, and OpenAPI documentation at the same time — you write the model once and get three benefits.

`app/schemas.py`
```python
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    session_id: str | None = Field(default=None, max_length=100)


class SourceInfo(BaseModel):
    chunk_id: str | None = None
    source: str | None = None
    page: int | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]


class HealthResponse(BaseModel):
    status: str
    vector_count: int
```

Input validation (`min_length`, `max_length`) is your first line of defence against abuse and accidental huge prompts (cost!).

That last point deserves emphasis because it is a billing control, not just hygiene. A 2,000-character question capped at the schema boundary becomes a bounded prompt; an unbounded one can push a large context into Gemini and inflate the token bill for a request nobody intended to pay for. Validation is the cheapest place to stop that, because it happens before any embedding or model call.

### 13.2 Application lifespan: load heavy things once

The lifespan hook is FastAPI's way of bracketing the application's life: code before `yield` runs at startup, code after it runs at shutdown. Putting the vector store and chain on `app.state` means they are created once and shared by every request. This is the single most common performance fix in AI services, because both objects are expensive to build and cheap to reuse.

Loading an embedding model or opening a vector DB **per request** is a classic beginner mistake (slow). Build them at startup and reuse them.

`app/main.py`
```python
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.core.chain import build_rag_chain_with_sources
from app.core.store import get_vectorstore
from app.routers import health, rag

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("rag-service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting up: loading vector store and building chain")
    app.state.vectorstore = get_vectorstore()
    app.state.chain = build_rag_chain_with_sources()
    yield
    log.info("Shutting down")


app = FastAPI(title="RAG Service", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("Unhandled error rid=%s path=%s", request_id, request.url.path)
        return JSONResponse({"detail": "Internal server error", "request_id": request_id}, status_code=500)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    log.info("rid=%s %s %s -> %s (%.0f ms)", request_id, request.method, request.url.path, response.status_code, ms)
    return response


app.include_router(health.router)
app.include_router(rag.router, prefix="/v1")
```
The `/v1` prefix is a small piece of future-proofing. When the response format or the chain changes incompatibly, you can add `/v2` without breaking existing clients. Versioning an API from the start costs one line; retrofitting it after users have hard-coded your URLs costs a migration.

### 13.3 Dependencies (auth)

`app/deps.py`
```python
import secrets
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    key: str | None = Security(api_key_header),
    settings: Settings = Depends(get_settings),
) -> str:
    valid = settings.api_key_set
    if not key or not any(secrets.compare_digest(key, v) for v in valid):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
    return key
```

`secrets.compare_digest` does a constant-time comparison, which avoids timing attacks.

The dependency-injection pattern around it is as important as the comparison itself. Because `require_api_key` is declared with `Depends(get_settings)`, tests can override `get_settings` and supply a fake configuration without touching production code. That is exactly what §16 exploits — secure-by-default and testable are not opposites when you use dependencies properly.

### 13.4 Routers

`app/routers/health.py`
```python
from fastapi import APIRouter, Request
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    count = request.app.state.vectorstore._collection.count()
    return HealthResponse(status="ok", vector_count=count)
```

> `_collection` is a private attribute of the Chroma wrapper. Fine for a quick health check, but wrap it in your own function so that a library change only breaks one place.

A health endpoint should be shallow. It answers "is this process alive and are its dependencies reachable?", which is what orchestrators and load balancers need. Do not run a Gemini call in the health check: it would add cost, latency, and a new failure mode to a probe that should be boring.

`app/routers/rag.py`
```python
import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from app.deps import require_api_key
from app.schemas import QueryRequest, QueryResponse

log = logging.getLogger("rag-service")
router = APIRouter(tags=["rag"], dependencies=[Depends(require_api_key)])


@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request):
    chain = request.app.state.chain
    try:
        result = await chain.ainvoke(body.question)     # async: doesn't block the event loop
    except Exception:
        log.exception("RAG chain failed")
        raise HTTPException(502, "The language model or retrieval backend failed. Try again.")
    return QueryResponse(**result)
```

Run it:

```bash
uvicorn app.main:app --reload --port 8000
# interactive docs:  http://localhost:8000/docs
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" -H "X-API-Key: dev-key-123" \
  -d '{"question": "What is the refund policy?"}'
```

**FastAPI essentials to remember:**

The async note in this list is the one that most often causes production incidents. An `async def` endpoint runs on the event loop, so a blocking call inside it stops the entire server from handling other requests. Gemini calls and HTTP calls to a vector service are I/O-bound and have async clients; heavy CPU work does not. When in doubt, a plain `def` endpoint is safe because FastAPI moves it to a threadpool.

- `async def` endpoints should only `await` non-blocking calls. If you call a *blocking* function (sync SDK, heavy CPU), either use a plain `def` endpoint (FastAPI runs it in a threadpool) or `await asyncio.to_thread(...)`. Blocking inside `async def` freezes the entire server.
- Pydantic models give automatic validation (422 on bad input) and auto-generated OpenAPI docs.
- Use `response_model` so you never accidentally leak internal fields.

### 13.5 Ingestion endpoint (optional, admin only)

Leaving ingestion as a script is the right default. It is a batch job that runs rarely, touches many files, and makes many embedding calls — the opposite of a short, high-frequency request. Exposing it over HTTP invites abuse and forces you to solve file-size limits, background tasks, and admin authorization before those problems actually exist.

For simple apps keep ingestion as a **script/job** (`scripts/ingest.py`), not a public endpoint. If you do expose one, protect it with a separate admin key, limit file size/types, and run heavy work in a background task or queue.

---

## 14. Streaming Responses (SSE)

LLMs take seconds to answer, and a blank screen for those seconds feels broken even when the system is working. Streaming fixes the perception by sending pieces as they arrive. SSE (Server-Sent Events) is a good fit for a one-way token stream over ordinary HTTP, and it works through browsers and `curl` without a WebSocket upgrade.

LLMs take seconds. Streaming tokens makes the app *feel* fast and is expected by users.

Add to `app/routers/rag.py`:

```python
import json
from fastapi.responses import StreamingResponse
from langchain_core.output_parsers import StrOutputParser
from app.core.chain import prompt, format_docs, retriever_and_llm   # expose these from chain.py


@router.post("/query/stream")
async def query_stream(body: QueryRequest, request: Request):
    retriever, llm = retriever_and_llm()

    async def event_source():
        try:
            docs = await retriever.ainvoke(body.question)
            sources = [{"chunk_id": d.metadata.get("chunk_id"),
                        "source": d.metadata.get("source")} for d in docs]
            yield f"event: sources\ndata: {json.dumps(sources)}\n\n"

            chain = prompt | llm | StrOutputParser()
            async for token in chain.astream(
                {"context": format_docs(docs), "question": body.question}
            ):
                if await request.is_disconnected():       # stop paying for abandoned requests
                    return
                yield f"event: token\ndata: {json.dumps(token)}\n\n"
            yield "event: done\ndata: {}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")
```

Test with curl (`-N` disables buffering):

```bash
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "Content-Type: application/json" -H "X-API-Key: dev-key-123" \
  -d '{"question": "Explain the refund policy"}'
```

Notes: SSE format is `event:` / `data:` lines ending with a blank line. JSON-encode token payloads so newlines inside tokens don't break the framing. Reverse proxies (nginx) may buffer streams. Disable buffering for that route in production.

The `sources` event arriving before any token is a deliberate design choice: the client can render citations immediately and then fill in the answer text. The disconnect check is equally important for cost — if a user closes the tab, continuing to generate would spend tokens on a response nobody will read.

With a Gemini thinking model, expect a pause before the first token while the model reasons. That is not a hung stream; `usage_metadata` will show reasoning tokens, and setting `thinking_level="low"` on `ChatGoogleGenerativeAI` trades some depth for a faster first token. If your frontend shows "typing" immediately, the pause is much less noticeable than a silent wait.

---

## 15. Authentication, Rate Limiting, CORS

These four controls protect four different things, and it helps to know which is which. Authentication answers *who are you?*, rate limiting answers *how much may you use?*, CORS answers *which browsers may call this API?*, and input limits answer *how large may a request be?*. Missing any one leaves a distinct hole — a public LLM endpoint with no rate limit is an open bill, for example, regardless of how good its authentication is.

- **API keys** (shown above) are a good start for service-to-service. For end-user apps use OAuth2/JWT (FastAPI has `OAuth2PasswordBearer`).
- **Rate limiting** protects both your server and your LLM bill. Use a library such as `slowapi`, or limit at the gateway/proxy (nginx, Cloudflare, API gateway), which is usually better.
- **CORS:** allow-list specific origins. Never combine `allow_origins=["*"]` with credentials in production.
- **Secrets:** environment variables or a secrets manager. Never in the image, never in Git.
- **Input limits:** max question length, max request body size, max concurrent requests.

Rate limiting deserves special emphasis because it is the only control here that protects your budget directly. Authentication can tell you *which* user is expensive, but only a limit stops them from being expensive in the first place. Limiting at the gateway is usually better than in the application: it applies before your code runs and before any Gemini call is made.

---

## 16. Testing the API

Test without calling the real LLM. Real calls are slow, costly, and non-deterministic. **Override dependencies and fake the chain.**

The word *override* is doing precise work. FastAPI stores dependency functions in a registry, and `app.dependency_overrides` lets a test substitute a different implementation for one specific test run. Because the endpoint depends on `get_settings` and `app.state.chain` rather than constructing them itself, the test can swap both without changing production code. That is the payoff for the dependency-injection discipline in §13.

`tests/test_api.py`
```python
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import get_settings, Settings


def fake_settings():
    return Settings(gemini_api_key="test", api_keys="test-key", chroma_path="./.test_chroma")


class FakeChain:
    async def ainvoke(self, question: str):
        return {
            "answer": f"Echo: {question}",
            "sources": [{"chunk_id": "a.md::0", "source": "a.md", "page": None, "snippet": "..."}],
        }


@pytest.fixture
def client():
    app.dependency_overrides[get_settings] = fake_settings
    with TestClient(app) as c:                 # triggers lifespan
        app.state.chain = FakeChain()          # swap in the fake AFTER startup
        yield c
    app.dependency_overrides.clear()


def test_requires_api_key(client):
    r = client.post("/v1/query", json={"question": "hello there"})
    assert r.status_code == 401


def test_query_ok(client):
    r = client.post("/v1/query", json={"question": "hello there"}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 200
    assert r.json()["answer"].startswith("Echo")


def test_validation_error(client):
    r = client.post("/v1/query", json={"question": "x"}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 422
```

```bash
pip install pytest httpx
pytest -q
```

**Three test layers for AI apps:**

These layers are not interchangeable, and skipping any one leaves a different gap. Unit tests catch logic errors in chunking and routing. API tests catch contract and auth mistakes. Evaluation catches quality regressions — a chain can pass every test and still give worse answers after a prompt change. Only the third layer needs a real Gemini key, which is why it belongs on a schedule or a pre-release job rather than in every pull request.

1. **Unit tests** (chunking, formatting, routing logic): fast, deterministic.
2. **API tests** with fakes (above): verify contracts, auth, errors.
3. **Evaluation runs** (golden set against the real system): run on a schedule or before releases. These measure *quality*, not correctness, so track the trend and fail the build on big regressions.

---

## 17. Containerizing with Docker

### 17.1 Why Docker?

Docker matters more for AI services than for many other apps because the dependency tree is unusually fragile: a specific Python version, a particular SDK, and native libraries all have to line up. An image records that entire environment as a build artefact, so the service you tested is the service you deploy.

"Works on my machine" disappears: same Python version, same dependencies, same startup command everywhere. It's also the unit that cloud platforms deploy.

### 17.2 Core concepts

| Term | Meaning |
|---|---|
| **Image** | Read-only template (your app + dependencies) |
| **Container** | A running instance of an image |
| **Layer** | Each Dockerfile instruction creates a cached layer: order matters |
| **Volume** | Persistent storage outside the container's disposable filesystem |
| **Registry** | Where images are stored (Docker Hub, GHCR, ECR…) |

Think of the relationship as image ➔ container ➔ registry: the registry stores the image, Docker runs containers from it, and a volume holds anything that must outlive a container. That last distinction is critical for RAG — the Chroma directory must be a volume, or every redeploy throws away your index and forces a full re-embedding.

### 17.3 `.dockerignore`

This file matters for the same reason `.gitignore` does, plus one more: without it, Docker sends your local `.env`, virtual environment, and test cache into the build context. That is slow, and copying a real `.env` into an image is a security leak. Excluding `.env` here is as important as excluding it from Git.

```
.venv
__pycache__
*.pyc
.git
.env
chroma_data
.test_chroma
tests
.pytest_cache
```

### 17.4 Dockerfile (multi-stage, non-root)

```dockerfile
# ---------- Stage 1: build dependencies ----------
FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install -r requirements.txt

# ---------- Stage 2: runtime ----------
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Non-root user
RUN useradd --create-home --uid 1000 appuser

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app

COPY app ./app
COPY scripts ./scripts

RUN mkdir -p /data/chroma && chown -R appuser:appuser /data /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

**Why each choice matters:**

Read the Dockerfile as two phases. Stage 1 exists only to install dependencies into a clean virtual environment; Stage 2 copies that environment into a minimal runtime image. Everything else — the non-root user, the health check, the environment variables — is about making the running container predictable and safe rather than merely functional.

- **Multi-stage build:** build tools stay out of the final image, so it's smaller and has a reduced attack surface.
- **Copy `requirements.txt` first, then code:** dependency layers are cached, so code edits rebuild in seconds.
- **Non-root user:** limits damage if the app is compromised.
- **No local model:** embeddings and generation are Gemini API calls, so there is nothing to download at build or start time. The image stays small and cold starts are fast.
- **`--host 0.0.0.0`:** required, or the app is unreachable from outside the container.
- **HEALTHCHECK:** orchestrators can detect and restart broken containers.
- **Workers:** each worker is a separate process. With no local model, memory needs are modest; size workers to your expected concurrency and API quota instead.

> This design deliberately keeps the image small: there is no local model and no PyTorch, because both embeddings and generation go through the Gemini API. The trade-off is a network dependency on every embedding and generation call, plus per-token cost — so the caching, timeouts, and right-sizing in §19 are not optional.

### 17.5 Build and run

The `-v rag_chroma:/data/chroma` flag is the piece that makes the deployment stateful. The named volume survives container removal, so you can rebuild and restart the API without re-ingesting the corpus. Run the ingestion job against that same volume before starting the API the first time, or the health check will report an empty store and every answer will be a graceful refusal.

```bash
docker build -t rag-service:1.0 .

docker run --rm -p 8000:8000 \
  --env-file .env \
  -e CHROMA_PATH=/data/chroma \
  -v rag_chroma:/data/chroma \
  rag-service:1.0
```

Ingest data into the volume (one-off job using the same image):

```bash
docker run --rm --env-file .env -e CHROMA_PATH=/data/chroma \
  -v rag_chroma:/data/chroma -v "$(pwd)/data:/app/data:ro" \
  rag-service:1.0 python -m scripts.ingest
```

Useful commands: `docker ps`, `docker logs -f <container>`, `docker exec -it <container> sh`, `docker images`, `docker system prune`.

---

## 18. Docker Compose

Compose turns a list of `docker run` flags into a declarative file, which matters once there is more than one container. The important idea here is that both services share the same named volume: ingestion writes vectors into `chroma_data`, and the API reads from it. Without the shared volume they would each have their own empty database.

Compose describes multi-container setups declaratively.

`docker-compose.yml`
```yaml
services:
  api:
    build: .
    image: rag-service:1.0
    ports:
      - "8000:8000"
    env_file: .env
    environment:
      CHROMA_PATH: /data/chroma
    volumes:
      - chroma_data:/data/chroma
    restart: unless-stopped
    deploy:
      resources:
        limits:
          memory: 1g

  ingest:
    image: rag-service:1.0
    profiles: ["jobs"]            # only runs when explicitly requested
    env_file: .env
    environment:
      CHROMA_PATH: /data/chroma
    volumes:
      - chroma_data:/data/chroma
      - ./data:/app/data:ro
    command: python -m scripts.ingest

volumes:
  chroma_data:
```

```bash
docker compose up --build -d          # start API
docker compose --profile jobs run --rm ingest    # run ingestion job
docker compose logs -f api
docker compose down                   # stop (keeps volume); add -v to delete data
```

**Scaling up later:** replace embedded Chroma with a client/server vector DB (Qdrant, pgvector, Chroma server) as another Compose service. Multiple API replicas can't safely share one embedded file-based DB.

That warning is about write safety, not just convenience. An embedded file-based database assumes a single process owns the files; two containers writing to the same volume can corrupt the index. So the `workers: 2` setting in the Dockerfile is fine — those are processes inside one container sharing one file handle — but scaling to multiple API *containers* requires a real server-backed vector database first.

---

## 19. Production Hardening Checklist

Use this checklist as a review tool, not a to-do list to complete in one sitting. Each section corresponds to a class of failure you have already met in earlier phases, scaled up to a public service. The goal is not to tick every box before deploying anything; it is to know which box you are deliberately leaving unchecked and why.

### Reliability
- [ ] Timeouts on every external call (LLM, vector DB); retries with exponential backoff and jitter
- [ ] Graceful error messages; no stack traces to clients
- [ ] Health endpoint + container healthcheck
- [ ] Hard limits: max input size, max tokens, max agent iterations
- [ ] Fallback behaviour when the LLM provider is down (cached answer, friendly error, secondary model)

### Observability
- [ ] Structured logs with request IDs
- [ ] Trace every LLM call (LangSmith or equivalent) with inputs, outputs, latency, tokens
- [ ] Metrics: request rate, error rate, p50/p95 latency, tokens and cost per request
- [ ] Alerts on error spikes and on cost anomalies
- [ ] Log retrieved chunk IDs and scores so bad answers can be diagnosed later

### Quality
- [ ] Golden-set evaluation in CI; fail on regressions
- [ ] Capture user feedback (👍/👎) and review negatives weekly
- [ ] Version prompts and config; record which version produced which answer
- [ ] Re-index process documented (chunking or embedding-model change = full re-embed)

### Security
- [ ] Secrets in env/secret manager, never in Git or images
- [ ] Auth on all non-health routes; rate limiting
- [ ] Prompt-injection mitigations; read-only tools by default
- [ ] PII policy: what's stored in logs, traces, and vector DB; retention limits
- [ ] Dependencies pinned and scanned (`pip-audit`, Dependabot)
- [ ] Non-root container, minimal base image

### Cost
- [ ] Cache frequent identical queries
- [ ] Right-size the model (e.g. `gemini-2.5-flash` for grading/routing, `gemini-4-hydrogen` for final answers)
- [ ] Cap context size (`k`, chunk size) and conversation history length
- [ ] Budgets and per-user quotas

### CI/CD (simple version)

The pipeline encodes the phase's central value: measure before you ship. Lint and tests catch mechanical errors, but the optional evaluation step is what catches a prompt or chunker change that quietly lowers answer quality. Add that step as soon as you have a golden set — retrofitting quality gates after a regression is much harder.
```
push ➔ lint (ruff) ➔ unit + API tests ➔ build Docker image ➔ (optional: eval run) ➔ push to registry ➔ deploy
```
GitHub Actions is a great place to start.

---

## 20. Deployment Options

The right question is not "what is the best platform?" but "what is the least operations this system needs?". A single VM with Compose forces you to learn reverse proxies and HTTPS yourself; a managed container platform handles those and lets you focus on the application. For a junior portfolio, the managed option usually wins because the reviewer sees a working URL rather than a diagram of your networking setup.

| Option | Best for | Notes |
|---|---|---|
| **Single VM** + Docker Compose (e.g. any cloud VPS) | Learning, small internal tools | Cheapest, you manage updates; add a reverse proxy (Caddy/nginx) for HTTPS |
| **Managed container platforms** (Cloud Run, Azure Container Apps, AWS App Runner/ECS Fargate, Fly.io, Railway, Render) | Most junior-level production deployments | Push image ➔ get HTTPS URL; autoscaling; pay-as-you-go. Use an external vector DB when scaling beyond one instance |
| **Kubernetes** | Larger teams, many services | Powerful but heavy. Learn after you're comfortable with the above |

Typical flow for a managed platform: build the image in CI ➔ push to a registry ➔ deploy with env-var secrets ➔ attach a persistent volume or managed vector DB ➔ set min/max instances ➔ configure health checks.

Notice that this is the same image you built locally — no special production code. That is the payoff of the Dockerfile in §17. The only things that change between environments are configuration and the backing services, which is exactly what the settings object and Compose were designed to isolate.

---

## 21. Capstone Project

The capstone is deliberately the sum of the roadmap rather than a new topic. Every requirement maps to something you built in this phase, and the evaluation in requirement 9 maps back to Phase 4. If you can complete it and explain each decision, you have a defensible claim to junior-level competence rather than a collection of followed tutorials.

**Build and deploy "Company Knowledge Assistant":**

**Functional requirements**
1. Ingest PDFs + Markdown + at least one website (script or job).
2. `POST /v1/query` returns answer + sources (file, page/section, snippet).
3. `POST /v1/query/stream` streams tokens via SSE.
4. LangGraph pipeline with retrieval grading and ≤2 query rewrites, then a graceful "I don't know".
5. Session memory via `session_id` (checkpointer).
6. API-key authentication and request validation.

**Engineering requirements**
7. Config via environment variables; `.env.example` provided.
8. Pytest suite (unit + API tests with a fake chain) running in GitHub Actions.
9. Evaluation script with a ≥40-question golden set; results table in README (retrieval metrics + faithfulness).
10. Multi-stage, non-root Dockerfile; `docker compose up` brings the system up.
11. Structured logging with request IDs; token/cost logging per request.
12. Deployed to a public URL (any managed platform) with a README containing architecture diagram, setup steps, API examples, eval results, known limitations, and a "what I'd do next" section.

**Stretch goals:** hybrid search + reranking; Qdrant/pgvector as a separate service; a minimal chat UI (Streamlit or plain HTML); user feedback endpoint stored in a DB; LangSmith dashboards.

> This capstone, with measured evaluation results and a live URL, is a stronger junior portfolio piece than a dozen tutorial-following notebooks.

The reason is straightforward: a live system with numbers invites specific questions, and being able to answer them demonstrates understanding. "I used a checkpointer and here is why the thread ID is scoped to a session" is a much better interview answer than "I followed a LangGraph tutorial". Keep the README honest about limitations — reviewers notice when known problems are documented rather than hidden.

---

## 22. Junior Interview Questions

Test yourself. If you can answer these with specifics from your own projects, you're ready.

Answering with specifics is the whole test. A memorised definition of RAG proves very little; explaining that *your* recall dropped when you changed the chunker, and how you found out, proves you have actually operated the system. Where a question names a concept, attach it to a decision you made in the capstone — the model you chose for grading, the cap you put on the rewrite loop, the way you debugged a wrong answer from a trace.

**RAG fundamentals**
1. Walk me through a RAG pipeline end to end. Where do most failures originate?
2. How do you choose chunk size and overlap? How would you *prove* your choice?
3. What do Recall@k and MRR tell you? Why might high recall still produce bad answers?
4. How do you reduce hallucinations in a RAG system?
5. When would you use hybrid search or a reranker?

**LangChain / LangGraph**
6. What does LCEL give you over plain Python functions?
7. When would you use a graph/agent instead of a chain? What are the risks?
8. How do you stop an agent from looping forever or running up costs?
9. What is prompt injection, and how does it apply to RAG and agents?

**Deployment**
10. Why load the model and vector store at startup, not per request?
11. What's the difference between `def` and `async def` endpoints in FastAPI, and what happens if you block in an async endpoint?
12. Explain Docker layers and why you copy `requirements.txt` before your source code.
13. How would you handle secrets, rate limits, and logging for a public LLM API?
14. A user reports a wrong answer. Describe how you'd debug it (hint: traces, retrieved chunks, final prompt).
15. How would you detect a quality regression after changing the chunker or the model?

---

## 23. Self-Check Checklist and What's Next

### Self-check

- [ ] I can decide chain vs workflow graph vs agent and justify it.
- [ ] I built a LangGraph workflow with state, conditional edges, and a bounded loop.
- [ ] I can define tools, bound their execution, and treat tool inputs as untrusted.
- [ ] I can explain what a checkpoint is, why checkpoints are grouped into threads, and how `thread_id` changes the lifetime of state.
- [ ] I can turn my Phase 5 RAG chain into a conversational graph whose history is stored by a checkpointer (`add_messages` + `InMemorySaver`/`SqliteSaver`).
- [ ] I derive `thread_id` from verified identity/session and never share a thread between users.
- [ ] I can inspect, replay, and repair a thread with `get_state()`, `get_state_history()` and `update_state()`.
- [ ] I can tell checkpointer short-term thread memory apart from store long-term cross-thread memory.
- [ ] I can pause with `interrupt()`, inspect the pending payload, and resume with `Command(resume=...)`.
- [ ] I put side effects after `interrupt()` (or made them idempotent), because the node restarts from its beginning on resume.
- [ ] I wrote a no-LLM test of the pause/resume protocol and tied the HTTP approval flow to a verified user.
- [ ] My FastAPI service has validation, auth, error handling, request logging, and streaming.
- [ ] I load heavy resources once at startup and avoid blocking the event loop.
- [ ] I wrote API tests that don't call the real LLM.
- [ ] I can write a multi-stage Dockerfile and explain every line.
- [ ] `docker compose up` runs my whole system; data persists in a volume.
- [ ] I deployed it and can show a live URL, an architecture diagram, and evaluation numbers.

### What's next (after the roadmap)

The list below is a map of what lies beyond this course, grouped by which part of the system it improves. Retrieval topics attack answer quality; evaluation topics make quality measurable; vector DB and LLMOps topics handle scale; and the last three are specialised extensions. You do not need all of them — pick the one your capstone's known limitations point at.

1. **Better retrieval:** hybrid search (BM25 + dense), cross-encoder reranking, query decomposition, parent-document retrieval, contextual chunking.
2. **Evaluation at scale:** RAGAS / DeepEval, synthetic test-set generation, online feedback loops, A/B testing prompts and models.
3. **Production vector DBs:** Qdrant, pgvector, Pinecone, Weaviate. Learn filtering, namespaces/multi-tenancy, and index tuning.
4. **LLMOps:** prompt versioning, model gateways, caching layers (semantic caching), cost dashboards, guardrails.
5. **Async/background jobs:** Celery/RQ/Arq or cloud queues for ingestion pipelines.
6. **Multi-agent patterns, MCP (Model Context Protocol) tool servers,** and long-running workflows with durable execution.
7. **Fine-tuning and distillation** for specialised tasks (after you've exhausted retrieval and prompting improvements).
8. **Cloud fundamentals:** IAM, networking basics, managed databases, infrastructure-as-code (Terraform).

A sensible order is to deepen measurement first, then scale the components your measurements implicate. Adding hybrid search before you have a golden set means you cannot tell whether it helped; adding Kubernetes before you have users mostly adds operational work. The same discipline that got you through the earlier phases applies: build the simple version, measure it, and add complexity only when the data asks for it.

> **Remember the thread running through all six phases:** build the simple version by hand, *measure* it, add abstraction only when it earns its place, and ship something real. That mindset is what separates a junior who can follow tutorials from one who can be trusted with production work.

**Previous:** [Phase 5](./phase-5-layering-in-langchain.md)