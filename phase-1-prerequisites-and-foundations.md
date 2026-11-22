# Phase 1: Prerequisites & Foundations

## Table of Contents

1. [What You Will Learn](#1-what-you-will-learn)
2. [Setting Up Your Workstation](#2-setting-up-your-workstation)
3. [Virtual Environments & Package Management](#3-virtual-environments--package-management)
4. [Python Essentials for AI Work](#4-python-essentials-for-ai-work)
5. [Working With JSON](#5-working-with-json)
6. [Error Handling & Exceptions](#6-error-handling--exceptions)
7. [Logging](#7-logging)
8. [HTTP & APIs: How the Web Talks](#8-http--apis-how-the-web-talks)
9. [The `requests` Library](#9-the-requests-library)
10. [Reading API Documentation](#10-reading-api-documentation)
11. [Managing API Keys Securely](#11-managing-api-keys-securely)
12. [Rate Limits, Retries & Backoff](#12-rate-limits-retries--backoff)
13. [Testing Basics With pytest](#13-testing-basics-with-pytest)
14. [Mini Project: API Toolkit CLI](#14-mini-project-api-toolkit-cli)
15. [Common Mistakes](#15-common-mistakes)
16. [Exercises](#16-exercises)
17. [Phase 1 Checklist & Interview Questions](#17-phase-1-checklist--interview-questions)

---

## 1. What You Will Learn

| Skill | Why an AI engineer needs it |
|---|---|
| Virtual environments | Every AI library has heavy, conflicting dependencies. Isolation prevents "works on my machine". |
| Functions, typing, modules | AI apps are pipelines of small functions (load → chunk → embed → store → query). |
| JSON | LLM APIs send and receive JSON. Models are often asked to *output* JSON. |
| Exceptions | Network calls fail constantly: timeouts, rate limits, bad keys. |
| HTTP & REST | The OpenAI/Anthropic/Gemini SDKs are thin wrappers over HTTP. Understanding HTTP lets you debug anything. |
| API keys & secrets | Leaking a key = someone else spends your money. |
| Retries & rate limits | Production LLM apps hit 429 errors daily. |

**Mental model for this whole roadmap:** An AI application is *normal software* that happens to call a smart API. Weak fundamentals, not weak AI knowledge, are the #1 reason junior AI engineers struggle.

### What "junior-ready" means in this phase

"Junior-ready" here is narrower than "knows everything about AI." It means you can build a small program that talks to an external service, make it survive ordinary failures, keep its credentials out of Git, and explain what you did. Those four abilities transfer to every later phase.

The order of this phase is intentional. Environment and packaging come first because every later exercise installs libraries. Python and JSON come next because they are the vocabulary of AI code and API payloads. Errors, logging, and HTTP come before the LLM material because an LLM call is just an HTTP request that can fail in ways you must recognize.

### How to study this phase

- **Type the examples; don't copy-paste them.** Typing forces you to notice punctuation, imports, and indentation.
- **Break each example on purpose.** Remove a key, misspell a field, use a bad URL. The error message is the lesson.
- **Explain each concept out loud in one sentence.** If you can't, you probably recognize it rather than know it.
- **Do the exercises before moving on.** Reading code feels like progress; writing code is progress.

If a topic already feels solid, skim its prose but still do one exercise from that group. The goal is recall under mild pressure, not familiarity.

---

## 2. Setting Up Your Workstation

### 2.1 Install Python (3.10 or newer; 3.11/3.12 recommended)

**Why the version matters.** Python 3.10 introduced the `X | None` union syntax; 3.9 introduced built-in generics such as `list[str]`. Modern AI libraries increasingly assume 3.10+ and stop publishing wheels for older versions. Choose 3.11 or 3.12 unless a specific library forces otherwise: they are faster and their error messages are noticeably better.

**What `PATH` is.** `PATH` is a list of folders your shell searches, in order, when you type a command. "Add Python to PATH" means the installer puts `python.exe` (and `pip`) in one of those folders so the terminal can find it. If you skip that checkbox on Windows, Python may work in the installer but not in your terminal.

`python`, `python3`, and `py` can point to different installations. On Windows, `py` is the official launcher and can select a version (`py -3.12`). On macOS and Linux, `python3` is usually the system interpreter. When in doubt, ask Python where it lives with `python -c "import sys; print(sys.executable)"`.

Check what you have:

```bash
python --version      # Windows often: python
python3 --version     # macOS/Linux often: python3
```

If missing or too old:

- **Windows:** download from python.org → tick **"Add Python to PATH"** during install.
- **macOS:** `brew install python` (install Homebrew first from brew.sh) or python.org installer.
- **Linux (Debian/Ubuntu):** `sudo apt update && sudo apt install python3 python3-venv python3-pip`

### 2.2 Install a code editor

The editor and the terminal each decide independently which Python to use. The terminal uses whatever is first on `PATH` (usually your activated virtual environment). VS Code uses the interpreter you selected for the workspace. If those two disagree, the terminal can import a package while the editor underlines it as missing, or the Run button can use a different Python than your tests.

Pylance is a static analyzer: it reads your code and type hints without running it. The interpreter is the runtime. Selecting `.venv` tells both tools to agree. Do it once per project, immediately after creating the environment.

**VS Code** (free) + extensions: *Python*, *Pylance*, *Jupyter* (optional).
Set the interpreter: `Ctrl/Cmd+Shift+P` → "Python: Select Interpreter" → pick the one inside your project's `.venv` (after you create it in §3).

### 2.3 Terminal survival kit

A terminal is a text interface to your operating system, and its most important state is the **current working directory**. Every relative path you use is resolved from there. `cd project` moves you down; `cd ..` moves you up; `cd` with no argument usually returns to your home directory.

Two habits prevent most terminal pain:

- **Know where you are before running a command.** `pwd` is cheap; deleting the wrong file is not.
- **Quote paths that contain spaces.** `cd "D:\AI Engineering"` works; `cd D:\AI Engineering` is interpreted as two arguments.

The commands below are not a complete shell course. They are the minimum you need to create a project, move around it, inspect files, and recover when something looks wrong.

You will live in the terminal. Learn these:

| Task | macOS/Linux | Windows (PowerShell) |
|---|---|---|
| Where am I? | `pwd` | `pwd` |
| List files | `ls -la` | `ls` / `dir` |
| Change folder | `cd folder` | `cd folder` |
| Make folder | `mkdir name` | `mkdir name` |
| Show file | `cat file` | `type file` |
| Delete file | `rm file` | `del file` |
| Clear screen | `clear` | `cls` |

### 2.4 Install Git

Git is a snapshot system, not an autosave feature. The workflow has three places: your **working tree** (the files you edit), the **staging area** (what you intend to commit), and the **repository** (the saved history). `git add` moves changes into staging; `git commit` records the staged snapshot with a message. A commit is a checkpoint you can return to, compare against, or publish.

For AI work this matters more than it first appears. Prompts, evaluation datasets, and experiment configs are code-adjacent assets that change constantly. Git lets you answer "what changed between the run that worked and the run that didn't?" and lets you roll back a prompt that made quality worse.

Write commit messages that describe intent (`Add retry with backoff`), not activity (`update`). Small, coherent commits are easier to review and revert than one giant commit at the end of the week.

```bash
git --version
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
```

Minimum Git workflow you must know:

```bash
git init                       # start tracking a folder
git status                     # what changed?
git add .                      # stage changes
git commit -m "Add feature X"  # save a snapshot
git log --oneline              # history
```

Create a free GitHub account; you'll publish your projects there as a portfolio.

### 2.5 Recommended project layout (use it for every project)

Every entry in this layout exists to prevent a specific mistake:

- `src/` separates importable application code from project clutter. `tests/` sits beside it so tests are never shipped as part of the package.
- `__init__.py` marks `src` as a package, which makes `python -m src.main` and absolute imports predictable.
- `.env` holds local secrets and is ignored by Git. `.env.example` is the committed contract that tells the next person which variables they must provide.
- `requirements.txt` records dependencies; `README.md` records how to run the project; `data/` holds sample inputs that are safe to commit.
- `.venv/` is disposable. If it breaks, delete it and recreate it from `requirements.txt`; never treat it as source code.

Use this shape for every project in the roadmap. Consistency means you spend your attention on the new concept, not on remembering where files go.

```
my-project/
├── .venv/                # virtual environment (NOT committed)
├── .env                  # secrets (NOT committed)
├── .env.example          # template of required variables (committed)
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   └── main.py
├── tests/
│   └── test_main.py
└── data/                 # sample files
```

---

## 3. Virtual Environments & Package Management

### 3.1 Why virtual environments?

Without a virtual environment, `pip install` writes packages into the interpreter's global `site-packages` directory. Every project on that machine then shares one dependency set. Project A needs `openai==1.30`, project B needs `openai==1.60`, and Python can only have one version of a package installed at a time. The result is the classic "it works on my machine" failure: your code depends on a state that exists only on your laptop.

A **virtual environment (venv)** is a folder that contains its own Python executable (or a link to one), its own `site-packages`, and its own activation scripts. Packages installed while the environment is active go into that folder, not into the system Python. The base interpreter is still shared, but the dependency set is not.

**What activation actually does.** Activating a venv does not copy Python or change your whole system. It prepends the venv's `bin/` (macOS/Linux) or `Scripts\` (Windows) directory to `PATH` and sets a `VIRTUAL_ENV` variable. From then on, `python` and `pip` in that terminal resolve to the venv. `deactivate` restores the previous `PATH`. This is why the environment is **per terminal session**: opening a new terminal usually means activating again.

AI work makes this urgent because the dependency graph is heavy. A single library can pull in specific versions of `numpy`, `pydantic`, `httpx`, and tokenizers. Isolating projects keeps those transitive dependencies from fighting each other.

### 3.2 Create and activate

`python -m venv .venv` asks the Python you just ran to create a new environment in a folder named `.venv`. The leading dot is a convention that hides the folder on Unix-like systems and signals "tooling, not source." The name is not magic, but `.venv` is what most editors and tutorials expect.

Creating and activating are separate steps. Creating builds the folder; activating tells the current shell to use it. If you create `.venv` but forget to activate, `pip install` will happily install into the global interpreter and you will be back to the original problem.

```bash
mkdir ai-foundations && cd ai-foundations
python -m venv .venv
```

Activate:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows cmd
.venv\Scripts\activate.bat
```

> **PowerShell error about scripts being disabled?** Run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

You'll see `(.venv)` in your prompt. Verify:

```bash
which python        # macOS/Linux  → .../ai-foundations/.venv/bin/python
where python        # Windows
python -c "import sys; print(sys.prefix)"
```

Leave the environment with `deactivate`.

### 3.3 pip essentials

`pip` is the package installer; PyPI (the Python Package Index) is the public registry it downloads from. A package's **distribution name** (what you pass to `pip`) can differ from the **import name** (what you write in code). For example, `pip install python-dotenv` is imported as `import dotenv`. When an import fails after a successful install, check this mismatch first.

Version specifiers control which releases pip may choose:

- `==2.32.3` pins exactly one version. Reproducible, but it will not receive patches automatically.
- `>=2.31,<3` allows compatible updates within a major version.
- `~=2.32.0` allows patch-level updates (`2.32.x`) but not `2.33`.

The `python -m pip` form matters because it runs the `pip` module belonging to the exact Python interpreter you invoked. Plain `pip` might belong to a different installation on `PATH`. When two Pythons exist, this is the difference between installing into the environment you think you are using and installing somewhere else.

```bash
python -m pip install --upgrade pip
pip install requests python-dotenv
pip install "requests==2.32.3"          # exact version
pip install "requests>=2.31,<3"         # range
pip list                                # what's installed
pip show requests                       # details of one package
pip uninstall requests
```

> Always prefer `python -m pip ...` — it guarantees you use the pip of the *active* Python.

### 3.4 Freezing dependencies

`pip freeze` records the **resolved** environment: every package, including transitive dependencies that you never named. That is useful for reproducing a working machine exactly, but it produces a long file that is hard to review and can include OS-specific packages.

A hand-written `requirements.txt` with only direct dependencies and pinned versions is easier to read and maintain. The trade-off is that it does not pin transitive dependencies; two installs months apart can resolve different sub-dependency versions. Real projects often solve this with a lock file: `uv.lock`, `poetry.lock`, or `pip-tools`' compiled output. The lock file records the full resolved graph; the human-written file records intent.

For this phase, start with a short pinned `requirements.txt`. Understand what `pip freeze` does, then adopt a lock-file tool when a project becomes large enough to need one.

```bash
pip freeze > requirements.txt     # snapshot everything (including transitive deps)
pip install -r requirements.txt   # recreate on another machine
```

Better practice for real projects: hand-write a short `requirements.txt` listing only direct dependencies with pinned versions:

```text
requests==2.32.3
python-dotenv==1.0.1
pytest==8.3.3
```

### 3.5 `.gitignore` (create it *before* your first commit)

`.gitignore` is a list of patterns Git pretends do not exist. It keeps generated files, local secrets, and machine-specific state out of commits. Create it before the first commit, because ignoring a file later does not untrack it: once a file is in Git history, `.gitignore` only prevents future changes from being staged.

The entries in the example fall into three groups: generated artifacts (`__pycache__/`, `*.pyc`, `.pytest_cache/`), local state (`.venv/`, `.env`, `.ipynb_checkpoints/`), and project-specific data (`chroma_db/`, which appears in Phase 3). `.DS_Store` is macOS folder metadata and should never reach a repository.

The most important line is `.env`. Committing it is the single most common way beginners leak an API key.

```gitignore
.venv/
__pycache__/
*.pyc
.env
.pytest_cache/
.ipynb_checkpoints/
chroma_db/
.DS_Store
```

### 3.6 Modern alternative: `uv`

`uv` is a fast package installer and resolver written in Rust. It can create virtual environments, install dependencies, and maintain a lock file, often in a fraction of the time `pip` takes. It is not a different Python; it still creates a standard `.venv` that you activate the same way.

The commands look familiar because the concepts are the same. `uv venv` creates the environment; `uv pip install` installs into it. Some teams use `uv run` to execute a command inside the project environment without activating it manually.

Learn plain `venv` and `pip` first. When you understand what activation, resolution, and freezing are doing, `uv` becomes a faster tool rather than a magic command you cannot debug.

`uv` is a very fast package manager that many teams now use.

```bash
pip install uv
uv venv
uv pip install requests
```

Learn plain `venv` + `pip` first; every tool builds on those concepts.

### 3.7 Troubleshooting

Most environment problems are one of four things: you are in the wrong environment, the editor is using a different interpreter, a command is resolving to a different Python, or the environment folder was moved after it was created.

A reliable diagnosis sequence:

1. `which python` (macOS/Linux) or `where python` (Windows) to see what the shell will run.
2. `python -c "import sys; print(sys.prefix)"` to see which environment Python thinks it is in.
3. In VS Code, confirm the selected interpreter path matches that prefix.
4. If the paths disagree, activate the environment again or reselect the interpreter before installing anything else.

Virtual environments contain absolute paths in their activation scripts, so moving or renaming the project folder can break them. Deleting `.venv` and recreating it is faster than repairing it.

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` after installing | Venv not activated, or VS Code uses a different interpreter. |
| `pip` installs to wrong Python | Use `python -m pip`. |
| `externally-managed-environment` error (Linux/macOS) | You're outside a venv. Create & activate one. |
| Venv broke after moving folder | Delete `.venv`, recreate, `pip install -r requirements.txt`. |

---

## 4. Python Essentials for AI Work

The topics below are not a general Python course. They are the subset you will use constantly in Phases 2–6: strings for prompts, collections for documents and messages, functions for pipelines, dataclasses for records, modules for structure, paths for loading files, and `argparse` for small tools. Learn them well enough to write them without looking at a reference.

If any section feels new, write the examples and modify them.

### 4.1 Variables, types, f-strings

Python is dynamically typed: a variable is a name bound to an object, and the object carries the type. `name = "Ada"` binds the name `name` to a string object; later, `name = 42` is legal and rebinds the name to an integer. This flexibility is convenient for scripts and dangerous in large codebases, which is why type hints (§4.4) exist.

`None` is a real object that represents "no value." It is not the same as `0`, `""`, or `False`, although all of those are falsy in a boolean context. When an API field is missing, `None` is usually the honest representation.

f-strings evaluate the expression inside `{}` at runtime and insert its string form. The part after `:` is a format spec: `:.1%` multiplies by 100 and adds a percent sign; `:.2f` rounds to two decimals; `:>10` pads to width 10. This is how you turn raw numbers into readable logs and reports.

```python
name = "Ada"
age = 36
score = 0.92
is_active = True
nothing = None

print(f"{name} is {age} years old, score={score:.1%}")   # Ada is 36 years old, score=92.0%
print(type(name), type(age), type(score))
```

Multi-line prompt templates are everywhere in AI work:

```python
topic = "vector databases"
prompt = f"""You are a helpful tutor.
Explain {topic} to a beginner in 3 bullet points.
"""
print(prompt)
```

### 4.2 Collections

Pick a collection by the question you need to answer. A `list` answers "what is the third item?" and preserves order. A `dict` answers "what is the value for this key?" in roughly constant time. A `set` answers "have I seen this before?" and removes duplicates. A `tuple` answers "these values belong together and should not change," which makes it suitable for fixed records such as coordinates.

**Mutability is the trap.** Assignment does not copy a container; it binds another name to the same object. If `a = [1, 2]` and `b = a`, then `b.append(3)` also changes `a`, because both names point to one list. Use `a.copy()` for a shallow copy, `copy.deepcopy(a)` for nested structures, or rebuild the container when you want independence. This behavior explains many surprising bugs in pipelines that pass lists between functions.

Dictionaries require hashable keys (strings, numbers, tuples), which is why you cannot use a list as a key. `dict.get(key, default)` is the safe read when a key may be absent; `dict[key]` is the assertive read when absence is a bug.

```python
# list: ordered, mutable
docs = ["intro", "setup", "usage"]
docs.append("faq")
print(docs[0], docs[-1], len(docs), docs[1:3])

# dict: key → value (the Python twin of JSON objects)
user = {"name": "Ada", "skills": ["python", "sql"], "address": {"city": "Cairo"}}
print(user["name"])
print(user.get("email", "unknown"))           # safe access with default
user["email"] = "ada@example.com"

# tuple: ordered, immutable;  set: unique items
point = (3, 4)
tags = {"ai", "ml", "ai"}                     # {'ai', 'ml'}
```

Iteration patterns:

```python
for i, doc in enumerate(docs):
    print(i, doc)

for key, value in user.items():
    print(key, "→", value)

# list comprehension: build a list in one line
lengths = [len(d) for d in docs]
long_docs = [d for d in docs if len(d) > 4]

# dict comprehension
index = {d: i for i, d in enumerate(docs)}

# zip: iterate in parallel
ids = ["a", "b"]
texts = ["hello", "world"]
for _id, text in zip(ids, texts):
    print(_id, text)
```

**Comprehensions** are a compact way to transform or filter a sequence. They are not automatically faster than a loop, and a deeply nested comprehension is harder to read than the loop it replaces. Use one when the operation fits in a single readable line; otherwise write the loop.

**`zip`** walks two or more iterables in parallel and stops at the shortest one. That silent truncation is convenient when the lengths are guaranteed to match and dangerous when they are not. If a missing item should be an error, check the lengths first; if it should be padded, use `itertools.zip_longest`.




A function is a named transformation with a clear input and output. Good functions are small enough to test in isolation and named after what they return (`get_temperature`, `clean_text`, `split_batches`), not after how they do it.

**Parameters** are the names in the definition; **arguments** are the values at the call site. Default values make optional behavior explicit, and keyword arguments make call sites readable: `greet("Ada", excited=True)` says more than `greet("Ada", True)`.

One Python-specific trap: default values are evaluated **once**, when the function is defined. A mutable default such as `def add(item, bucket=[])` shares one list across every call. Use `None` as the default and create the container inside the function, or use `field(default_factory=...)` in a dataclass.

Aim to return one value. When you need to return several related values, return a dataclass or a named tuple rather than a bare tuple whose positions callers must remember.

```python
def greet(name: str, excited: bool = False) -> str:
    """Return a greeting for `name`."""
    return f"Hello, {name}{'!' if excited else '.'}"

print(greet("Ada"))
print(greet("Ada", excited=True))
```

Key ideas:

- **Parameters vs arguments**, default values, keyword arguments.
- Return **one thing**; use a tuple/dict/dataclass for multiple values.
- Write **small, single-purpose** functions: `load_pdf()`, `chunk_text()`, `embed()`.

```python
def split_batches(items: list, batch_size: int) -> list[list]:
    """Split a list into batches (you'll use this for embedding APIs)."""
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]

print(split_batches(list(range(7)), 3))   # [[0,1,2],[3,4,5],[6]]
```

`*args` / `**kwargs`:

```python
def call_api(endpoint: str, **params):
    print(endpoint, params)

call_api("/search", q="python", limit=5)
```

`*args` collects extra positional arguments into a tuple; `**kwargs` collects extra keyword arguments into a dict. You will see `**kwargs` in wrappers that forward configuration to an underlying client, and in the retry helper later in this phase.

Use them at API boundaries where the set of options is genuinely open. Do not use them to avoid designing a clear signature: a function that accepts `**kwargs` and silently ignores typos is harder to debug than one that names its parameters.

### 4.4 Type hints

Type hints are metadata for humans and tools. Python does not enforce them at runtime: `def f(x: int) -> str` can still be called with a string, and it will run until something inside fails. The value is earlier feedback: Pylance and mypy can flag mismatches before you run the code, and readers can see the intended contract without reverse-engineering the body.

Annotate boundaries: public functions, data structures that cross module lines, and anything whose shape is not obvious. Local variables usually do not need annotations because the value is right there.

`Optional[dict]` and `dict | None` mean the same thing. The `|` form requires Python 3.10+, which is one reason this phase asks for 3.10 or newer. `list[dict]` says "a list of dictionaries" but not which keys those dictionaries contain; later you will use dataclasses, `TypedDict`, or Pydantic models to express the shape precisely.

```python
from typing import Optional

def find_user(users: list[dict], name: str) -> Optional[dict]:   # or: dict | None
    for u in users:
        if u["name"] == name:
            return u
    return None
```

### 4.5 Dataclasses (clean data containers)

A dataclass is a concise way to define a data container. The decorator generates `__init__`, `__repr__`, and `__eq__` from the annotated fields, so you get readable construction, printing, and comparison without writing boilerplate.

`field(default_factory=dict)` exists because mutable defaults are shared. Writing `metadata: dict = {}` would give every `Chunk` the same dictionary, so appending metadata to one chunk would mutate all of them. `default_factory` calls a function for each new instance and returns a fresh container.

Use dataclasses for records that mainly carry data: chunks, search results, messages, configuration. Use a regular class when behavior and state management dominate. `frozen=True` makes an instance immutable, which is useful for settings and value objects that should not change after validation.

```python
from dataclasses import dataclass, field

@dataclass
class Chunk:
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)

c = Chunk(id="doc1-0", text="Hello", source="doc1.pdf")
print(c)
print(c.text)
```

You'll use this pattern for chunks, search results, and messages.

### 4.6 Modules & imports

A **module** is a `.py` file. A **package** is a directory of modules with an `__init__.py` file (namespace packages can omit it, but explicit packages are easier to reason about). `src/` in this project is a package because it contains `__init__.py`.

Imports are resolved through `sys.path`, a list of directories that depends on how you launched Python. This is why the same import can work in one terminal and fail in another:

- `python src/main.py` puts `src/` on the path, so `from text_utils import clean` works, but `from src.text_utils import clean` may not.
- `python -m src.main` from the project root puts the project root on the path, so `from src.text_utils import clean` works and relative imports inside the package behave predictably.

Prefer running packages with `python -m` from the project root. Inside a package, prefer absolute imports (`from src.text_utils import clean`) for clarity; relative imports (`from .text_utils import clean`) are fine when the package is meant to be moved as a unit. Avoid circular imports by keeping low-level utilities free of dependencies on higher-level modules; if two modules need each other, the shared piece usually belongs in a third module.

Split code across files:

```
src/
├── __init__.py
├── text_utils.py
└── main.py
```

```python
# src/text_utils.py
def clean(text: str) -> str:
    return " ".join(text.split())
```

```python
# src/main.py
from text_utils import clean      # run from inside src/, or use package imports (see below)

print(clean("  hello    world  "))
```

Run as a package from the project root: `python -m src.main` (and use `from src.text_utils import clean`).

Standard library modules to know: `os`, `pathlib`, `json`, `time`, `random`, `logging`, `argparse`, `dataclasses`, `typing`, `hashlib`, `datetime`, `re`, `collections`.

### 4.7 Files & paths (use `pathlib`)

A `Path` is an object that represents a filesystem location; it is not a string with methods bolted on. The `/` operator joins path segments in an OS-aware way, so `data_dir / "notes.txt"` produces the right separators on Windows and Unix. `read_text`, `write_text`, `glob`, `exists`, `mkdir`, and `stat` keep file operations readable and avoid manual string concatenation.

Paths are resolved relative to the **current working directory**, not the directory containing the script. That distinction causes a classic production bug: a script that finds `data/notes.txt` when run from the project root fails when a scheduler or test runner launches it from somewhere else. For files that must live next to the code, anchor them explicitly: `Path(__file__).resolve().parent / "data" / "notes.txt"`.

Always pass `encoding="utf-8"` when reading or writing text. Windows defaults to a locale-specific encoding in some contexts, which can garble non-ASCII text or raise `UnicodeDecodeError` when the same file is read on another machine. Explicit UTF-8 is portable.

```python
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

file = data_dir / "notes.txt"
file.write_text("Line 1\nLine 2\n", encoding="utf-8")

text = file.read_text(encoding="utf-8")
print(text.splitlines())

for p in data_dir.glob("*.txt"):
    print(p.name, p.stat().st_size)
```

### 4.8 Basic classes

A class bundles state (attributes) with behavior (methods). `__init__` initializes a new instance; `self` is the instance the method was called on. `client.url("/v1/models")` passes `client` as `self` automatically, which is why the method can read `self.base_url`.

The `ApiClient` example is a miniature version of every SDK you will use later. It stores a base URL and credentials, builds headers once, and exposes methods that hide URL construction. That is the whole idea behind a client library: keep protocol details in one place so callers can think in terms of operations.

Do not turn every data structure into a class. If the object only holds fields, a dataclass is shorter and gives you useful defaults. If it mainly coordinates behavior around external resources, a class is the right tool.

```python
class ApiClient:
    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

client = ApiClient("https://api.example.com/", "secret")
print(client.url("/v1/models"))
```

### 4.9 Command-line arguments with `argparse`

Command-line arguments are a public interface. `argparse` parses `sys.argv`, validates types, generates `--help`, and exits with a nonzero status when the user provides something invalid. That behavior is worth more than the few lines it costs.

A **positional** argument is required and identified by position (`query`). An **optional** argument starts with `--` and usually has a default (`--limit`). `type=float` converts the string from the shell into a number and produces a clean error if conversion fails.

Keep parsing at the edge of the program. `argparse` turns raw strings into a namespace of typed values; the rest of your code should receive ordinary values, not the parser object. This keeps business logic testable without simulating a command line.

```python
import argparse

parser = argparse.ArgumentParser(description="Demo CLI")
parser.add_argument("query", help="What to search for")
parser.add_argument("--limit", type=int, default=5)
args = parser.parse_args()
print(args.query, args.limit)
```

```bash
python cli.py "vector search" --limit 3
```

---

## 5. Working With JSON

JSON (JavaScript Object Notation) is the universal data format of APIs.

JSON is a **text** format, not a Python object. When you see `{"a": 1}` in a document, that is a string of characters that follows JSON's grammar. Python's `json` module converts between that text and Python objects.

The grammar is deliberately strict: keys and strings use double quotes, there are no comments, no trailing commas, and no `NaN` or `Infinity` in the standard dialect. A payload that looks almost right is invalid, which is why parsing failures are common when a language model writes JSON by hand.

APIs use JSON because it is compact, human-readable, and language-neutral. Every mainstream language can parse it, and its structure maps cleanly onto dictionaries and lists.

| JSON | Python |
|---|---|
| object `{}` | `dict` |
| array `[]` | `list` |
| string | `str` |
| number | `int` / `float` |
| true/false | `True` / `False` |
| null | `None` |

### 5.1 Parse and serialize

The naming is worth memorizing because it trips people up:

- `json.loads(text)` parses a **string** (`s` for string).
- `json.dumps(obj)` serializes an object to a **string**.
- `json.load(file)` and `json.dump(obj, file)` work with **file objects**.

`ensure_ascii=False` keeps non-English characters readable instead of turning them into `\uXXXX` escapes. `indent=2` is for humans reading the output; omit it when sending a payload over the wire, where extra whitespace only adds bytes.

Not every Python object is JSON-serializable. `datetime`, `set`, and arbitrary class instances need explicit conversion (usually to an ISO string, a list, or a dict). If `json.dumps` raises `TypeError`, the message tells you which object it could not encode.

```python
import json

raw = '{"model": "gpt-x", "messages": [{"role": "user", "content": "Hi"}], "temperature": 0.2}'

data = json.loads(raw)             # string → Python   (loads = "load string")
print(data["messages"][0]["content"])

text = json.dumps(data, indent=2, ensure_ascii=False)   # Python → string
print(text)
```

### 5.2 Read/write JSON files

Use `with open(...)` so the file is closed even if writing fails. The mode matters: `"w"` truncates the file and starts fresh; `"a"` appends; `"r"` reads and fails if the file does not exist.

`json.dump` writes incrementally to the file object, while `json.dumps` builds one string in memory. For small config files the difference is irrelevant; for large datasets, streaming with `dump` or `load` avoids holding a giant string.

Read-modify-write cycles are not atomic. If two processes update the same JSON config at once, one update can overwrite the other. For a learning project this is fine; for anything important, write to a temporary file and replace the original atomically.

```python
from pathlib import Path
import json

Path("data").mkdir(exist_ok=True)

with open("data/config.json", "w", encoding="utf-8") as f:
    json.dump({"chunk_size": 500, "overlap": 50}, f, indent=2)

with open("data/config.json", "r", encoding="utf-8") as f:
    config = json.load(f)                # load/dump (no "s") work with files
print(config)
```

### 5.3 Safely navigating nested JSON

The fragile chain `response["choices"][0]["message"]["content"]` encodes a lot of assumptions: `choices` exists, it is non-empty, its first element is a dict, it has `message`, and that has `content`. Any missing link raises `KeyError`, `IndexError`, or `TypeError`, and the traceback points at your line rather than at the API contract that changed.

`dig` turns "walk this path or give me a default" into one reusable helper. It catches the three errors a missing path can produce and returns a predictable value. That is useful for optional fields and for exploratory scripts.

Defensive access is not a substitute for validation. If a field is supposed to be present, silently defaulting to `"N/A"` can hide a broken integration for weeks. For external payloads, validate the shape at the boundary (with Pydantic or `jsonschema` later) and fail loudly when the contract is violated. Use `dig` for genuinely optional data.

The example below shows the fragile chain and the defensive helper:

```python
response = {
    "choices": [
        {"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 3}
}

# Fragile:
content = response["choices"][0]["message"]["content"]

# Defensive helper:
def dig(data, *path, default=None):
    for key in path:
        try:
            data = data[key]
        except (KeyError, IndexError, TypeError):
            return default
    return data

print(dig(response, "choices", 0, "message", "content"))         # Hello!
print(dig(response, "choices", 5, "message", "content", default="N/A"))   # N/A
```

### 5.4 Handling invalid JSON

`json.loads` raises `json.JSONDecodeError`, a subclass of `ValueError`, when the text is not valid JSON. The exception carries `lineno`, `colno`, and `msg`, which are far more useful than a generic "invalid JSON" message. Reporting the position turns a mysterious failure into an actionable one.

Returning `None` is one policy; raising a domain-specific error is another. Choose based on the caller: a parser used at a system boundary should usually raise, because silently returning `None` pushes the failure downstream. A best-effort cleanup script may prefer to log the bad line and continue.

```python
import json

def parse_json_safely(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"Invalid JSON at line {e.lineno}, col {e.colno}: {e.msg}")
        return None

parse_json_safely('{"a": 1,}')     # trailing comma → invalid
```

> **Why this matters later:** when you ask an LLM to "return JSON", it sometimes wraps it in markdown fences or adds commentary. You'll need robust parsing (Phase 2).

### 5.5 JSON Lines (JSONL)

JSON Lines stores one independent JSON value per line. There is no enclosing array and no comma between records, so a reader can process the file one line at a time without loading the whole thing into memory. That property makes JSONL the default format for datasets, logs, and batch API inputs.

The rules are simple: one object per line, no pretty-printing, and a newline after each record. Blank lines should be skipped. If one line is corrupt, you can report the line number and continue; a single syntax error in a giant JSON array makes the whole file unreadable.

Appending is also cheap. Adding a record means adding a line, not rewriting the closing bracket of an array. That is why logs and streaming exports prefer JSONL.

```python
import json

records = [{"id": 1, "text": "foo"}, {"id": 2, "text": "bar"}]

with open("data/records.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open("data/records.jsonl", encoding="utf-8") as f:
    loaded = [json.loads(line) for line in f if line.strip()]
print(loaded)
```

---

## 6. Error Handling & Exceptions

Errors are not an edge case in AI engineering; they are the normal weather. Networks time out, keys expire, providers rate-limit, models return unexpected shapes, and files are missing. The goal is not to prevent every failure. The goal is to fail in a place where you can see it, understand it, and recover deliberately.

### 6.1 Anatomy

Execution enters the `try` block and runs until it finishes or raises. If it raises, Python looks for an `except` clause whose type matches the exception. If one matches, that block runs and execution continues after the whole `try` statement. If none matches, the exception propagates to the caller.

`else` runs only when the `try` block completes without an exception. It exists so you can keep the `try` block small: put only the risky operation inside `try`, and put the success-path work in `else`. `finally` always runs, whether the outcome was success, a handled error, or an unhandled error; it is where cleanup belongs.

The exception object (`e`) carries the message and, for library exceptions, useful attributes such as an HTTP response or a line number. Do not use exceptions for ordinary branching when a simple `if` expresses the same thing; exceptions are for exceptional control flow.

```python
try:
    value = int("abc")
except ValueError as e:
    print("Bad number:", e)
else:
    print("Only runs if no error:", value)
finally:
    print("Always runs (cleanup)")
```

### 6.2 Catch specific exceptions

A bare `except:` catches `BaseException`, which includes `KeyboardInterrupt` and `SystemExit`. That means Ctrl+C may be swallowed, and a program that should stop may keep running. It also hides typos, missing names, and programming errors that you need to see.

`except Exception:` is broader than most people need but at least excludes the process-control exceptions. Prefer the narrowest exception you can actually handle: `json.JSONDecodeError` for parsing, `requests.Timeout` for a slow network, `FileNotFoundError` for a missing file.

If you cannot handle an exception meaningfully, do not catch it. Let it propagate with its traceback. If you catch it to add context, re-raise (`raise`) or chain a new error (§6.4). Never write `except: pass` in production code; it converts a loud failure into a silent one.

```python
# BAD: hides every bug, including typos and KeyboardInterrupt-like issues
try:
    do_something()
except:
    pass

# GOOD: specific and informative
try:
    config = json.loads(text)
except json.JSONDecodeError as e:
    raise ValueError(f"Config file is not valid JSON: {e}") from e
```

Common exceptions: `ValueError`, `TypeError`, `KeyError`, `IndexError`, `FileNotFoundError`, `ConnectionError`, `TimeoutError`, `JSONDecodeError`.

### 6.3 Raising your own

Define a custom exception when callers need to distinguish your failure from a generic one. `ConfigError` says "the configuration is missing or invalid" in a way that `ValueError` cannot. A caller can catch `ConfigError` and print a setup hint while letting unrelated bugs propagate.

Keep the hierarchy shallow and meaningful. One base exception per package plus a few specific subclasses is usually enough. Include the offending value or variable name in the message; "Missing required environment variable: OPENAI_API_KEY" is actionable, "bad config" is not.

```python
class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""

def require_env(name: str) -> str:
    import os
    value = os.getenv(name)
    if not value:
        raise ConfigError(f"Missing required environment variable: {name}")
    return value
```

### 6.4 Exception chaining (`raise ... from e`)

`raise NewError(...) from e` sets `__cause__` on the new exception and tells Python to display the original traceback as the "direct cause" of the new one. That preserves the low-level detail (a socket timeout, a JSON position) while giving callers a domain-level error they can handle.

Without `from e`, Python still shows the original exception as "during handling of the above exception," but the relationship is less explicit. With `from None`, you suppress the original context entirely; use that only when the lower-level error is pure noise to the caller.

The pattern is: catch a low-level error at a boundary, wrap it in an error that describes what the application was trying to do, and chain the original. This is how libraries turn `ConnectionResetError` into `ProviderUnavailableError`.

### 6.5 Context managers

A context manager is an object that defines setup and teardown. `with open(...) as f` calls `f.__enter__()` before the block and `f.__exit__(...)` after it, even if the block raises. That guarantee is why files, network connections, locks, and temporary directories are used with `with`.

You can manage several resources in one statement (`with open(a) as fa, open(b) as fb:`), and you can write your own context manager with `contextlib.contextmanager` when setup and teardown are more complex than a class warrants. The rule is simple: if a resource needs cleanup, it belongs in a `with` block.

`with` guarantees cleanup even if an error occurs:

```python
with open("data/notes.txt", encoding="utf-8") as f:
    text = f.read()
# file is closed automatically
```

### 6.6 Reading a traceback

Python prints tracebacks with the most recent call last. The final line is the exception type and message; the lines above are the call stack that led there, from the outermost caller to the innermost frame. Read the last line first to learn *what* failed, then scan upward for the first frame that belongs to your code to learn *where*.

If the traceback says "The above exception was the direct cause of the following exception," you are looking at a chained error. Read the last cause first, then the outer error, and ask which layer should have handled it.

Do not stop at the message. The line number, the function name, and the local values in the frame usually explain more than the exception text alone.

### 6.7 Fail fast vs. fail gracefully

The question is not "should the program crash?" but "at which boundary should it stop?" **Fail fast** when continuing would produce nonsense: a missing API key, an invalid model name, a config file with the wrong shape. Crashing at startup with a clear message is better than running for an hour and failing on the hundredth request.

**Fail gracefully** when the failure is expected and temporary: a network blip, a 429, a provider outage. Retry with backoff, fall back to a smaller model or a cached answer, and show the user a message that tells them what happened and what to do next.

Translate errors at boundaries. Low-level code raises low-level exceptions; the CLI or HTTP layer catches them, logs the technical detail, and returns a human-readable message. Do not let a raw `KeyError` from a response parser become the user's experience.

- **Fail fast** on programmer errors / invalid config at startup (missing API key).
- **Fail gracefully** on expected runtime failures (network blip): retry, fall back, show a friendly message.

---

## 7. Logging

`print()` is fine for learning; real apps use `logging`.

`print` writes a string to stdout. It has no severity, no timestamp, no source, no destination control, and no way to turn categories of messages on or off. That is fine for a learning script and inadequate for anything you will debug at 2 a.m.

`logging` treats output as a stream of events. A **logger** creates records, a **handler** sends them somewhere (console, file, service), and a **formatter** turns them into text. Levels let you keep detailed diagnostics in the code while showing only important messages in normal operation.

Use `logging.getLogger(__name__)` in each module. The name becomes part of the logger hierarchy, so you can raise or lower verbosity for `src.llm_http` without touching the rest of the application. Call `logging.basicConfig(...)` once, at the entry point, to configure the root logger. Calling it in every module is a common mistake: after the first call, it usually does nothing.

Log messages with `%s` placeholders (`logger.info("Fetched %d documents", 12)`) rather than f-strings. The formatting is deferred until the record is actually emitted, so disabled log levels cost almost nothing.

In AI applications, log the operational facts: request ID, model name, status code, token counts, latency, retry count, and cache hit or miss. Do not log API keys, full prompts containing user data, or raw responses by default. If you need prompt debugging, gate it behind an explicit debug flag and redact sensitive fields.

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

logger.debug("Detailed info for developers")
logger.info("Fetched %d documents", 12)
logger.warning("Rate limit close to threshold")
logger.error("Request failed")

try:
    1 / 0
except ZeroDivisionError:
    logger.exception("Unexpected error")     # includes traceback
```

Levels: `DEBUG < INFO < WARNING < ERROR < CRITICAL`.

> **Never log secrets** (API keys, full user data). Log request IDs, status codes, token counts, and latency instead.

---

## 8. HTTP & APIs: How the Web Talks
### 4.3 Functions

### 8.1 Client–server model

HTTP is a request/response protocol that runs on top of a network connection. The client opens a connection, sends a request, reads a response, and usually closes or reuses the connection. The server does not call the client first.

**Stateless** means the protocol itself does not remember previous requests. Each request must carry everything the server needs to understand it: the URL, the method, the headers (including authentication), and the body. Cookies and sessions are state layered on top by applications, not part of HTTP's memory.

```
┌────────┐   1. HTTP Request      ┌────────┐
│ Client │ ─────────────────────▶ │ Server │
│ (your  │                        │ (e.g.  │
│ Python)│ ◀───────────────────── │ OpenAI)│
└────────┘   2. HTTP Response     └────────┘
```

The client always initiates. Each request is independent (**stateless**) — the server doesn't remember your previous request unless you send the context again. *(This is exactly why LLM chat requires you to resend the conversation history in Phase 2.)*

### 8.2 Anatomy of a request

A request has three parts. The **start line** contains the method, the path, and the HTTP version. The **headers** are key-value metadata: who you are, what format you are sending, what format you accept, and how the connection should behave. The **body** is optional bytes; for APIs it is usually JSON.

Header names are case-insensitive (`Content-Type` and `content-type` are the same header), but values are not. `Content-Type: application/json` tells the server how to parse the body. `Accept: application/json` tells it what you want back. `Authorization: Bearer <token>` proves identity. `User-Agent` identifies the client and is often used for rate-limit policy.

A blank line separates headers from the body. That blank line is not cosmetic; without it, the server cannot tell where metadata ends and content begins.

```
POST /v1/chat/completions HTTP/1.1
Host: api.openai.com
Authorization: Bearer sk-...
Content-Type: application/json

{"model": "...", "messages": [{"role": "user", "content": "Hello"}]}
```

| Part | Meaning |
|---|---|
| **Method** | The verb: what you want to do |
| **URL** | `scheme://host/path?query` e.g. `https://api.example.com/v1/items?limit=10` |
| **Headers** | Metadata: auth, content type, etc. |
| **Body** | Payload (usually JSON for POST/PUT) |

### 8.3 Methods

HTTP methods carry semantics that clients, servers, and proxies rely on. A **safe** method does not intend to change server state. An **idempotent** method has the same effect whether you call it once or five times.

`GET` is safe and idempotent: reading a resource should not create or modify anything. `POST` is neither: it usually creates a resource or triggers an action, and repeating it can create duplicates. `PUT` replaces a resource and is idempotent: sending the same full representation twice leaves the same result. `PATCH` partially updates and may or may not be idempotent depending on the patch. `DELETE` is idempotent in effect: deleting an already-deleted resource may return 404, but the end state is the same.

LLM calls are `POST` because they send a body and trigger a completion. That matters for retries: repeating a generation is usually safe but costs money; repeating a "create order" POST can be harmful, which is why idempotency keys exist (§12.4).

| Method | Purpose | Has body? |
|---|---|---|
| GET | Read data | No |
| POST | Create / trigger an action (LLM calls are POST) | Yes |
| PUT | Replace a resource | Yes |
| PATCH | Partially update | Yes |
| DELETE | Remove | Usually no |

### 8.4 Anatomy of a response

A response mirrors the request: a **status line** (`HTTP/1.1 200 OK`), **headers**, a blank line, and an optional **body**. The status code is the first thing to check; a `200` tells you the body is meaningful, while a `401` or `500` may return an error object with a different shape.

Response headers carry operational metadata. `Content-Type` tells you how to parse the body. `x-ratelimit-remaining-requests` and similar headers tell you how much budget you have left. `Retry-After` tells you how long to wait after a `429` or `503`. `Location` accompanies redirects and `201 Created` responses.

Some responses have no body (`204 No Content`), and some are streamed incrementally (server-sent events). Never assume every response is JSON just because the API usually returns JSON; check the status and the content type.

```
HTTP/1.1 200 OK
Content-Type: application/json
x-ratelimit-remaining-requests: 59

{"id": "...", "choices": [...]}
```

### 8.5 Status codes (memorize the families)

Status codes are grouped by their first digit: `1xx` informational, `2xx` success, `3xx` redirection, `4xx` client error, `5xx` server error. The family tells you who should act.

The distinctions that matter most in practice:

- **401 vs 403:** `401` means "I don't know who you are" (missing or invalid credentials). `403` means "I know who you are, but you are not allowed" (permissions, region, billing, model access).
- **400 vs 422:** both mean the request is unacceptable. `400` usually indicates malformed syntax or a missing required field; `422` usually indicates syntactically valid JSON with semantically invalid values.
- **404:** the URL or model name is wrong, or the resource does not exist. Retrying will not fix it.
- **429:** you exceeded a rate limit or quota. Retrying is appropriate, but only with backoff and respect for `Retry-After`.
- **500/502/503/504:** the server or an upstream dependency failed. These are usually transient, so retry with backoff, but cap the number of attempts.

A `4xx` is generally your fault; a `5xx` is generally the provider's. The exceptions to "don't retry 4xx" are `408` (request timeout) and `429` (rate limit). Even then, do not retry a non-idempotent `POST` unless the API supports idempotency keys.

| Code | Meaning | What to do |
|---|---|---|
| **200** OK | Success | Use the data |
| **201** Created | Resource created | — |
| **400** Bad Request | Your payload is malformed | Fix the request; don't retry |
| **401** Unauthorized | Missing/invalid API key | Check key |
| **403** Forbidden | Key valid but not allowed | Check permissions/region/billing |
| **404** Not Found | Wrong URL/model name | Check docs |
| **408** Timeout | Server waited too long | Retry |
| **422** Unprocessable | Valid JSON, invalid values | Fix the request |
| **429** Too Many Requests | Rate limited | **Retry with backoff** |
| **500/502/503/504** | Server-side problem | **Retry with backoff** |

### 8.6 REST, JSON, and query parameters

REST is an architectural style, not a protocol you can switch on. It models the server as a collection of **resources** identified by URLs and manipulated with standard methods. `/users` is a collection; `/users/42` is one user; `POST /users` creates one; `DELETE /users/42` removes one.

Filters and pagination belong in the **query string**, not in the path: `/users?role=admin&limit=10`. Path segments identify resources; query parameters modify how you want to view them. Query values must be URL-encoded when they contain spaces, `&`, `=`, or non-ASCII characters; `requests` does this for you when you pass a `params` dict.

Not every HTTP API is REST. Many LLM APIs are RPC-style: a single endpoint (`/v1/chat/completions`) that accepts an action-shaped payload. The HTTP mechanics are the same; the resource modeling is not.

### 8.7 Authentication styles

Authentication answers "who are you?"; authorization answers "what may you do?" A bearer token authenticates by possession: whoever holds the token is treated as the user. That is why a leaked key is equivalent to a leaked password.

The three styles you will see are mostly packaging differences. OpenAI uses `Authorization: Bearer <key>`. Anthropic uses `x-api-key` plus a required `anthropic-version` header. Some Google APIs accept `?key=<key>`, which is convenient in a browser and dangerous in production because URLs end up in logs, proxies, and browser history.

Do not build your own auth scheme for production. For learning, a bearer token in a header is enough. Later, OAuth and short-lived tokens reduce the blast radius of a leak.

| Style | Example |
|---|---|
| Bearer token | `Authorization: Bearer <key>` (OpenAI) |
| Custom header | `x-api-key: <key>` (Anthropic) |
| Query param | `?key=<key>` (some Google APIs; avoid—keys end up in logs) |

### 8.8 Try it with `curl` (no Python needed)

`curl` is the ground truth for HTTP. Before you blame Python, reproduce the request in `curl` and compare. If `curl` works and `requests` does not, the difference is almost always the URL, a header, the body encoding, or a proxy.

Useful flags:

- `-i` includes response headers, so you can see status and rate-limit metadata.
- `-v` shows the request line, headers, TLS handshake, and redirects; it is noisy but diagnostic.
- `-X POST` sets the method explicitly.
- `-H "Header: value"` adds a header.
- `-d '{"key": "value"}'` sends a body. With `-H "Content-Type: application/json"` it is treated as JSON.

Quoting differs between shells. On Windows `cmd`, use double quotes around the JSON and escape inner quotes, or put the body in a file and use `-d @body.json`. Git Bash and PowerShell have their own rules. When in doubt, the file form is the most portable.

A keyless public API:

```bash
curl "https://api.open-meteo.com/v1/forecast?latitude=30.04&longitude=31.24&current_weather=true"
```

Verbose mode shows headers and status:

```bash
curl -i "https://api.open-meteo.com/v1/forecast?latitude=30.04&longitude=31.24&current_weather=true"
```

POST with JSON body (generic example against a test echo service):

```bash
curl -X POST https://httpbin.org/post \
  -H "Content-Type: application/json" \
  -d '{"hello": "world"}'
```

### 8.9 Synchronous, asynchronous, and streaming (preview)

**Synchronous** code sends a request and waits. The thread is blocked, so the program does nothing else until the response arrives. That is fine for a CLI and for the examples in this phase.

**Streaming** changes the response handling, not the request. The server sends the body in chunks as they are produced, and the client processes each chunk. Chat UIs use this to show tokens as they appear; it improves perceived latency and avoids buffering a long response.

**Asynchronous** code lets one thread manage many in-flight requests by suspending work while it waits for I/O. That is useful when you need to embed thousands of chunks and each request spends most of its time waiting. It adds real complexity: event loops, `async` and `await`, and libraries that support async. Do not reach for it until a synchronous loop is measurably too slow.

---

## 9. The `requests` Library

`requests` is a high-level HTTP client for Python. It handles connection setup, TLS, redirects, query-string encoding, JSON serialization, and response parsing, so you can focus on the API. It is synchronous: each call blocks until the response arrives.

The library is not magic. Everything it does is HTTP you can reproduce with `curl`. When behavior is surprising, inspect `r.request` (§9.5) and compare it with the docs.

```bash
pip install requests
```

### 9.1 GET with query params

`params` is a dictionary of query parameters. `requests` URL-encodes the keys and values and appends them to the URL, so you do not have to build `?latitude=...&longitude=...` by hand. Booleans become `True` or `False` strings, which is one reason you should check the API docs for the expected representation (`true` vs `True`).

The `timeout` argument is not optional in production. Without it, a stalled server can block the call indefinitely. The value limits connection establishment and each socket read, but it is not a hard cap on total elapsed time; a slow stream can take longer than the timeout in aggregate. You can also pass a `(connect_timeout, read_timeout)` tuple to set the two limits separately.

The response object exposes `status_code`, `headers`, `text` (decoded string), `content` (raw bytes), and `json()` (parsed body). `json()` raises an exception if the body is not valid JSON, so call it only after confirming the status and content type.

```python
import requests

url = "https://api.open-meteo.com/v1/forecast"
params = {"latitude": 30.04, "longitude": 31.24, "current_weather": True}

response = requests.get(url, params=params, timeout=10)

print(response.status_code)           # 200
print(response.headers["Content-Type"])
data = response.json()                # parse JSON body
print(data["current_weather"])
```

> **Always set `timeout`.** Without it, `requests` can hang forever.

### 9.2 POST with JSON

`json=` is the right choice for JSON APIs. `requests` serializes the dictionary, sets `Content-Type: application/json`, and sends the result. You do not need to call `json.dumps` yourself.

`data=` is different: it sends form-encoded data (`a=1&b=2`) when given a dict, or raw bytes when given a string. Using `data=json.dumps(payload)` without setting the content type sends JSON with the wrong header, and many APIs will reject it or misparse it.

Headers passed explicitly are merged with the session and default headers. If you need to remove a default header, set it to `None` rather than deleting it from the dict.

```python
import requests

resp = requests.post(
    "https://httpbin.org/post",
    json={"hello": "world"},        # sets Content-Type + serializes for you
    headers={"X-Demo": "1"},
    timeout=10,
)
print(resp.status_code)
print(resp.json()["json"])
```

### 9.3 `raise_for_status()` and exceptions

`raise_for_status()` inspects the status code and raises `requests.exceptions.HTTPError` for `4xx` and `5xx`. It does **not** retry, and it does **not** raise for `3xx` if redirects are followed automatically. It is a concise way to turn "the server said no" into an exception you can handle.

The exception hierarchy matters for `except` order. `RequestException` is the base class for all `requests` errors. `HTTPError`, `Timeout`, and `ConnectionError` are more specific. Put specific handlers before the base class, or the base class will catch everything first.

`HTTPError` carries the response in `e.response`, which lets you log the status and a truncated body. That detail is often the difference between "request failed" and "the model name is wrong; here is the provider's message."

```python
import requests

try:
    r = requests.get("https://httpbin.org/status/404", timeout=10)
    r.raise_for_status()                    # raises HTTPError for 4xx/5xx
except requests.exceptions.HTTPError as e:
    print("HTTP error:", e, "| status:", e.response.status_code)
except requests.exceptions.Timeout:
    print("Timed out")
except requests.exceptions.ConnectionError:
    print("Network problem")
except requests.exceptions.RequestException as e:   # base class: catch-all for requests
    print("Request failed:", e)
```

### 9.4 Sessions (reuse connections & headers)

A `Session` reuses the underlying TCP connection and TLS session across requests to the same host, which reduces latency for repeated calls. It also persists cookies and default headers, so you can authenticate once and make many requests.

Sessions are not a thread-safety guarantee. If you use threads, give each thread its own session or protect shared state explicitly. For a CLI that makes a handful of calls, one session is convenient. For a long-running service, pool and scope sessions deliberately.

```python
import requests

session = requests.Session()
session.headers.update({"User-Agent": "ai-foundations/1.0"})

for i in range(3):
    r = session.get("https://httpbin.org/get", params={"i": i}, timeout=10)
    print(r.json()["args"])
```

### 9.5 Inspecting what you sent

`r.request` is the `PreparedRequest` that was actually sent: the final URL after query encoding, the headers after merging defaults, and the body after serialization. When an API rejects a request, compare this object with the docs before changing your code.

`r.elapsed` is the time between sending the request and receiving the response headers. Reading the body happens when you access `text`, `content`, or `json()`, so `elapsed` is not a full download-time measure. It is useful for latency logging, but it is not a benchmark: DNS, connection reuse, and server processing all contribute.

Do not log `r.request.headers` wholesale; it may contain your `Authorization` header.

```python
r = requests.get("https://httpbin.org/get", params={"q": "ai"}, timeout=10)
print(r.request.url)
print(r.request.headers)
print(r.elapsed.total_seconds())
```

### 9.6 Pagination (very common)

APIs paginate because returning every record in one response would be slow, expensive, and memory-heavy. The three common schemes are page numbers (`page=1&per_page=100`), offset and limit (`offset=200&limit=100`), and cursors (`cursor=abc123` or `next_cursor`). Cursors are opaque: treat them as tokens, not as values you can compute.

Termination is the part people get wrong. An empty page usually means "done," but some APIs return a short page as the last page, and some return a `next` field that is `null` at the end. Read the docs and choose the condition the API actually guarantees.

Always add a maximum page count or a total-record guard. A bug in the termination condition can otherwise loop forever, burning rate limit and money. Deduplicate by ID when pages can overlap, and add a small delay between pages if the API is strict.

```python
def fetch_all(url: str, page_size: int = 100) -> list[dict]:
    results, page = [], 1
    while True:
        r = requests.get(url, params={"page": page, "per_page": page_size}, timeout=10)
        r.raise_for_status()
        items = r.json()
        if not items:
            break
        results.extend(items)
        page += 1
    return results
```

---

## 10. Reading API Documentation

Documentation is the contract between you and the provider. The skill is not reading every word; it is finding the six or seven facts you need and ignoring the rest until they matter.

A repeatable reading order:

1. **Quickstart** to see the happy path and the base URL.
2. **Authentication** to learn the header name, format, and where to get a key.
3. **The endpoint reference** for the method, path, required parameters, and response schema.
4. **Errors and rate limits** to know which failures are retryable.
5. **Versioning and changelog** to notice deprecations before they break you.

If the provider publishes an OpenAPI or Swagger spec, use it as the source of truth for field names and types. Examples in prose can lag behind the spec.

Knowing how to read docs is a core professional skill. For any endpoint, find:

1. **Base URL** — `https://api.provider.com`
2. **Authentication** — header name & format
3. **Endpoint path & method** — `POST /v1/chat/completions`
4. **Required vs optional parameters** — types, allowed values, defaults
5. **Request example** (curl first, then Python)
6. **Response schema** — field names, nesting
7. **Error codes** & **rate limits**
8. **Versioning & deprecations**

### 10.1 Exercise: Call an LLM endpoint via raw HTTP

Calling the endpoint by hand before using an SDK is a deliberate debugging strategy. The SDK adds convenience and opinionated defaults; when something fails, you need to know which parts are HTTP and which parts are library behavior. A raw call shows you the exact URL, headers, body, status, and response shape.

`os.environ["OPENAI_API_KEY"]` raises `KeyError` immediately if the variable is missing, which is the fail-fast behavior you want at startup. `os.getenv(...)` returns `None` and lets you decide what to do. For required secrets, explicit failure is better than a confusing `401` later.

The error experiments are the most valuable part of this exercise. A wrong key producing `401`, a wrong model producing `404` or `400`, and a missing `messages` field producing `400` teach you to map symptoms to causes. Write the mapping down; you will use it constantly.

Check your provider's current docs for the exact URL and model names, which change often.

```python
# raw_llm_call.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.getenv("LLM_MODEL", "your-model-name-here")   # check provider docs

resp = requests.post(
    "https://api.openai.com/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    },
    json={
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Explain what an API is in one sentence."},
        ],
    },
    timeout=60,
)

print("Status:", resp.status_code)
resp.raise_for_status()
body = resp.json()
print(body["choices"][0]["message"]["content"])
print("Usage:", body["usage"])
```

Deliberately break it and observe errors:

| Experiment | Expected |
|---|---|
| Wrong key | 401 |
| Wrong model name | 404 / 400 |
| Remove `messages` | 400 |
| Misspell the URL | 404 |

Writing down *which status code each mistake produces* builds real debugging intuition.

### 10.2 Same idea, other providers

Providers differ in authentication, endpoint paths, and required fields, but the mental model is identical: POST a JSON body with a model name and messages, receive a JSON response with content and usage. Learn one provider deeply, then map the differences when you need another.

Anthropic requires `max_tokens` and uses a different message format; Gemini uses a different endpoint and request shape. The SDKs hide these differences, but they cannot hide a bad key, a missing field, or a rate limit. The raw HTTP skills transfer.

| Provider | Auth header | Notes |
|---|---|---|
| OpenAI | `Authorization: Bearer` | `/v1/chat/completions`, newer `/v1/responses` |
| Anthropic | `x-api-key` + `anthropic-version` | `/v1/messages`, `max_tokens` required |
| Google Gemini | `x-goog-api-key` | `generateContent` endpoint |

You don't need all three. Pick **one** provider and master it.

---

## 11. Managing API Keys Securely

An API key is a bearer credential: possession is permission. Unlike a password, it is usually sent on every request, often stored in plain text in a local file, and frequently pasted into notebooks and terminals. Treat it as money, because for LLM providers it literally is.

The realistic threats are mundane: committing `.env`, printing headers while debugging, sharing a screenshot of a terminal, pasting a key into a chat, or shipping it in front-end JavaScript. You do not need a sophisticated attacker; you need one accidental `git push`.

### 11.1 Golden rules

The golden rules are all versions of one idea: keep the secret out of anything that is copied, shared, logged, or published. Environment variables are not a security boundary by themselves; they are a way to keep secrets out of source code and out of version control.

The blast radius depends on the provider. A leaked LLM key can run up a bill in minutes. A leaked cloud key can create resources. Use separate keys per project so you can revoke one without breaking everything, set spending limits, and rotate on a schedule or after any suspected exposure.

1. **Never hardcode keys** in source code.
2. **Never commit** keys to Git (bots scan GitHub in seconds).
3. Keep keys in **environment variables**; locally in a `.env` file that is **git-ignored**.
4. Use **separate keys** per project/environment.
5. Set **spending limits/alerts** in the provider dashboard.
6. If a key leaks: **revoke immediately**, create a new one.
7. Never put secrets in front-end code, logs, screenshots, or chat messages.

### 11.2 `.env` + `python-dotenv`

`.env` is a local convenience file: `KEY=value` lines that `python-dotenv` reads into `os.environ`. It is not a production secret manager. In production, use the platform's secret store (environment variables injected by the host, a vault, or a managed secret service).

`load_dotenv()` reads the file relative to the current working directory by default and does **not** override variables that already exist in the environment. That precedence is useful: a deployment can set the real value, and a developer's `.env` only fills the gaps. You can point it at a specific path with `load_dotenv(Path(__file__).parent / ".env")` if the working directory is unreliable.

`.env.example` is the committed contract. It lists every required variable with empty values, so a new contributor knows what to provide without seeing your secrets. If a variable is missing from `.env.example`, it is effectively undocumented.

```bash
pip install python-dotenv
```

`.env` (never committed):

```env
OPENAI_API_KEY=sk-your-real-key
LLM_MODEL=your-model-name
```

`.env.example` (committed; no real values):

```env
OPENAI_API_KEY=
LLM_MODEL=
```

Load in code:

```python
import os
from dotenv import load_dotenv

load_dotenv()                                   # reads .env into os.environ

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
```

### 11.3 A reusable settings module

Scattering `os.getenv` calls across the codebase makes configuration hard to audit: you cannot tell which variables are required until you run every path. A settings module centralizes that knowledge.

`load_settings()` reads all required values, collects the missing ones, and fails once with a complete message. `@dataclass(frozen=True)` gives you a typed object that cannot be mutated after creation, which prevents accidental runtime changes to credentials or timeouts.

Pass the settings object into the functions that need it, or load it once at the entry point. Avoid importing a global settings object from every module in a large application; explicit dependencies are easier to test and reason about.

```python
# src/settings.py
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    llm_model: str
    timeout_seconds: int = 60

def load_settings() -> Settings:
    key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("LLM_MODEL")
    missing = [n for n, v in {"OPENAI_API_KEY": key, "LLM_MODEL": model}.items() if not v]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    return Settings(openai_api_key=key, llm_model=model)
```

### 11.4 Check you haven't leaked anything

`git status` shows what Git would commit. If `.env` appears, stop and fix `.gitignore` before committing. `git check-ignore -v .env` confirms which pattern is ignoring it.

`git log -p` searches the history, including deleted files. That is why "I deleted it later" is not a fix: the key is still in the commit objects, and anyone with the repository can retrieve it. Secret-scanning bots watch public repositories specifically for this pattern.

If a key was committed, assume it is compromised. Revoke it in the provider dashboard first, then create a replacement. Cleaning history with `git filter-repo` or BFG is a second step for repository hygiene, not a substitute for rotation.

```bash
git status                 # .env must NOT appear
git check-ignore -v .env   # confirms it is ignored
git log -p | grep -i "sk-" # search history for key-like strings
```

### 11.5 Cost awareness

LLM providers bill per token, usually with different prices for input and output. A rough estimate is `(input_tokens × input_price + output_tokens × output_price) / 1,000,000` when prices are quoted per million tokens. Input includes your system prompt, conversation history, retrieved documents, and the user message; output includes the generated answer.

The practical controls are simple: use the smallest model that meets quality needs, cap `max_tokens`, keep prompts and retrieved context short, cache repeated requests, and monitor usage in the provider dashboard. A loop over a thousand documents with a long prompt can cost real money even at a low per-token price.

During learning, set a prepaid budget and a hard limit. If you see an unexpected bill, check for retry loops, accidental `while True` pagination, and debug scripts that call the API on every run.

LLM APIs charge per token. During learning:

- Use the cheapest/smallest model that works.
- Set low `max_tokens`.
- Start with a small prepaid budget and a hard cap.
- Don't loop API calls without a counter or limit.

---

## 12. Rate Limits, Retries & Backoff

Distributed systems fail in patterned ways. Some failures are **transient**: a brief network blip, a provider overload, a rate limit that resets in seconds. Others are **permanent**: a bad key, a wrong URL, a malformed request. Retrying a transient failure is correct; retrying a permanent one wastes time and money.

The hard part is distinguishing them and doing it without making the problem worse. That is what backoff, jitter, and bounded retries are for.

### 12.1 What are rate limits?

Providers enforce limits on requests per minute (RPM), tokens per minute (TPM), concurrent requests, and sometimes daily quotas. The limits exist to keep one client from exhausting shared capacity; they are not personal.

When you exceed a limit, the provider usually returns `429 Too Many Requests`, often with a `Retry-After` header and rate-limit headers that tell you which bucket you hit. The correct response is to wait and retry, not to hammer the endpoint harder. If you ignore the signal, the provider may temporarily block you or degrade your service.

Rate limits are also a design constraint. If your workload needs thousands of embeddings, batch them, cache results, and add client-side throttling instead of discovering the limit through errors.

### 12.2 Exponential backoff with jitter

Exponential backoff makes each retry wait longer than the last: 1 second, 2 seconds, 4 seconds, 8 seconds. This gives a struggling service time to recover and reduces the chance that your retries amplify the outage. A cap (`max_delay`) prevents waits from growing without bound.

**Jitter** adds randomness to the delay. If a thousand clients all hit a `429` at the same moment and all retry after exactly one second, they collide again. Randomizing the wait spreads them out. The code below adds up to 0.5 seconds of jitter to each delay.

`Retry-After` is the server's explicit instruction. If it says 12 seconds, waiting 1 second and retrying is not "being persistent"; it is ignoring the protocol. Prefer the header when present, fall back to exponential backoff otherwise.

Retries must be bounded. `max_retries` and `max_delay` keep a bad day from turning into an infinite loop. They also bound the total time a request can take, which matters when a user is waiting.

```python
# src/http_utils.py
import logging
import random
import time
import requests

logger = logging.getLogger(__name__)

RETRY_STATUS = {408, 429, 500, 502, 503, 504}

def request_with_retry(
    method: str,
    url: str,
    *,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    timeout: float = 30.0,
    **kwargs,
) -> requests.Response:
    """Send an HTTP request, retrying transient failures with exponential backoff."""
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            resp = requests.request(method, url, timeout=timeout, **kwargs)

            if resp.status_code not in RETRY_STATUS:
                return resp                                  # success OR a non-retryable error

            # Respect the server's hint if present
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() \
                else min(max_delay, base_delay * (2 ** attempt))
            logger.warning("Status %s on attempt %d; retrying in %.1fs",
                           resp.status_code, attempt + 1, delay)

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last_exc = e
            delay = min(max_delay, base_delay * (2 ** attempt))
            logger.warning("%s on attempt %d; retrying in %.1fs",
                           type(e).__name__, attempt + 1, delay)

        if attempt == max_retries:
            break
        time.sleep(delay + random.uniform(0, 0.5))           # jitter

    if last_exc:
        raise last_exc
    return resp                                              # last (failed) response
```

**Reading the function line by line:**

- `for attempt in range(max_retries + 1)` gives you the initial attempt plus `max_retries` retries. Attempt `0` is not a retry.
- `requests.request(method, url, timeout=timeout, **kwargs)` forwards the caller's `params`, `headers`, `json`, and other options unchanged.
- If the status is not in `RETRY_STATUS`, the function returns immediately. That includes `200` and permanent errors such as `400` or `401`; the caller decides how to handle those.
- For a retryable status, it reads `Retry-After` when it is a plain integer and otherwise computes `base_delay * 2**attempt`, capped at `max_delay`.
- A timeout or connection error is caught, stored in `last_exc`, and retried with the same backoff formula.
- After the final attempt, the loop breaks. If any attempt ended in a timeout or connection error, the most recent such exception is re-raised; otherwise the last response (still a retryable status) is returned so the caller can inspect it.

The function intentionally does not call `raise_for_status()`. Returning the final response lets the caller distinguish "retries exhausted on a 503" from "the network was down," and it keeps the retry helper independent of the API's error semantics. Callers that want exceptions should call `raise_for_status()` themselves.

Known limitations: `Retry-After` can be an HTTP date, not just an integer; the code only handles the integer form. A production helper would parse both, honor `x-ratelimit-reset` headers, and accept a `retry_on` policy so callers can opt into retrying specific `POST` requests.

Test it against a flaky endpoint:

```python
r = request_with_retry("GET", "https://httpbin.org/status/503,200")
print(r.status_code)
```

### 12.3 What NOT to retry

Retrying `400`, `401`, `403`, `404`, or `422` cannot fix the cause: the request is malformed, unauthorized, forbidden, pointed at the wrong resource, or semantically invalid. The fix is to change the request, the credentials, or the configuration.

`408` is a timeout; the server did not receive the complete request in time, so a retry can succeed. `429` is a rate limit; wait and retry. `5xx` is a server-side failure; retry with backoff. `501 Not Implemented` and `505 HTTP Version Not Supported` are `5xx` but usually permanent for your client, so they are not good retry candidates.

For non-idempotent operations, a retry can duplicate an effect. Retry `POST` only when the API documents idempotency support or when the operation is safe to repeat (LLM generation is usually safe but costs money).

### 12.4 Idempotency (concept)

An operation is **idempotent** if repeating it produces the same end state as doing it once. `GET`, `PUT`, and `DELETE` are designed to be idempotent; `POST` is not, because it often means "create a new thing."

In distributed systems, a client may send a request, the server may process it, and the response may be lost. The client cannot tell whether the work happened. Retrying is necessary for reliability, but it risks doing the work twice. An **idempotency key** solves this: the client generates a unique key per logical operation, sends it in a header, and the server records the result. A retry with the same key returns the original result instead of creating a duplicate.

For LLM calls, duplicate generation is usually just wasted money, so idempotency is less critical. For payments, orders, and resource creation, it is essential.

### 12.5 Be a good API citizen

Being a good API citizen is partly etiquette and partly self-interest. If you hammer a shared endpoint, you get rate-limited, throttled, or blocked, and your own application becomes unreliable.

Add a small delay between bulk calls, or better, use a client-side rate limiter that keeps you under the documented limit. Batch requests when the API supports it: one request with 100 items is usually cheaper and faster than 100 requests with one item each. Cache results you have already paid for, keyed by the full request (model, prompt, parameters), and give the cache a sensible expiry.

Caching has privacy and freshness costs. Do not cache responses containing sensitive user data in a shared location, and do not serve stale results when the underlying data changes frequently.

- Add a small delay between bulk calls.
- Batch where the API allows it.
- Cache results you've already paid for (even a simple JSON file).

---

## 13. Testing Basics With pytest

A test is an executable expectation. It documents what the code is supposed to do, protects you when you refactor, and catches regressions that manual clicking misses. Tests are not proof of correctness; they are a safety net for the behaviors you thought to check.

The useful distinction is **unit** versus **integration**. A unit test exercises one function with controlled inputs and no network or filesystem surprises. An integration test exercises several pieces together, sometimes against a real service. Unit tests should be fast and numerous; integration tests should be fewer and closer to reality.

```bash
pip install pytest
```

`src/text_utils.py`:

```python
def clean(text: str) -> str:
    return " ".join(text.split())
```

`tests/test_text_utils.py`:

```python
from src.text_utils import clean

def test_clean_collapses_whitespace():
    assert clean("  hello    world \n") == "hello world"

def test_clean_empty():
    assert clean("") == ""
```

Run: `pytest -v`

`pytest` discovers files named `test_*.py` or `*_test.py`, then functions named `test_*`. Inside a test, a plain `assert` is enough: pytest rewrites the expression to show you the actual and expected values when it fails.

A good test has three parts: **arrange** the inputs and environment, **act** by calling the code, and **assert** the observable result. It should test one behavior, not a sequence of unrelated behaviors, and it should not depend on the order in which other tests run.

Fixtures (functions decorated with `@pytest.fixture`) provide shared setup such as a temporary directory or a configured client. `@pytest.mark.parametrize` runs the same test with several input and output pairs. Both keep tests readable without duplicating setup code.

### Test code that calls APIs *without* calling the API

The functions you most want to test often call the network, which makes tests slow, flaky, and dependent on someone else's service. **Mocking** replaces the external dependency with a controlled stand-in.

`@patch("src.weather.requests.get")` temporarily replaces the `requests.get` attribute that `src.weather` looks up, runs the test, then restores it. The mock's `return_value` mimics the response object your code uses: `status_code`, `json()`, and `raise_for_status()`. Because the mock returns instantly and always returns the same data, the test is fast and deterministic.

The patch target must be **where the object is looked up**, not where it is defined. If `weather.py` does `from requests import get` and calls `get(...)`, patching `requests.get` will not affect it; you would patch `src.weather.get`. This is the most common mocking mistake.

Mock only the boundary. If you mock every internal function, the test verifies your implementation instead of its behavior, and refactoring becomes painful. Assert on the returned result and, when the contract matters, on how the mock was called (`mock_get.assert_called_once_with(...)`).

A minimal mocked test looks like this:

```python
from unittest.mock import patch, Mock
from src.weather import get_temperature

@patch("src.weather.requests.get")
def test_get_temperature(mock_get):
    mock_get.return_value = Mock(status_code=200,
                                 json=lambda: {"current_weather": {"temperature": 31.5}},
                                 raise_for_status=lambda: None)
    assert get_temperature(30.04, 31.24) == 31.5
```

---

## 14. Mini Project: API Toolkit CLI

**Objective:** Combine every skill from this phase in a small, portfolio-ready tool.

Build the project in dependency order: settings and HTTP utilities first, then the two features, then the CLI, then the tests. Each layer should be understandable without the layers above it. The CLI is the **composition root**: it parses user input, calls a function, formats the result, and decides the process exit code. It should contain very little logic of its own.

Data flows in one direction: `cli.py` → `weather.py` or `llm_http.py` → `http_utils.py` → `requests`. `settings.py` is a leaf that both features depend on. When something fails, this shape tells you where to look: a `401` belongs to the key, a `429` belongs to the retry layer, a `KeyError` in the response belongs to the feature module.

**Features**

1. `weather` command → fetches current weather from a free keyless API (Open-Meteo).
2. `ask` command → sends a question to an LLM provider via **raw HTTP** and prints answer + token usage.
3. Secure config via `.env`, retries with backoff, logging, JSON response caching, tests.

### 14.1 Structure

The structure encodes the dependency rules. `http_utils.py` knows nothing about weather or LLMs; it only knows how to send a request and retry. `weather.py` and `llm_http.py` know their endpoints and response shapes. `cli.py` knows the command names and how to print results. `settings.py` knows the environment variables.

That separation is what makes the project testable. You can test `get_temperature` by mocking the HTTP layer, test `ask_llm` by mocking `request_with_retry`, and test argument parsing without making a network call.

```
api-toolkit/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── settings.py        # from §11.3
│   ├── http_utils.py      # from §12.2
│   ├── weather.py
│   ├── llm_http.py
│   └── cli.py
└── tests/
    └── test_weather.py
```

### 14.2 `src/weather.py`

`get_temperature` is deliberately small: build the parameters, send the request through the retry helper, check the status, and extract the one field the caller needs. It does not know about CLI flags, logging configuration, or caching. That focus makes it easy to test and reuse.

The call to `raise_for_status()` after `request_with_retry` is the boundary between "HTTP succeeded but returned an error status" and "the response is usable." The retry helper returns non-retryable errors so the feature can decide what they mean.

```python
import logging
from .http_utils import request_with_retry

logger = logging.getLogger(__name__)
URL = "https://api.open-meteo.com/v1/forecast"

def get_temperature(lat: float, lon: float) -> float:
    resp = request_with_retry(
        "GET", URL,
        params={"latitude": lat, "longitude": lon, "current_weather": True},
    )
    resp.raise_for_status()
    return resp.json()["current_weather"]["temperature"]
```

> For the mock test in §13 to work, `weather.py` should call `requests.get` directly; with `request_with_retry` you would patch `src.weather.request_with_retry` instead. Pick one and keep the test consistent.

### 14.3 `src/llm_http.py`

`ask_llm` shows the shape of every LLM call you will write later: load configuration, build a request with a system message and a user message, send it, check the status, and extract the assistant's content plus usage metadata.

The explicit `if resp.status_code != 200` is a deliberate choice. It surfaces the provider's error body (truncated to 500 characters) instead of raising a generic HTTP error. Provider error messages are often precise ("model not found", "insufficient quota"), and hiding them makes debugging harder.

`body.get("usage", {})` is defensive because usage is metadata; a missing usage block should not crash the program. The answer itself uses direct indexing because a successful chat response must contain it; if it does not, that is a real contract violation worth crashing on.

```python
import logging
from .http_utils import request_with_retry
from .settings import load_settings

logger = logging.getLogger(__name__)

def ask_llm(question: str, system: str = "You are a concise assistant.") -> dict:
    s = load_settings()
    resp = request_with_retry(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {s.openai_api_key}"},
        json={
            "model": s.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
        },
        timeout=s.timeout_seconds,
    )
    if resp.status_code != 200:
        # surface the provider's error message – it is usually very informative
        raise RuntimeError(f"LLM API error {resp.status_code}: {resp.text[:500]}")

    body = resp.json()
    return {
        "answer": body["choices"][0]["message"]["content"],
        "usage": body.get("usage", {}),
    }
```

### 14.4 `src/cli.py`

`argparse` subparsers create a command structure: `toolkit weather ...` and `toolkit ask ...` share one entry point but have different arguments. `required=True` on `add_subparsers` ensures the user must choose a command instead of running the tool with no action.

The `try/except` around the command dispatch is the application boundary. It catches any failure from the features, logs a concise message, and exits with status `1` so scripts and CI can detect failure. The traceback is not shown to the user, but the log line preserves the cause. In a larger application, you would log the full exception at `DEBUG` and show only a friendly message at `INFO`.

`logging.basicConfig` belongs here, at the entry point, not inside the feature modules. That keeps library code reusable and gives the application one place to control format and verbosity.

```python
import argparse
import json
import logging

from .weather import get_temperature
from .llm_http import ask_llm

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

def main() -> None:
    parser = argparse.ArgumentParser(prog="toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    w = sub.add_parser("weather", help="Current temperature")
    w.add_argument("--lat", type=float, required=True)
    w.add_argument("--lon", type=float, required=True)

    a = sub.add_parser("ask", help="Ask an LLM a question")
    a.add_argument("question")

    args = parser.parse_args()

    try:
        if args.command == "weather":
            print(f"{get_temperature(args.lat, args.lon)} °C")
        elif args.command == "ask":
            result = ask_llm(args.question)
            print(result["answer"])
            print("\nTokens:", json.dumps(result["usage"]))
    except Exception as e:
        logging.error("Command failed: %s", e)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
```

Run from the project root:

```bash
python -m src.cli weather --lat 30.04 --lon 31.24
python -m src.cli ask "What is a REST API?"
```

### 14.5 Stretch goals

The stretch goals are where the project becomes portfolio-worthy. A file cache keyed by a hash of the request (model, messages, parameters) proves you understand that LLM calls are expensive and deterministic enough to reuse. Include a timestamp and an expiry so stale answers do not live forever, and never cache errors.

The mocked tests for success, `401`, and `429` exercise the three behaviors that matter: the happy path, a permanent auth failure, and a transient rate limit. That trio shows you can test both outcomes, not just the one where everything works.

The README is part of the deliverable. A stranger should be able to clone the repo, create a venv, install dependencies, copy `.env.example` to `.env`, add a key, and run both commands without reading your source code. If that takes more than five minutes, the README is incomplete.

- Add a simple **file cache** (`cache.json`) keyed by a hash of the question so repeated questions cost nothing.
- Add `--verbose` to switch logging to DEBUG.
- Add `tests/` with mocked HTTP responses for success, 401, and 429.
- Write a README with install, config, and usage sections, and push to GitHub.

**Definition of done:** a stranger can clone your repo, follow the README, and run both commands in under 5 minutes.

---

## 15. Common Mistakes

The mistakes in this table are not random. They cluster around three themes: **state** (which environment, which interpreter, which files are tracked), **trust** (assuming an API response has the shape you expect), and **failure** (retrying the wrong thing or hiding the error). Read the consequence column as the symptom you will actually see, and the fix column as the habit that prevents it.

| Mistake | Consequence | Fix |
|---|---|---|
| Not activating venv | Packages "missing" | Activate + select interpreter |
| Committing `.env` | Leaked key, financial loss | `.gitignore` first; rotate key |
| No `timeout` | Program hangs forever | Always set it |
| Catching bare `except:` | Hidden bugs | Catch specific exceptions |
| Assuming response shape | `KeyError` | Defensive access + read docs |
| Retrying 400/401 | Wasted time/money | Retry only 408/429/5xx |
| Printing secrets in logs | Security incident | Log metadata only |
| Giant functions | Untestable code | Small, single-purpose functions |
| Forgetting `encoding="utf-8"` | Garbled text on Windows | Always specify |

---

## 16. Exercises

Work the exercises in order within each group. They are deliberately small: the point is reps, not project size. If you get stuck, write the smallest version that runs, then improve it. A plain loop that works is better than a clever one-liner you cannot debug.

**Python**
1. Write `word_count(text) -> dict[str, int]` ignoring case and punctuation.
2. Write `batch(items, size)` as a generator using `yield`.
3. Create a `Document` dataclass and a function that loads all `.txt` files from a folder into a list of `Document`.

**JSON**
4. Given a nested API response, write a function that flattens it into `{"a.b.c": value}`.
5. Convert a CSV file to JSONL and back.

**Errors**
6. Write `safe_divide(a, b)` that raises a custom `MathError` with a helpful message.
7. Write a function that reads a JSON config and reports *exactly* what is wrong (missing file, invalid JSON, missing key).

**HTTP**
8. Use `requests` to call a public API (e.g., a public countries or jokes API), print selected fields, and handle failure.
9. Use `httpbin.org/status/429` and `httpbin.org/delay/5` to test your retry function and timeouts.
10. Use `curl -i` and `requests` to inspect headers for the same URL; explain every header you see.

**Security**
11. Intentionally create a repo, add `.env`, run `git status`, then fix with `.gitignore`. Explain why deleting a committed secret isn't enough.

Hints by group:

- **Python:** for `word_count`, normalize case and strip punctuation before splitting; for `batch`, a generator yields one slice at a time and uses `range(0, len(items), size)`; for `Document`, reuse the dataclass pattern from §4.5 and `Path.glob`.
- **JSON:** flattening is a recursive function that carries the current key prefix; CSV-to-JSONL is a `csv.DictReader` plus one `json.dumps` per row.
- **Errors:** `safe_divide` should check `b == 0` and raise `MathError` with both operands in the message; the config reader should distinguish "file missing," "invalid JSON," and "key missing" with separate messages.
- **HTTP:** start with `curl`, then translate to `requests`; for `httpbin.org/delay/5`, set a timeout shorter than 5 seconds and observe `Timeout`; for `429`, observe the retry helper's behavior.
- **Security:** actually run the experiment in a throwaway repo. Seeing `.env` in `git status` is more memorable than reading about it.

Do not look for a single canonical solution. Compare your version with the concepts in this phase: does it have a clear function boundary, specific exceptions, a timeout, and no secrets in code?

**Capstone:** Finish the §14 mini project with caching and tests.

---

## 17. Phase 1 Checklist & Interview Questions

Use the checklist as evidence, not vibes. For each item, point to a file or a command you can run. "I understand venvs" is not evidence; "I deleted `.venv`, recreated it, and reinstalled from `requirements.txt`" is.

For the interview questions, practice a short answer with three parts: the concept, the failure it prevents, and a concrete example from your project. For example, for `timeout`: "It bounds how long a network call can block; without it a stalled server hangs the program; I set `timeout=10` on every `requests` call and handle `Timeout` separately from `HTTPError`."

If you cannot answer a question, that is the next thing to study, not a reason to move on.

### You're ready for Phase 2 if you can…

- [ ] Create, activate, and recreate a virtual environment from `requirements.txt`
- [ ] Explain why venvs exist and what `.gitignore` is for
- [ ] Write typed functions, dataclasses, and multi-file Python projects
- [ ] Parse, build, read, and write JSON and JSONL
- [ ] Use `try/except/else/finally` and custom exceptions properly
- [ ] Explain GET vs POST, headers, body, and status code families
- [ ] Make API calls with `requests` including timeouts and error handling
- [ ] Read API documentation and translate a curl example to Python
- [ ] Store API keys safely using `.env`
- [ ] Implement retry with exponential backoff and jitter
- [ ] Write a few pytest tests, including a mocked HTTP test

### Interview-style questions

1. What problem do virtual environments solve?
2. What does a 429 status mean and how do you handle it?
3. Why is `timeout` important in `requests`?
4. Difference between `json.load` and `json.loads`?
5. What happens if an API key is committed to a public repo, and what do you do?
6. Why are HTTP APIs described as *stateless*, and what implication does this have for chat applications?
7. When should you retry a failed request, and when not?
8. What is exponential backoff and why add jitter?

### Further reading

- Python official tutorial: docs.python.org/3/tutorial
- `requests` documentation: requests.readthedocs.io
- MDN "An overview of HTTP"
- The Twelve-Factor App (config via environment): 12factor.net

---

**Next:** [Phase 2 — Core AI Concepts (Without Frameworks)](./phase-2-core-ai-concepts.md)
