# TypeScript + React for Python Data Engineers

A project-based course. You will not build todo apps. You will replace
[`front_end/streamlit_script.py`](../front_end/streamlit_script.py) with a real TypeScript/React
frontend, one module at a time, and by the end you will have shipped it.

---

## Who this is for

You write Python professionally. You know pandas, type hints, dataclasses, `Enum`, `async`/`await`,
and HTTP. You have never written TypeScript or React, and JavaScript is a blur of half-remembered
Stack Overflow answers.

Everything here is taught by translation: *you already know this concept in Python, here is its
shape in TypeScript, and here is where the analogy breaks.*

---

## Why this project is a good one to learn on

The existing Streamlit app has an accidental gift buried in it. Look at
[`recommender_system_flow.py:242-250`](../llm_integration/recommender_system_flow.py#L242-L250):

```python
@dataclass
class UIConfig:
    input_type: Optional[str] = None   # "button" | "text" | "dropdown" | "selectbox" | "continue" | "none"
    question: Optional[str] = None
    choices: Optional[List[str]] = None
    placeholder: Optional[str] = None
    dataframe: Optional[List[dict]] = None
    error_message: Optional[str] = None
    is_loading: bool = False
```

Every field is `Optional`, but they are not independently optional. `choices` is meaningful *if and
only if* `input_type` is `"button"`, `"dropdown"`, or `"selectbox"`. `dataframe` only ever appears
with `"selectbox"`. Python's type system cannot express that rule, so
[`streamlit_script.py:117-192`](../front_end/streamlit_script.py#L117-L192) is a chain of `if/elif`
that trusts the invariant and hopes.

TypeScript *can* express that rule, and the compiler enforces it. That single idea — a
**discriminated union** — is the backbone of Module 1, and once it clicks, most of the rest of
TypeScript is downhill. You are learning the language on a problem where it demonstrably beats what
you have.

The second gift: **Streamlit's execution model is a simplified React.** Streamlit reruns your whole
script on every interaction and persists values in `st.session_state`. React reruns a *component
function* when its state changes and persists values in hooks. You already have the mental model;
Module 4 just sharpens its resolution.

---

## What you will build

```
                                    ┌──────────────────────────────────┐
   Browser                          │  FastAPI  (web_app/backend)      │
  ┌────────────────────────┐        │                                  │
  │  React + TypeScript    │        │  POST /api/session      ─┐       │
  │  (web_app/frontend)    │◄─JSON─►│  GET  /api/session/{id} ─┼─► RecommenderWizard
  │                        │        │  POST /api/session/{id}/input    │   (unchanged Python)
  │  Prompt renderer       │        │                          ─┘      │
  │  Session hook          │        └──────────────────────────────────┘
  │  Tables + charts       │                        │
  └────────────────────────┘                        ▼
                                             S3 · Bedrock · Riot API
```

The Python recommendation logic **does not change**. `RecommenderWizard` stays the single source of
truth for the state machine; the frontend renders whatever prompt the server hands it. That is a
deliberate architectural choice, and Module 7 explains why re-implementing the state machine in
TypeScript would be a mistake.

---

## The stack, and why each piece

| Tool | Role | Why this one |
|---|---|---|
| **Vite** | Dev server + bundler | Fast, minimal config. (The repo has an old Create React App attempt on `origin/convert-to-typescript` — CRA is deprecated, we are not using it.) |
| **React 19** | UI library | The industry default. Function components + hooks only. |
| **TypeScript** (strict) | Type system | The whole point. `strict: true` from day one, like `mypy --strict`. |
| **TanStack Query** | Server state | Caching, retries, loading/error states. Removes ~80% of hand-written `useEffect` fetching. |
| **Zod** | Runtime validation | Pydantic for TypeScript. Validates JSON at the network boundary, where the compiler cannot help you. |
| **Tailwind CSS** | Styling | Utility classes; no context-switching to separate stylesheets while learning. |
| **Vitest + React Testing Library** | Tests | pytest-shaped, for components. |
| **FastAPI** | Backend | Pydantic models generate an OpenAPI schema, from which we generate TypeScript types. One source of truth for the contract. |

**Explicitly out of scope**, so you do not go down rabbit holes: class components, Redux, Next.js /
server-side rendering, GraphQL, webpack config, CSS-in-JS. You will meet these in blog posts. You do
not need them for this, and several are actively bad advice in 2026.

---

## Course map

| # | Module | You learn | You ship |
|---|---|---|---|
| 0 | [Setup & the mental model](./00-setup-and-mental-model.md) | Node, npm, Vite, browser vs. process, why a build step exists | A running dev server |
| 1 | [Types: modelling the domain](./01-typescript-types.md) | Primitives, unions, literals, interfaces, discriminated unions, narrowing, `never` | `types/wizard.ts` — the whole domain, typed |
| 2 | [Functions, generics, modules](./02-typescript-functions-generics-modules.md) | Arrow functions, structural typing, generics, utility types, ESM imports | `lib/` helpers ported from `rec_sys_functions.py` |
| 3 | [Components, JSX, props](./03-react-components-jsx-props.md) | Components as functions, JSX, typed props, lists, conditional rendering | Static prompt components |
| 4 | [State & events](./04-react-state-and-events.md) | `useState`, re-render model, immutability, controlled inputs | An interactive wizard on mock data |
| 5 | [Effects & async data](./05-effects-and-async-data.md) | Promises vs. coroutines, `useEffect`, cleanup, StrictMode, `AbortController` | Live data from a real endpoint |
| 6 | [The API contract](./06-api-contract-fastapi.md) | FastAPI + Pydantic, CORS, sessions, OpenAPI → TS codegen | The backend, and generated types |
| 7 | [State architecture](./07-state-architecture-reducer-hooks.md) | `useReducer`, custom hooks, context, server state vs. client state | `useWizard()` — the full flow |
| 8 | [Tables & charts](./08-tables-and-charts.md) | TanStack Table, Recharts, virtualization | Replaces `st.dataframe`, plus cluster visuals |
| 9 | [Styling, forms, validation](./09-styling-forms-validation.md) | Tailwind, accessible forms, Zod at the boundary, error boundaries | A frontend that looks and fails like a product |
| 10 | [Testing & shipping](./10-testing-and-shipping.md) | Vitest, RTL, ESLint, `tsc --noEmit` in CI, production build | A deployable, tested app |

Plus a standing reference: **[Python → TypeScript cheat sheet](./REFERENCE-python-to-typescript.md)**.
Keep it open in a tab.

---

## How to work through it

Each module has the same shape:

1. **Concepts** — the teaching, with Python contrasts.
2. **Build** — the code you add to the project. Type it out; do not copy-paste. Muscle memory is
   the point.
3. **Exercises** — small, with answers at the bottom.
4. **Traps** — the mistakes Python developers reliably make here. Read this section twice.
5. **Checkpoint** — what must work before you move on.

**Do not skip ahead to React.** Modules 1–2 are the ones that make React feel easy instead of
mystifying. Engineers who rush past the type system spend the next three months fighting error
messages they were never taught to read.

### Pacing

| Mode | Duration |
|---|---|
| Full-time (learning is the job) | ~2 weeks |
| Part-time (~8 hrs/week alongside normal work) | ~6 weeks |

One module per sitting for 0–5; Modules 6–10 are larger and may take two.

### Ground rules

- **`strict: true`, always.** Never `// @ts-ignore` to move on. If you cannot type something,
  that is a signal your model of the data is wrong — go fix the model.
- **`any` is a failure, not an escape hatch.** If you genuinely do not know a type, use `unknown`
  and narrow it. `any` switches off the tool you are here to learn.
- **Read the whole error message.** TypeScript errors are verbose but precise, and they are almost
  always right. Module 1 teaches you how to read them.
- **Commit at every checkpoint.** Small commits on a branch; you will want to diff your own
  progress.

---

## Before Module 0

Nothing. Module 0 handles installation — including Node, which is not currently on this machine.
Start there.
