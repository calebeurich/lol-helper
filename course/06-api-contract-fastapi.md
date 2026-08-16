# Module 6 — The API contract

**Goal:** replace the mock server with a real FastAPI backend that wraps the existing
`RecommenderWizard`, and generate TypeScript types from its OpenAPI schema so the contract has one
source of truth.

This module is mostly Python, which is your home turf. The lesson is not FastAPI — it is **API
design as a typed boundary**, and it is the part senior frontend work actually turns on.

---

## 1. The design problem

The Streamlit app calls `wizard.get_ui_config()` and `wizard.submit_input()` as in-process method
calls. Over HTTP you must decide three things.

### Where does the state machine live?

| Option | Verdict |
|---|---|
| **A.** Reimplement `Step`/`WizardState` transitions in TypeScript | ❌ Two copies of a 26-state machine in two languages, drifting apart from week one |
| **B.** Keep the state machine in Python; the client renders whatever prompt it is handed | ✅ One source of truth, and the recommendation math stays next to its data |
| **C.** Hybrid — client owns navigation, server owns computation | ❌ Worst of both; the invariants live nowhere |

**Take B.** The client becomes a *renderer* for a server-driven UI. This is the reason Module 1
modelled `Prompt` as a discriminated union rather than modelling `WizardState`: the frontend never
needs the state, only the current prompt.

This is a real architectural judgement, and worth being able to defend. The wizard's transitions
are entangled with pandas operations, S3 reads, and Bedrock calls that can only run server-side —
[`_compile_user_vector`](../llm_integration/recommender_system_flow.py#L715-L761) picks the *next
step* based on how many rows `extract_vector` returned. You cannot split that in half without
shipping the DataFrames to the browser, which is absurd. When the transition logic and the data are
co-located, the state machine goes where the data is.

### What about the compute steps?

[`streamlit_script.py:38-46`](../front_end/streamlit_script.py#L38-L46) loops while
`wizard.is_compute_step()`. Two options over HTTP:

- **Drive them server-side** inside one request, returning only when the wizard next needs input.
  Simple; the client sees a `loading` prompt only while the HTTP request is in flight. The downside
  is a request that can take 30+ seconds — the Bedrock loop in
  [`find_similar_champions_llm`](../llm_integration/recommender_system_flow.py#L154-L186) makes one
  LLM call *per candidate champion*.
- **Expose each compute step** and let the client poll. More responsive, more moving parts.

Start with the first; it keeps the contract simple. §6 covers what to do when the timeouts start.

### How are sessions identified?

`RecommenderWizard` holds an `S3Cache` full of DataFrames and a boto3 client — expensive to build,
impossible to serialize into a cookie. So: an in-memory dict keyed by session ID, with the ID
returned to the client.

Be honest about what that buys and costs: it works for a single worker process and loses everything
on restart. That is fine for this app now. §6 lists what to change when it is not.

---

## 2. Pydantic models as the contract

Pydantic is the Python analogue of what you did in Module 1, and — usefully — it can express
discriminated unions too.

Create `web_app/backend/schemas.py`:

```python
from typing import Annotated, Literal, Union
from pydantic import BaseModel, Field


class ClusterRow(BaseModel):
    id: str
    tags: str
    description: str


class RecommendationCategory(BaseModel):
    title: str
    champions: list[str]
    descriptions: dict[str, str]


class ButtonPrompt(BaseModel):
    kind: Literal["button"] = "button"
    question: str
    choices: list[str]


class TextPrompt(BaseModel):
    kind: Literal["text"] = "text"
    question: str
    placeholder: str | None = None


class DropdownPrompt(BaseModel):
    kind: Literal["dropdown"] = "dropdown"
    question: str
    choices: list[str]
    placeholder: str | None = None


class SelectboxPrompt(BaseModel):
    kind: Literal["selectbox"] = "selectbox"
    question: str
    choices: list[str]
    rows: list[ClusterRow]


class ContinuePrompt(BaseModel):
    kind: Literal["continue"] = "continue"
    question: str


class LoadingPrompt(BaseModel):
    kind: Literal["loading"] = "loading"
    question: str


class ResultsPrompt(BaseModel):
    kind: Literal["results"] = "results"
    recommendations: dict[str, RecommendationCategory]


class ErrorPrompt(BaseModel):
    kind: Literal["error"] = "error"
    message: str


Prompt = Annotated[
    Union[
        ButtonPrompt, TextPrompt, DropdownPrompt, SelectboxPrompt,
        ContinuePrompt, LoadingPrompt, ResultsPrompt, ErrorPrompt,
    ],
    Field(discriminator="kind"),
]


class SessionResponse(BaseModel):
    sessionId: str
    step: str
    prompt: Prompt


class InputRequest(BaseModel):
    value: str
```

`Field(discriminator="kind")` is Pydantic's discriminated union — the same idea as Module 1's, and
it makes both validation and the generated OpenAPI schema precise. This is the closest Python gets
to what TypeScript does natively, and it is worth knowing it exists.

> **Naming.** `sessionId`, not `session_id`. Python is snake_case, JavaScript is camelCase, and
> something must give at the boundary. Choosing camelCase on the wire keeps the frontend idiomatic
> and confines the awkwardness to these model definitions. (The alternative — Pydantic's
> `alias_generator=to_camel` — is cleaner at scale; the repo already has a
> [`camel_to_snake_script.py`](../misc/camel_to_snake_script.py), so this seam is a known one here.)

---

## 3. Translating `UIConfig` → `Prompt`

The adapter, `web_app/backend/adapters.py`. This is where the Module 1 argument gets settled in
code: a function that takes the loosely-typed dataclass and returns a precisely-typed variant,
failing loudly if the invariants do not hold.

```python
from llm_integration.recommender_system_flow import RecommenderWizard, Step, UIConfig
from .schemas import (
    ButtonPrompt, ContinuePrompt, DropdownPrompt, ErrorPrompt, LoadingPrompt,
    Prompt, ResultsPrompt, SelectboxPrompt, TextPrompt,
)


def to_prompt(wizard: RecommenderWizard, config: UIConfig) -> Prompt:
    state = wizard.state

    if state.current_step is Step.SHOW_RECOMMENDATIONS:
        return ResultsPrompt(recommendations=state.recommendations or {})

    if state.current_step is Step.ERROR:
        return ErrorPrompt(message=state.error_message or "An error occurred.")

    if config.is_loading:
        return LoadingPrompt(question=config.question or "Processing...")

    question = config.question or ""

    match config.input_type:
        case "button":
            if not config.choices:
                raise ValueError(f"{state.current_step.name}: button prompt without choices")
            return ButtonPrompt(question=question, choices=list(config.choices))
        case "text":
            return TextPrompt(question=question, placeholder=config.placeholder)
        case "dropdown":
            return DropdownPrompt(
                question=question, choices=list(config.choices or []),
                placeholder=config.placeholder,
            )
        case "selectbox":
            return SelectboxPrompt(
                question=question,
                choices=list(config.choices or []),
                rows=[
                    {"id": str(r.get("id", "")), "tags": str(r.get("tags", "")),
                     "description": str(r.get("description", ""))}
                    for r in (config.dataframe or [])
                ],
            )
        case "continue":
            return ContinuePrompt(question=question)
        case _:
            return ErrorPrompt(message=f"Unhandled input type: {config.input_type}")
```

That `raise ValueError` on a button prompt with no choices is the point of the whole module. It
makes the invariant from Module 1 — *`choices` is required when `input_type == "button"`* —
**executable**. Remember the latent bug at
[`recommender_system_flow.py:357`](../llm_integration/recommender_system_flow.py#L357), where
`ASK_QUEUE_TYPE` passes `choices=self.state.valid_queues`, an `Optional[List[str]]`? This adapter
converts that from "mysterious `TypeError` in the UI layer" into "loud, named failure at the API
boundary." Cheap, and it will save someone a debugging session.

---

## 4. The routes

`web_app/backend/app.py`:

```python
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from llm_integration.recommender_system_flow import RecommenderWizard, S3Cache, WizardState
from .adapters import to_prompt
from .schemas import InputRequest, SessionResponse

app = FastAPI(title="LoL Helper API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store. Single worker only — see §6.
SESSIONS: dict[str, RecommenderWizard] = {}


def get_wizard(session_id: str) -> RecommenderWizard:
    wizard = SESSIONS.get(session_id)
    if wizard is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    return wizard


def advance(wizard: RecommenderWizard) -> None:
    """Run compute steps until the wizard needs input again.

    Mirrors run_compute_steps() in the Streamlit app, with a hard iteration cap so a
    transition bug becomes a 500 instead of a hung worker.
    """
    for _ in range(50):
        if not wizard.is_compute_step() or wizard.is_done():
            return
        wizard.process_compute_step()
    raise HTTPException(status_code=500, detail="Wizard exceeded compute step limit")


def respond(session_id: str, wizard: RecommenderWizard) -> SessionResponse:
    return SessionResponse(
        sessionId=session_id,
        step=wizard.state.current_step.name,
        prompt=to_prompt(wizard, wizard.get_ui_config()),
    )


@app.post("/api/session", response_model=SessionResponse)
def create_session() -> SessionResponse:
    session_id = str(uuid.uuid4())
    wizard = RecommenderWizard(state=WizardState(), cache=S3Cache())
    SESSIONS[session_id] = wizard
    advance(wizard)
    return respond(session_id, wizard)


@app.get("/api/session/{session_id}", response_model=SessionResponse)
def read_session(session_id: str) -> SessionResponse:
    return respond(session_id, get_wizard(session_id))


@app.post("/api/session/{session_id}/input", response_model=SessionResponse)
def submit_input(session_id: str, body: InputRequest) -> SessionResponse:
    wizard = get_wizard(session_id)
    wizard.submit_input(body.value)
    advance(wizard)
    return respond(session_id, wizard)


@app.delete("/api/session/{session_id}", status_code=204)
def delete_session(session_id: str) -> None:
    SESSIONS.pop(session_id, None)
```

Compare `advance()` to the Streamlit loop at
[`streamlit_script.py:38-46`](../front_end/streamlit_script.py#L38-L46). Same logic, plus a
bound — because `while` loops driven by a state machine you are actively editing are how servers
hang. The Streamlit version has no such guard; a transition bug there spins forever.

Run it:

```bash
pip install "fastapi[standard]"
fastapi dev web_app/backend/app.py
```

Open `http://localhost:8000/docs` for the auto-generated interactive docs. Click through the wizard
there before touching the frontend — verifying the API alone is a habit worth forming, and it
separates "the backend is wrong" from "the frontend is wrong" permanently.

> Add `fastapi[standard]` to `web_app/backend/requirements.txt`. The file currently pins Flask,
> which the old CRA-era attempt used; FastAPI earns its place here specifically because of the
> OpenAPI generation in §5.

---

## 5. Generate the TypeScript types

Here is the payoff. FastAPI publishes an OpenAPI schema at `/openapi.json`; you generate TypeScript
from it, so the frontend types are *derived* from the backend rather than maintained in parallel.

```bash
cd web_app/frontend
npm install -D openapi-typescript
npx openapi-typescript http://localhost:8000/openapi.json -o src/types/api.generated.ts
```

Add a script:

```json
{
  "scripts": {
    "generate:api": "openapi-typescript http://localhost:8000/openapi.json -o src/types/api.generated.ts"
  }
}
```

Then re-export the generated types under your own names, so the rest of the app is insulated from
the generator's naming:

```ts
// src/types/wizard.ts
import type { components } from "./api.generated";

export type Prompt = components["schemas"]["Prompt"];
export type SessionResponse = components["schemas"]["SessionResponse"];
export type RecommendationCategory = components["schemas"]["RecommendationCategory"];
```

Now change `ButtonPrompt.choices` in `schemas.py`, regenerate, and `npm run typecheck` tells you
every frontend file that must change. **A contract change becomes a compile error instead of a
production incident.** That is the highest-leverage thing in this course, and it exists precisely
because you took the time to model the domain properly in Module 1.

Keep your hand-written `Role`, `ROLES`, `assertNever`, and the prompt helpers — those are frontend
concerns. Only the wire types are generated.

> **Commit the generated file.** It should be reviewable in diffs, and CI should not need a running
> backend to typecheck. Add a CI check that regenerating produces no diff (Module 10).

---

## 6. Honest limitations

You should be able to state these without being asked. Every one is a deliberate trade, not an
oversight:

| Limitation | Why it is acceptable now | What to do later |
|---|---|---|
| Sessions in a process-local dict | Single dev worker; the wizard holds unpicklable boto3 clients and DataFrames | Redis for the serializable state; keep the `S3Cache` process-local and shared |
| No session expiry — `SESSIONS` grows forever | Short-lived dev process | TTL sweep, or `cachetools.TTLCache` |
| Multiple workers break sessions | `fastapi dev` is single-process | Sticky sessions, or externalized state |
| Long requests on LLM steps | Bedrock loop is one call per candidate | Return `loading` immediately + poll; or batch the LLM scoring into one call |
| `CORSMiddleware` allows only localhost:5173 | Correct for dev | Real origin list from config; never `allow_origins=["*"]` with credentials |
| Blocking pandas/boto3 in `def` handlers | FastAPI runs `def` handlers in a threadpool, so it does not block the loop | Fine as is — but do **not** change them to `async def`, which would block the event loop |

That last row is a genuine trap and worth internalizing: in FastAPI, a plain `def` handler is
offloaded to a threadpool, while an `async def` handler runs on the event loop. Putting blocking
pandas or boto3 work inside `async def` stalls every concurrent request. Since all the wizard code
is synchronous and blocking, `def` is the correct choice here.

---

## Exercises

1. Click the whole wizard through `/docs` without the frontend. Note which steps are slow and which
   fail — this tells you where the frontend needs real loading and error states.

2. Delete `choices` from a `ButtonPrompt` construction in `adapters.py`. Confirm Pydantic rejects it
   at construction, not at serialization. Compare with what the Streamlit version would have done.

3. Run the codegen, then rename `ClusterRow.tags` to `semanticTags` in `schemas.py`. Regenerate and
   run `npm run typecheck`. Count the errors, fix them, and appreciate that none of this required
   you to remember where `tags` was used.

4. Add `GET /api/session/{id}/history` returning the answers so far. You will need to record them —
   note that `WizardState` does not currently track history. Decide whether to add it to
   `WizardState` or to keep it in the API layer, and justify the choice.

5. Add a `sessionCreatedAt` timestamp and a background sweep that deletes sessions older than an
   hour. Then decide: should the frontend be told a session expired via a 404 or a `kind: "error"`
   prompt? Argue for one. (There is a defensible answer either way; what matters is that the client
   can distinguish "expired, start over" from "broken, show an error".)

---

## Traps

- **CORS is server-side.** `allow_origins=["*"]` combined with `allow_credentials=True` is rejected
  by browsers and is a security smell besides. List real origins.
- **snake_case leaking to the frontend.** Decide the convention once, at the boundary, and enforce
  it in the schemas.
- **`response_model` is not decoration** — it is what makes the OpenAPI schema accurate, and hence
  the generated types correct. Always set it.
- **Do not hand-edit `api.generated.ts`.** It is regenerated. Put your own types elsewhere.
- **Do not make the wizard handlers `async def`.** Blocking pandas/boto3 work belongs in the
  threadpool.
- **Do not let the frontend reconstruct state-machine logic.** The moment you write
  `if (step === "ASK_MATH_OPT_SCOPE")` in TypeScript, you have started maintaining a second copy.
  The client renders prompts; it does not know the flow.

---

## Checkpoint

- [ ] `fastapi dev web_app/backend/app.py` serves the real wizard
- [ ] `/docs` lets you complete a full recommendation run
- [ ] `npm run generate:api` produces `src/types/api.generated.ts`
- [ ] `src/types/wizard.ts` re-exports the generated wire types
- [ ] The frontend from Module 5 works against the real backend
- [ ] You can explain why the state machine stayed in Python

Commit: `git commit -m "Module 6: FastAPI wizard API with generated TS types"`
