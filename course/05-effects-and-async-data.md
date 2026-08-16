# Module 5 — Effects and async data

**Goal:** understand Promises against your existing knowledge of Python coroutines, learn
`useEffect` and — just as importantly — when *not* to use it, and connect the wizard to a real HTTP
endpoint.

This is the module where the "it's a different machine" reality from Module 0 becomes concrete.

---

## 1. Promises vs. coroutines

You know `async`/`await`. JavaScript's version looks nearly identical and differs in one important
way.

```python
async def fetch_user(name: str) -> dict:
    async with session.get(f"/api/user/{name}") as r:
        return await r.json()
```

```ts
async function fetchUser(name: string): Promise<UserData> {
  const response = await fetch(`/api/user/${name}`);
  return await response.json();
}
```

| Python | JavaScript |
|---|---|
| `async def f()` | `async function f()` |
| coroutine object | `Promise<T>` |
| `await x` | `await x` |
| `asyncio.gather(a, b)` | `Promise.all([a, b])` |
| `asyncio.run(main())` | nothing — there is always a running loop |
| **Lazy**: nothing runs until awaited | **Eager**: starts immediately on creation |

That last row is the real difference. A Python coroutine does nothing until you await it. A
JavaScript Promise begins executing the moment it is created; `await` only waits for the result.

```ts
const a = fetchRole("TOP");     // ← request is already in flight
const b = fetchRole("MIDDLE");  // ← so is this one
const [top, mid] = await Promise.all([a, b]);   // both already running; just wait
```

This is usually convenient. It bites when you create a Promise and forget to await it: the work
happens, errors become unhandled rejections, and nothing tells you. There is no
"coroutine was never awaited" warning.

Also: an `async` function **always** returns a `Promise`, and forgetting `await` gives you the
Promise object rather than the value. TypeScript catches most of these —
`Promise<UserData>` is not assignable to `UserData` — which is one more reason the types earn
their keep.

### `fetch` and its one sharp edge

```ts
const response = await fetch("/api/session");
if (!response.ok) {                                    // ← REQUIRED
  throw new Error(`Request failed: ${response.status}`);
}
const data: unknown = await response.json();
```

**`fetch` does not throw on 4xx or 5xx.** Unlike `requests.raise_for_status()`, a 404 or 500 is a
perfectly successful `fetch` as far as the Promise is concerned — it only rejects on network
failure. You must check `response.ok` yourself, every single time. This is the most common
production bug in beginner frontend code, and it is why you will centralize fetching in one place
below.

Note `const data: unknown`. `response.json()` is typed as `Promise<any>`, and `any` disables
checking downstream (Module 1's trap). Annotating `unknown` forces you to validate or narrow before
use. Module 9 replaces this with Zod, which does it properly.

---

## 2. `useEffect`

An **effect** synchronizes a component with something outside React: the network, a timer, a
subscription, the document title.

```tsx
import { useEffect, useState } from "react";

function ClusterTable({ role }: { role: Role }) {
  const [rows, setRows] = useState<ClusterRow[] | null>(null);

  useEffect(() => {
    let cancelled = false;

    void (async () => {
      const data = await fetchClusters(role);
      if (!cancelled) setRows(data);
    })();

    return () => { cancelled = true; };   // cleanup
  }, [role]);                              // dependency array

  if (!rows) return <LoadingIndicator message="Loading clusters..." />;
  return <table>{/* ... */}</table>;
}
```

Three parts, all significant:

**The setup function** runs *after* the render is committed to the screen — never during. This is
why side effects cannot live in the render body: the body must be pure and may run more than once
before anything is displayed.

**The dependency array** controls when the effect re-runs:

```tsx
useEffect(() => { ... });            // after EVERY render — almost always a bug
useEffect(() => { ... }, []);        // once, on mount
useEffect(() => { ... }, [role]);    // whenever `role` changes
```

Dependencies are compared with `Object.is` — reference equality. Module 2's trap resurfaces here:
an object or array literal in the deps is a new reference every render, so the effect runs every
render. Depend on primitives where you can.

**The cleanup function** runs before the next effect and on unmount. It cancels timers,
unsubscribes, and — as above — prevents a slow response from writing state after the component has
moved on or unmounted.

### StrictMode double-invocation

In development, React 19's `<StrictMode>` mounts every component, unmounts it, and mounts it again.
Your effects run **twice**. This is deliberate: it surfaces missing cleanup immediately rather than
in production.

If your effect double-fires visibly — two identical requests, a doubled counter — the effect has a
bug, not React. Write correct cleanup and the second run becomes harmless. Do not remove
`<StrictMode>`.

---

## 3. When *not* to use `useEffect`

`useEffect` is the most overused hook in React. Most of what beginners put in it should not be
there:

| Instinct | Correct approach |
|---|---|
| "Recompute a value when state changes" | Just compute it during render (Module 4, §5) |
| "Reset state when a prop changes" | Give the component a `key` so React remounts it |
| "Handle a button click" | Put it in the event handler |
| "Transform data for display" | Compute during render; `useMemo` only if measurably slow |
| "Fetch data" | Use TanStack Query (§5 below) |

The rule: **effects are for synchronizing with systems outside React.** If both the cause and the
effect are inside React, you probably want a derived value or an event handler.

The clearest smell is an effect that only calls `setState` based on props or other state. That is a
render-time computation wearing a costume, and it costs you an extra render every time.

---

## 4. Build: the API client

**`src/lib/api.ts`** — one place where fetching happens, with `response.ok` checked once:

```ts
import type { Prompt, SessionResponse } from "@/types/wizard";

const BASE_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });

  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new ApiError(response.status, body || response.statusText);
  }

  return (await response.json()) as T;
}

export const createSession = (): Promise<SessionResponse> =>
  request<SessionResponse>("/api/session", { method: "POST" });

export const getSession = (id: string): Promise<SessionResponse> =>
  request<SessionResponse>(`/api/session/${id}`);

export const submitInput = (id: string, value: string): Promise<SessionResponse> =>
  request<SessionResponse>(`/api/session/${id}/input`, {
    method: "POST",
    body: JSON.stringify({ value }),
  });
```

Points worth noticing:

- `constructor(readonly status: number, ...)` is TypeScript shorthand that declares *and* assigns a
  property in one line — a small ergonomic win over Python's `self.status = status`.
- `import.meta.env.VITE_API_URL` reads a build-time env var. Only `VITE_`-prefixed vars are exposed,
  and — repeating Module 0 — **anything here ships to the browser in plaintext**. The API base URL
  is fine. Credentials are not.
- The `as T` on the last line is the type assertion Module 1 warned about. It is a lie right now;
  we genuinely do not know the server sent a `T`. Module 9 makes it true with Zod. Leave a `TODO`.

### A mock server, so you are not blocked

Module 6 builds the real FastAPI backend. To make progress now, run a stub. Create
`web_app/backend/mock_server.py`:

```python
"""Throwaway stub so the frontend can be built before the real API exists."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uuid

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"],
)

SESSIONS: dict[str, int] = {}

SCRIPT = [
    {"kind": "button", "question": "What is your desired role?",
     "choices": ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]},
    {"kind": "button", "question": "Do you wish to use your own data?", "choices": ["Yes", "No"]},
    {"kind": "text", "question": "Enter your account Username and Tag:", "placeholder": "Username#TAG"},
    {"kind": "results", "recommendations": {
        "similar_playstyle": {
            "title": "Champions played by users with a similar playstyle to yours",
            "champions": ["Ahri", "Orianna", "Syndra"],
            "descriptions": {"Ahri": "Mobile burst mage", "Orianna": "Control mage",
                             "Syndra": "Long-range burst"},
        }
    }},
]

class InputBody(BaseModel):
    value: str

def payload(session_id: str) -> dict:
    return {"sessionId": session_id, "step": "MOCK", "prompt": SCRIPT[SESSIONS[session_id]]}

@app.post("/api/session")
def create() -> dict:
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = 0
    return payload(session_id)

@app.get("/api/session/{session_id}")
def read(session_id: str) -> dict:
    return payload(session_id)

@app.post("/api/session/{session_id}/input")
def submit(session_id: str, body: InputBody) -> dict:
    SESSIONS[session_id] = min(SESSIONS[session_id] + 1, len(SCRIPT) - 1)
    return payload(session_id)
```

```bash
pip install "fastapi[standard]"
fastapi dev web_app/backend/mock_server.py     # serves on :8000
```

**CORS**, since it will confuse you otherwise: the browser refuses cross-origin requests unless the
server explicitly permits them. Your frontend is on `:5173`, your API on `:8000` — different
origins. The `CORSMiddleware` above is the permission. When you see
`blocked by CORS policy` in the console, it is always a *server* configuration issue, never
something you can fix from the frontend.

### Wire it up (the manual way, once)

Rewrite `App.tsx` to use the effect pattern. Do this by hand even though §5 immediately replaces it
— you need to have felt the boilerplate to appreciate what removes it.

```tsx
import { useEffect, useState } from "react";
import { createSession, submitInput, ApiError } from "@/lib/api";
import { PromptRenderer } from "@/components/PromptRenderer";
import type { SessionResponse } from "@/types/wizard";

export function App() {
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isPending, setIsPending] = useState(false);

  useEffect(() => {
    let cancelled = false;
    createSession()
      .then((data) => { if (!cancelled) setSession(data); })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof ApiError ? e.message : "Failed to start session");
      });
    return () => { cancelled = true; };
  }, []);

  async function handleSubmit(value: string) {
    if (!session) return;
    setIsPending(true);
    try {
      setSession(await submitInput(session.sessionId, value));
    } catch (e: unknown) {
      setError(e instanceof ApiError ? e.message : "Request failed");
    } finally {
      setIsPending(false);
    }
  }

  if (error) return <ErrorPanel message={error} onRestart={() => window.location.reload()} />;
  if (!session) return <LoadingIndicator message="Starting session..." />;

  return (
    <main>
      <h1>League Champion Recommender</h1>
      {isPending && <LoadingIndicator message="Working..." />}
      <PromptRenderer prompt={session.prompt} onSubmit={handleSubmit} onRestart={() => {}} />
    </main>
  );
}
```

Count what you had to hand-manage: three pieces of state for one request, a cancellation flag, a
`try/finally`, and manual error narrowing. Now multiply that by every endpoint. That is the
problem TanStack Query solves.

Note `catch (e: unknown)` — TypeScript types caught values as `unknown` because JavaScript permits
throwing anything, not just `Error`. Hence `e instanceof ApiError`. It is stricter than Python's
`except ApiError as e:` and, once you accept it, more honest.

---

## 5. TanStack Query: stop hand-rolling this

```bash
npm install @tanstack/react-query
```

Wrap the app once, in `src/main.tsx`:

```tsx
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

const queryClient = new QueryClient();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
```

Then the entire block above collapses to:

```tsx
import { useMutation, useQuery } from "@tanstack/react-query";

const { data: session, isPending, error } = useQuery({
  queryKey: ["session"],
  queryFn: createSession,
});

const mutation = useMutation({
  mutationFn: (value: string) => submitInput(session!.sessionId, value),
  onSuccess: (updated) => queryClient.setQueryData(["session"], updated),
});
```

You get caching, deduplication, retries with backoff, loading and error states, and cancellation —
none of which you wrote. The distinction it enforces is worth naming explicitly:

- **Server state** — data that lives on the server and is merely cached here. It goes stale, it can
  fail, it needs refetching. TanStack Query owns this.
- **Client state** — data that only exists in the browser: what is typed in a box, which panel is
  open. `useState` owns this.

Nearly every messy React codebase results from managing server state with `useState` and
`useEffect`. Module 7 builds `useWizard()` on top of this properly; for now, get the two queries
working.

---

## Exercises

1. **Feel the 404.** Point `getSession` at a nonexistent ID. Confirm the app does *not* throw, then
   confirm `response.ok` catches it. Now temporarily comment out the `!response.ok` check and see
   what breaks and where. That distance between cause and symptom is the lesson.

2. **Watch StrictMode.** Add `console.log("effect ran")` in the mount effect. Count the logs.
   Explain why two is correct.

3. **Break the deps array.** Change `[]` to `[session]` in the mount effect. Watch the infinite
   loop in the network tab. Explain it in terms of reference equality.

4. **Race condition.** Add `await asyncio.sleep(...)` (or `time.sleep`) to the mock server's submit
   handler. Click two buttons quickly. With the `cancelled` flag removed, observe a stale response
   overwriting a newer one. Restore the flag.

5. Convert the manual `useEffect` version to `useQuery`. Diff the two implementations and count the
   lines and the state variables you deleted.

6. Add an `AbortController` to `request()` so in-flight fetches can be cancelled, and wire it to the
   effect cleanup. (TanStack Query does this for you — do it once by hand to know what it is doing.)

---

## Traps

- **`fetch` does not throw on HTTP errors.** The single most important line in this module.
- **`async` directly on the effect callback.** `useEffect(async () => {...})` returns a Promise
  where React expects a cleanup function. Use an inner async IIFE, or `.then()`.
- **Missing cleanup** → state updates on unmounted components and stale responses winning races.
- **Objects/arrays in the dependency array** are new references every render → infinite loops.
- **Setting state in an effect that depends on that state** → infinite loop. If you are doing this,
  you want a derived value.
- **`catch (e)` gives you `unknown`.** Narrow with `instanceof` before touching `.message`.
- **CORS errors are server-side.** No amount of frontend code fixes them.
- **Secrets in `VITE_*` vars are public.** Stated three times now, because it is the mistake with
  the worst consequences.

---

## Checkpoint

- [ ] The mock FastAPI server runs and the frontend talks to it
- [ ] Clicking through advances the session via real HTTP
- [ ] Errors surface in the UI rather than only the console
- [ ] TanStack Query is installed and at least the session query is converted
- [ ] You can explain server state vs. client state
- [ ] You can explain why `fetch` needs an explicit `response.ok` check

Commit: `git commit -m "Module 5: async data layer against a mock API"`
