# Module 7 — State architecture

**Goal:** learn `useReducer`, custom hooks, and context, then use them to build `useWizard()` — the
one hook the whole app talks to. Along the way, learn where state *belongs*, which is the actual
senior skill here.

---

## 1. The three kinds of state

Most React confusion comes from treating all state the same. It is not:

| Kind | Lives where | Owned by | In this app |
|---|---|---|---|
| **Server state** | On the server; cached here | TanStack Query | The session, the current prompt, recommendations |
| **Client UI state** | Only in the browser | `useState` / `useReducer` | Draft text, expanded panels, table sort order |
| **URL state** | The address bar | Router / `URLSearchParams` | `?session=abc123`, deep links |

Get the classification right and the code writes itself. Get it wrong and you will hand-synchronize
things that should never have been two things.

**The rule for this project:** the wizard's *flow* is server state (Module 6 settled that). The
client owns only what has not been submitted yet, plus presentation.

That means `useReducer` here is not managing the state machine — it is managing local UI concerns.
Understanding *why* matters more than the hook itself.

---

## 2. `useReducer`

When several pieces of state change together according to fixed rules, `useState` scattered across
a component stops scaling. `useReducer` centralizes the transitions.

```tsx
import { useReducer } from "react";

interface UiState {
  draft: string;
  showDebug: boolean;
  banner: string | null;
}

type UiAction =
  | { type: "draftChanged"; value: string }
  | { type: "draftCleared" }
  | { type: "debugToggled" }
  | { type: "bannerShown"; message: string }
  | { type: "bannerDismissed" };

function uiReducer(state: UiState, action: UiAction): UiState {
  switch (action.type) {
    case "draftChanged":
      return { ...state, draft: action.value };
    case "draftCleared":
      return { ...state, draft: "" };
    case "debugToggled":
      return { ...state, showDebug: !state.showDebug };
    case "bannerShown":
      return { ...state, banner: action.message };
    case "bannerDismissed":
      return { ...state, banner: null };
    default:
      return assertNever(action);
  }
}

const [ui, dispatch] = useReducer(uiReducer, { draft: "", showDebug: false, banner: null });

dispatch({ type: "draftChanged", value: "Faker#KR1" });
```

Everything here is Module 1 again: `UiAction` is a discriminated union, the reducer switches on the
discriminant, and `assertNever` guarantees exhaustiveness. Add an action and forget to handle it and
the build fails. This is the same shape as
[`submit_input`](../llm_integration/recommender_system_flow.py#L494-L573) — a function from
`(state, input) → newState` — except the compiler checks it.

**A reducer must be a pure function.** No fetching, no mutation, no `Date.now()`. Given the same
state and action it must return the same result. Side effects go in event handlers or effects. If
you have done any Spark or functional data work, this is the familiar discipline of separating
transformation from I/O.

### `useState` or `useReducer`?

- One independent value → `useState`.
- Several values that change together, or transitions with rules worth naming → `useReducer`.
- Next state depends on previous in nontrivial ways → `useReducer`.

Do not convert everything. A single boolean in a reducer is ceremony.

---

## 3. Custom hooks

A custom hook is **a function whose name starts with `use` and that calls other hooks.** That is
the entire definition. It is how you extract stateful logic for reuse — the same instinct as pulling
a helper out of a script, applied to logic that has state.

```tsx
function useDebounced<T>(value: T, delayMs = 300): T {
  const [debounced, setDebounced] = useState(value);

  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);

  return debounced;
}
```

Two rules, both enforced by ESLint:

1. **The name must begin with `use`.** That is how the linter knows to apply hook rules.
2. **Hooks are called unconditionally, at the top level.** Never in `if`, loops, or callbacks —
   React tracks hooks by call order (Module 4's trap).

Crucially, **custom hooks share logic, not state.** Two components calling `useDebounced` get two
independent debounced values. If you want shared state, you need context (§5) or a server-state
cache.

---

## 4. Build: `useWizard()`

This is the module's deliverable — one hook exposing everything the UI needs, with all the network
and session mechanics hidden behind it.

**`src/hooks/useWizard.ts`:**

```ts
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import { createSession, submitInput, ApiError } from "@/lib/api";
import type { Prompt, SessionResponse } from "@/types/wizard";

const SESSION_KEY = ["session"] as const;

export interface WizardController {
  prompt: Prompt | undefined;
  step: string | undefined;
  isLoading: boolean;
  isSubmitting: boolean;
  error: string | null;
  submit: (value: string) => void;
  restart: () => void;
}

export function useWizard(): WizardController {
  const queryClient = useQueryClient();
  const [localError, setLocalError] = useState<string | null>(null);

  const session = useQuery({
    queryKey: SESSION_KEY,
    queryFn: createSession,
    staleTime: Infinity,     // the session is authoritative; never refetch behind our back
    retry: 1,
  });

  const mutation = useMutation({
    mutationFn: (value: string) => {
      const id = session.data?.sessionId;
      if (!id) throw new Error("No active session");
      return submitInput(id, value);
    },
    onSuccess: (updated: SessionResponse) => {
      queryClient.setQueryData(SESSION_KEY, updated);
      setLocalError(null);
    },
    onError: (e: unknown) => {
      setLocalError(e instanceof ApiError ? e.message : "Something went wrong. Please try again.");
    },
  });

  const restart = useCallback(() => {
    setLocalError(null);
    queryClient.removeQueries({ queryKey: SESSION_KEY });
    void queryClient.refetchQueries({ queryKey: SESSION_KEY });
  }, [queryClient]);

  return {
    prompt: session.data?.prompt,
    step: session.data?.step,
    isLoading: session.isPending,
    isSubmitting: mutation.isPending,
    error: localError ?? (session.error instanceof ApiError ? session.error.message : null),
    submit: mutation.mutate,
    restart,
  };
}
```

`App.tsx` then becomes almost trivial — which is the sign the abstraction is right:

```tsx
export function App() {
  const { prompt, isLoading, isSubmitting, error, submit, restart } = useWizard();

  if (isLoading) return <LoadingIndicator message="Starting session..." />;
  if (error && !prompt) return <ErrorPanel message={error} onRestart={restart} />;
  if (!prompt) return <ErrorPanel message="No prompt available." onRestart={restart} />;

  return (
    <main>
      <h1>League Champion Recommender</h1>
      {error && <Banner message={error} />}
      <PromptRenderer
        prompt={prompt}
        onSubmit={submit}
        onRestart={restart}
        disabled={isSubmitting}
      />
    </main>
  );
}
```

Compare with the Streamlit original: 213 lines of interleaved state management, widget code, and
control flow. Here the network lives in `api.ts`, the session in `useWizard.ts`, the dispatch in
`PromptRenderer.tsx`, and the rendering in leaf components. Each is independently testable
(Module 10) — something the Streamlit script cannot claim, since none of it can run without a
Streamlit runtime.

### `useCallback`, briefly

`useCallback` memoizes a function so it keeps the same reference between renders. It matters only
when the function is a dependency of an effect or a prop to a memoized child — otherwise it is
noise. `restart` is wrapped because consumers may put it in dependency arrays.

**Do not sprinkle `useCallback`/`useMemo` everywhere.** They cost memory and readability, and React
19's compiler handles most of these cases automatically. Reach for them when you have measured a
problem or when reference identity is semantically required.

---

## 5. Context — for genuinely global things

Passing a prop through five layers that do not use it ("prop drilling") is the problem context
solves. It is Python's `contextvars`, roughly: a value available to a whole subtree without
threading it through.

```tsx
// src/context/WizardContext.tsx
import { createContext, useContext } from "react";
import type { WizardController } from "@/hooks/useWizard";

const WizardContext = createContext<WizardController | null>(null);

export function WizardProvider({ value, children }: { value: WizardController; children: React.ReactNode }) {
  return <WizardContext.Provider value={value}>{children}</WizardContext.Provider>;
}

export function useWizardContext(): WizardController {
  const ctx = useContext(WizardContext);
  if (!ctx) throw new Error("useWizardContext must be used within a WizardProvider");
  return ctx;
}
```

The `null` default plus the throwing accessor is the standard pattern: it makes "used outside a
provider" a clear error instead of a confusing `undefined`, and it removes the `| null` from every
consumer's type.

**Use context sparingly.** It is for genuinely tree-wide values — theme, current user, this
wizard controller. Two or three levels of prop passing is fine and more readable. Context also
re-renders every consumer when its value changes, so a frequently-changing context is a performance
hazard.

And note: **context is not a state manager.** It is a transport mechanism. State still lives in
`useState`/`useReducer`/TanStack Query; context only avoids the drilling.

---

## Exercises

1. Build `useLocalStorage<T>(key: string, initial: T): [T, (v: T) => void]` and use it to persist
   the session ID, so a page refresh resumes rather than restarting. This is a real improvement over
   Streamlit, where a refresh loses everything.

2. Implement the `uiReducer` from §2 and use it for the debug panel and the error banner. Add a
   `"reset"` action and confirm the compiler forces you to handle it.

3. Add optimistic loading: when `isSubmitting` is true, immediately render a `loading` prompt
   instead of the stale one. Then decide whether that belongs in `useWizard` or in `App`. Justify
   it.

4. Wrap the app in `WizardProvider` and have `PromptRenderer` pull from context instead of props.
   Then argue whether this was an improvement here. (It may not be — the tree is shallow. Being able
   to say "context is not warranted yet" is the skill.)

5. Read `submit_input` in
   [`recommender_system_flow.py:494-573`](../llm_integration/recommender_system_flow.py#L494-L573)
   and write the TypeScript reducer it would become. Do not wire it up. Then list three concrete
   things that would break if this ran on the client. (Start with: where does
   `Step.COMPILE_USER_VECTOR` get its DataFrame?)

---

## Traps

- **Reimplementing the state machine on the client.** The gravitational pull is real; resist it. The
  client renders prompts.
- **Impure reducers.** No fetching, no `Date.now()`, no mutation. Mutating `state` and returning it
  means React sees the same reference and skips the render — Module 4's trap, with more surface
  area.
- **Conditional hooks.** `if (x) { const [a] = useState() }` breaks everything after it.
- **Context as a state manager.** It transports; it does not store.
- **Over-memoizing.** `useCallback`/`useMemo` on everything is cargo cult. Measure first.
- **Custom hooks sharing state.** They do not. Two callers, two independent states.
- **One giant `AppState` object.** Server state, form drafts, and UI toggles have different
  lifecycles and different owners. Splitting them is not fragmentation; it is correctness.

---

## Checkpoint

- [ ] `useWizard()` exists and `App.tsx` is under ~30 lines
- [ ] The full flow works end to end against the real backend
- [ ] Submitting shows a pending state and errors do not lose the session
- [ ] You have written at least one reducer with an exhaustive `switch`
- [ ] You can classify any piece of state as server / client-UI / URL
- [ ] `npm run typecheck` passes

Commit: `git commit -m "Module 7: useWizard hook and state architecture"`
