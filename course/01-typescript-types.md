# Module 1 — Types: modelling the domain

**Goal:** translate the entire wizard domain — `Step`, `WizardState`, `UIConfig`, the
recommendations payload — into TypeScript, and in doing so learn the type system on a problem where
it is measurably stronger than Python's.

This is the most important module in the course. Take your time.

---

## 1. The setup: a real modelling failure

Open [`recommender_system_flow.py:242-250`](../llm_integration/recommender_system_flow.py#L242-L250):

```python
@dataclass
class UIConfig:
    input_type: Optional[str] = None
    question: Optional[str] = None
    choices: Optional[List[str]] = None
    placeholder: Optional[str] = None
    dataframe: Optional[List[dict]] = None
    error_message: Optional[str] = None
    is_loading: bool = False
```

Seven optional fields, so on paper 2⁷ = 128 possible shapes. In reality the code only ever produces
about seven, and they follow strict rules:

- `input_type: "button"` → `choices` is **always** present, `dataframe` **never** is.
- `input_type: "selectbox"` → `choices` **and** `dataframe` are both present.
- `input_type: "text"` → `placeholder` may be present, `choices` is meaningless.
- `is_loading: True` → nothing is present but `question`.

None of that is written down anywhere a checker can see it. The consumer,
[`streamlit_script.py:117-192`](../front_end/streamlit_script.py#L117-L192), simply trusts it:

```python
if ui_config.input_type == "button":
    cols = st.columns(len(ui_config.choices))   # mypy: choices might be None
```

`len(None)` is a `TypeError` waiting for the day someone adds a step and forgets to set `choices`.
And notice [`streamlit_script.py:357`](../llm_integration/recommender_system_flow.py#L357) — the
`ASK_QUEUE_TYPE` step passes `choices=self.state.valid_queues`, which is `Optional[List[str]]`.
That is genuinely `None` if `_fetch_user_data` failed to populate it. The bug is live; it is just
unreachable today because of the order the steps run in. That is exactly the kind of invariant that
rots.

Your job this module: make that class of bug **impossible to write**.

---

## 2. Type annotations, and the thing Python cannot do

Basic syntax first. The annotation goes after a colon, same as Python:

```ts
const role: string = "TOP";
let gameCount: number = 42;         // one number type: no int/float split
const useOwnData: boolean = true;   // lowercase true/false
const champions: string[] = ["Ahri", "Zed"];
```

| Python | TypeScript |
|---|---|
| `str` | `string` |
| `int`, `float` | `number` (one type; also `bigint` for huge integers) |
| `bool` | `boolean` |
| `None` | `null` **and** `undefined` (see §6) |
| `list[str]` | `string[]` or `Array<string>` |
| `dict[str, float]` | `Record<string, number>` |
| `tuple[str, int]` | `[string, number]` |
| `Optional[str]` | `string \| null` (or `\| undefined`) |
| `Any` | `any` (forbidden here) / `unknown` (allowed) |
| `Union[A, B]`, `A \| B` | `A \| B` |
| `Literal["TOP"]` | `"TOP"` |
| `TypedDict` / `@dataclass` | `interface` / `type` |
| `Enum` | union of literals (preferred) or `enum` |

Prefer `const` everywhere; use `let` only when you genuinely reassign. There is no `var`. `const`
prevents *reassignment*, not mutation — like a Python name binding, `const xs = []; xs.push(1)` is
perfectly legal.

### Inference: annotate less than you think

```ts
const role = "TOP";              // inferred: "TOP"  ← the literal type!
let mutableRole = "TOP";         // inferred: string ← because it could be reassigned
const champions = ["Ahri"];      // inferred: string[]
```

Annotate function **parameters** and exported **return types**. Let TypeScript infer local
variables. Over-annotating locals is a Python habit that adds noise here, and it can actively
*widen* types and lose you information — note how `const role: string = "TOP"` throws away the fact
that it is `"TOP"`.

---

## 3. Literal types and unions — replacing your Enums

The Python code has `ROLES` mapping aliases to five canonical strings, and `Step` as an
`Enum`. In TypeScript, model closed sets as **unions of literal types**:

```ts
export type Role = "TOP" | "JUNGLE" | "MIDDLE" | "BOTTOM" | "UTILITY";

const role: Role = "TOP";      // ok
const bad: Role = "SUPPORT";   // Error: Type '"SUPPORT"' is not assignable to type 'Role'.
```

This is `Literal["TOP", "JUNGLE", ...]` from Python's `typing`, but it is *idiomatic* here rather
than exotic. It costs nothing at runtime — a `Role` is just a string — while giving you
autocomplete and exhaustive checking.

Now translate `Step` (all 26 members from
[`recommender_system_flow.py:192-235`](../llm_integration/recommender_system_flow.py#L192-L235)):

```ts
export type Step =
  | "ASK_ROLE"
  | "LOAD_S3_DATA"
  | "ASK_USE_OWN_DATA"
  | "ASK_USERNAME"
  | "FETCH_USER_DATA"
  | "ASK_QUEUE_TYPE"
  | "AGGREGATE_USER_DATA"
  | "ASK_USE_GLOBAL_DATA_FALLBACK"
  | "ASK_CHAMPION_CRITERIA"
  | "MANUAL_CHAMPION_SELECTION"
  | "COMPILE_USER_VECTOR"
  | "ASK_MULTIPLE_CHAMPIONS"
  | "RECOMPILE_USER_VECTOR"
  | "PULL_TAGS_AND_DESCRIPTIONS"
  | "SHOW_CHAMPION_INFO"
  | "ASK_DECISION_METHOD"
  | "COMPUTE_COLLABORATIVE_FILTERING"
  | "ASK_MATH_OPT_SCOPE"
  | "ASK_MATH_OPT_BY_WR"
  | "COMPUTE_MATH_OPTIMIZATION"
  | "ASK_NL_CLUSTER"
  | "ASK_NL_SIMILARITY"
  | "COMPUTE_NL_EXPLORATION"
  | "SHOW_RECOMMENDATIONS"
  | "DONE"
  | "ERROR";
```

Why a union of strings rather than TypeScript's `enum` keyword?

1. **It matches the wire format.** JSON has no enums. `Step.ASK_ROLE` serializes to a string
   anyway, so modelling it as a string means zero conversion at the boundary.
2. **`enum` generates runtime code**, unlike every other type construct. It is the one place where
   TypeScript types are not erased, which surprises people.
3. The TypeScript team themselves now steer away from it; `const` objects plus
   `as const` cover the rare cases where you need runtime values.

If you *do* need the runtime list (to iterate roles for buttons, say):

```ts
export const ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] as const;
export type Role = (typeof ROLES)[number];   // "TOP" | "JUNGLE" | ... — derived, not duplicated
```

Read that second line carefully; it is a very common idiom. `as const` freezes the array into a
readonly tuple of literals, `typeof ROLES` gets its type, and `[number]` indexes it to get the
union of element types. One source of truth, both a runtime array and a compile-time type.

---

## 4. Interfaces: dataclasses, structurally typed

```ts
export interface RecommendationCategory {
  title: string;
  champions: string[];
  descriptions: Record<string, string>;
}
```

That is the shape produced by `_compute_collaborative_filtering` at
[`recommender_system_flow.py:810-821`](../llm_integration/recommender_system_flow.py#L810-L821).
And the container:

```ts
export type Recommendations = Record<string, RecommendationCategory>;
```

**`interface` vs `type`:** they are near-interchangeable for object shapes. Convention: `interface`
for object shapes you might extend, `type` for unions, aliases, and anything not a plain object.
Do not agonize; be consistent.

### Structural typing — the deepest difference from Python

Python's `isinstance` is nominal: a `Dog` is a `Dog` because it inherits from `Dog`. TypeScript is
**structural**: a value is a `RecommendationCategory` if it *has the right shape*, regardless of
where it came from. It is `typing.Protocol` / duck typing, applied everywhere by default:

```ts
function render(cat: RecommendationCategory) { /* ... */ }

const anonymous = {
  title: "Similar playstyle",
  champions: ["Ahri", "Zed"],
  descriptions: { Ahri: "burst mage", Zed: "assassin" },
};

render(anonymous);   // ✅ fine — never declared as RecommendationCategory, but has the shape
```

This is why TypeScript feels less ceremonious than you expect from a static language. You are
describing shapes, not building a class hierarchy.

One wrinkle: **excess property checking**. Object *literals* passed directly are checked for extra
properties, but variables are not:

```ts
render({ title: "x", champions: [], descriptions: {}, extra: 1 });  // ❌ 'extra' does not exist
const v = { title: "x", champions: [], descriptions: {}, extra: 1 };
render(v);                                                          // ✅ allowed
```

The inconsistency is deliberate — it catches typos in literals while permitting the common case of
passing a richer object.

### Optional and readonly

```ts
interface Prompt {
  question: string;
  placeholder?: string;          // may be absent entirely
  readonly step: Step;           // assignable at construction, never after
}
```

`?:` means "this key may not exist" — closer to `NotRequired` in a `TypedDict` than to
`Optional[str]`, which means "the key exists and may hold `None`". That distinction matters, and
§6 goes into it.

---

## 5. Discriminated unions: the payoff

Here is the thing Python's type system cannot do, and the reason this project is a good place to
learn TypeScript.

Instead of one bag of optional fields, describe each *variant* precisely, then union them. Every
variant carries a common literal field — the **discriminant** — that identifies it:

```ts
export interface ClusterRow {
  id: string;
  tags: string;
  description: string;
}

interface ButtonPrompt {
  kind: "button";
  question: string;
  choices: string[];              // required. Not optional. Ever.
}

interface TextPrompt {
  kind: "text";
  question: string;
  placeholder?: string;
}

interface DropdownPrompt {
  kind: "dropdown";
  question: string;
  choices: string[];
  placeholder?: string;
}

interface SelectboxPrompt {
  kind: "selectbox";
  question: string;
  choices: string[];
  rows: ClusterRow[];             // the DataFrame, as records
}

interface ContinuePrompt {
  kind: "continue";
  question: string;
}

interface LoadingPrompt {
  kind: "loading";
  question: string;
}

interface ResultsPrompt {
  kind: "results";
  recommendations: Recommendations;
}

interface ErrorPrompt {
  kind: "error";
  message: string;
}

export type Prompt =
  | ButtonPrompt
  | TextPrompt
  | DropdownPrompt
  | SelectboxPrompt
  | ContinuePrompt
  | LoadingPrompt
  | ResultsPrompt
  | ErrorPrompt;
```

Now the invariants are *in the type*. You cannot construct a `"button"` prompt without `choices`.
You cannot read `rows` off anything but a `"selectbox"`. The 128 nonsense shapes are gone; exactly
eight remain, and all eight are real.

### Narrowing

Check the discriminant and TypeScript narrows the type automatically inside that branch:

```ts
function describe(prompt: Prompt): string {
  if (prompt.kind === "button") {
    // Here, prompt is ButtonPrompt. Nothing else.
    return `${prompt.question} (${prompt.choices.length} options)`;   // ✅ choices exists
  }
  if (prompt.kind === "text") {
    return prompt.placeholder ?? prompt.question;
    // return prompt.choices;   ❌ Property 'choices' does not exist on type 'TextPrompt'
  }
  return prompt.question;   // ❌ ... and this one is a bug. Read on.
}
```

This is control-flow analysis, and it is the single most useful feature of the language. It also
works on `typeof x === "string"`, `Array.isArray(x)`, `x !== null`, `"key" in x`, and `instanceof`.

### Exhaustiveness with `never`

That last `return prompt.question` fails, because `ResultsPrompt` and `ErrorPrompt` have no
`question`. Good — but we want a stronger guarantee: *when someone adds a ninth prompt variant, the
compiler should point at every place that needs updating.* That is what `never` is for.

`never` is the empty type — no value has it. If you have narrowed away every variant, the remaining
type is `never`, and you can assert it:

```ts
export function assertNever(value: never): never {
  throw new Error(`Unhandled variant: ${JSON.stringify(value)}`);
}

function describe(prompt: Prompt): string {
  switch (prompt.kind) {
    case "button":
    case "dropdown":
    case "selectbox":
      return `${prompt.question} — ${prompt.choices.length} choices`;
    case "text":
    case "continue":
    case "loading":
      return prompt.question;
    case "results":
      return `${Object.keys(prompt.recommendations).length} categories`;
    case "error":
      return prompt.message;
    default:
      return assertNever(prompt);   // ✅ compiles only because every case is handled
  }
}
```

Delete any one `case` and the `default` branch stops compiling, with an error naming the variant
you forgot. That is a compile-time guarantee the Python `if/elif` chain in `streamlit_script.py`
cannot offer at any price. When you add a new step in Module 7, this is what will keep you honest.

> **Sit with this before continuing.** Discriminated union + narrowing + `assertNever` is 80% of
> what makes TypeScript worth the trouble. If it has not clicked, re-read §5 rather than moving on.

---

## 6. `null` vs `undefined` — the one genuinely annoying part

Python has one `None`. JavaScript has two nothings, and you must know which you have:

- **`undefined`** — "no value here": a missing object property, an unset variable, a function with
  no `return`, an out-of-range array index.
- **`null`** — "explicitly empty": almost always something *you* or an API chose to put there.

Practical rule for this project: **`null` crosses the network, `undefined` stays inside
TypeScript.** Python's `None` serializes to JSON `null`, so anything from FastAPI is `| null`.
Internal optional props use `?:` and are `undefined`.

The tools you need:

```ts
// Optional chaining — short-circuits to undefined instead of throwing
const n = prompt.choices?.length;          // number | undefined

// Nullish coalescing — falls back ONLY on null/undefined
const placeholder = prompt.placeholder ?? "Choose an option";

// NOT this:
const bad = prompt.placeholder || "Choose an option";   // also replaces "" and 0
```

`??` vs `||` bites people constantly. `||` falls back on any *falsy* value: `""`, `0`, `false`,
`NaN`, `null`, `undefined`. So `winRate || 0.5` silently turns a real 0% win rate into 50%. In a
data-heavy app, `||` for defaults is a bug generator. Use `??` unless you specifically want falsy
handling.

A `== null` check catches both nothings at once (the one place `==` is preferred over `===`):

```ts
if (value == null) return;   // true for null AND undefined
```

Otherwise always use `===`. `==` does type coercion with famously silly results
(`"" == 0` is `true`).

---

## 7. Build: `src/types/wizard.ts`

Create the file and write out the full domain. Type it by hand.

```ts
// src/types/wizard.ts

export const ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] as const;
export type Role = (typeof ROLES)[number];

export const CHAMPION_CRITERIA = {
  "Win Rate": "win_rate",
  "Play Rate": "role_play_rate",
  "Manual Champion Selection": "manual_selection",
} as const;
export type CriterionLabel = keyof typeof CHAMPION_CRITERIA;
export type CriterionValue = (typeof CHAMPION_CRITERIA)[CriterionLabel];

export const METHODOLOGIES = {
  "Compare with similar players": "collaborative_filtering",
  "Champion pool optimization": "mathematical_optimization",
  "Qualitative exploration": "natural_language_exploration",
} as const;
export type MethodologyLabel = keyof typeof METHODOLOGIES;

export type Step = /* ...all 26, from §3... */;

export interface ClusterRow {
  id: string;
  tags: string;
  description: string;
}

export interface RecommendationCategory {
  title: string;
  champions: string[];
  descriptions: Record<string, string>;
}

export type Recommendations = Record<string, RecommendationCategory>;

/* ...the eight Prompt variants and the Prompt union, from §5... */

/** What the server sends back on every interaction. */
export interface SessionResponse {
  sessionId: string;
  step: Step;
  prompt: Prompt;
}

export function assertNever(value: never): never {
  throw new Error(`Unhandled variant: ${JSON.stringify(value)}`);
}
```

Note `CriterionLabel = keyof typeof CHAMPION_CRITERIA`. `keyof` gives the union of an object's keys
— here `"Win Rate" | "Play Rate" | "Manual Champion Selection"`. Compare
[`recommender_system_flow.py:376`](../llm_integration/recommender_system_flow.py#L376), which does
`choices=list(CHAMPION_CRITERIA.keys())` at runtime and gets `list[str]`, losing every guarantee
about which strings. Here the labels stay known to the compiler, so
[`the dispatch at line 531`](../llm_integration/recommender_system_flow.py#L531) —
`if value == "Manual Champion Selection"` — would be caught by the compiler if anyone ever typo'd
or renamed it.

That is the whole pitch: **the string comparisons scattered through the Python state machine become
compiler-checked.**

---

## Exercises

1. **Break it deliberately.** Construct `const p: Prompt = { kind: "button", question: "?" }`.
   Read the error. Then `{ kind: "text", question: "?", choices: [] }`. Read that one too. Errors
   are the feedback loop; get comfortable reading them.

2. **Exhaustiveness in action.** Write `promptTitle(prompt: Prompt): string` with a `switch` and
   `assertNever`. Add a ninth variant `interface ChampionInfoPrompt { kind: "championInfo"; ... }`
   to the union. Confirm the compiler now rejects `promptTitle` and names the missing case.

3. **`??` vs `||`.** Given `const winRate = 0;`, evaluate `winRate || 0.5` and `winRate ?? 0.5`.
   Then find a place in the Python code where the equivalent `or` idiom would corrupt a real zero.
   (Hint: look at how defaults are applied around
   [line 366](../llm_integration/recommender_system_flow.py#L366).)

4. **Derive, don't duplicate.** Write `type ComputeStep` containing only the nine steps listed in
   `is_compute_step` at
   [`recommender_system_flow.py:629-639`](../llm_integration/recommender_system_flow.py#L629-L639),
   as a subtype of `Step`. Then write a type guard:
   ```ts
   function isComputeStep(step: Step): step is ComputeStep { /* ... */ }
   ```
   Look up "type predicate" if `step is ComputeStep` is unfamiliar — it is how you teach the
   compiler that your own runtime check implies a narrowing.

5. **Model the state.** Translate `WizardState`
   ([lines 256-292](../llm_integration/recommender_system_flow.py#L256-L292)) into a TypeScript
   interface. Then answer honestly: which of its ~25 optional fields are *actually* independent,
   and which travel in groups? Sketch how you would split it into a discriminated union by
   `decision_making_method`. You will not implement this — the state machine stays in Python
   (Module 7) — but the modelling exercise is the point.

---

## Traps

- **`any` disables everything downstream.** One `any` silently poisons every expression it touches.
  If you must escape, use `unknown`, which forces you to narrow before use. Treat `any` in review
  the way you would treat a bare `except:`.
- **Type assertions are lies, not conversions.** `data as Prompt` does no checking whatsoever; it
  tells the compiler to shut up. It is `# type: ignore`, not `cast()`-with-validation. Nearly every
  legitimate use is at a network boundary, and Module 9 replaces those with Zod.
- **`interface` cannot express a union.** `type` can. If you find yourself wanting
  `interface X = A | B`, you want `type`.
- **Types are not values.** You cannot `if (x instanceof Prompt)` — `Prompt` does not exist at
  runtime. Narrow on the *discriminant field*, which does.
- **`noUncheckedIndexedAccess` makes `arr[0]` be `T | undefined`.** That is correct and it is
  protecting you. Use `arr.at(0)`, destructuring with a default, or an explicit length check.
- **Don't annotate what's inferred.** `const role: Role = "TOP"` is fine, but annotating every
  local is Python muscle memory that adds noise and can lose literal types.

---

## Checkpoint

- [ ] `src/types/wizard.ts` exists with `Role`, `Step`, `Prompt` (8 variants), `Recommendations`,
      `SessionResponse`, `assertNever`
- [ ] `npm run typecheck` passes
- [ ] You can write a `switch` over `Prompt` that fails to compile when a case is removed
- [ ] You can explain, without notes, why `Prompt` is safer than the Python `UIConfig` dataclass
- [ ] You know when to use `??` instead of `||`

Commit: `git commit -m "Module 1: model the wizard domain in TypeScript"`

---

### Exercise answers

<details>
<summary>Reveal</summary>

**1.** `Property 'choices' is missing in type '{ kind: "button"; question: string; }' but required
in type 'ButtonPrompt'.` The second: `Object literal may only specify known properties, and
'choices' does not exist in type 'TextPrompt'.`

**2.** Adding a variant makes `assertNever(prompt)` fail with `Argument of type
'ChampionInfoPrompt' is not assignable to parameter of type 'never'.` — which names the exact
variant you forgot.

**3.** `0 || 0.5` → `0.5` (wrong — a real 0% win rate became 50%). `0 ?? 0.5` → `0` (correct).

**4.**
```ts
const COMPUTE_STEPS = [
  "LOAD_S3_DATA", "FETCH_USER_DATA", "AGGREGATE_USER_DATA", "COMPILE_USER_VECTOR",
  "RECOMPILE_USER_VECTOR", "PULL_TAGS_AND_DESCRIPTIONS", "COMPUTE_COLLABORATIVE_FILTERING",
  "COMPUTE_MATH_OPTIMIZATION", "COMPUTE_NL_EXPLORATION",
] as const satisfies readonly Step[];

export type ComputeStep = (typeof COMPUTE_STEPS)[number];

export function isComputeStep(step: Step): step is ComputeStep {
  return (COMPUTE_STEPS as readonly string[]).includes(step);
}
```
`satisfies readonly Step[]` checks every entry is a valid `Step` **without widening** the literal
types — you get validation and precision at once. It is the modern replacement for most
`as const` + annotation combinations.

**5.** They group hard. `math_opt_scope` and `math_opt_by_wr` only exist when
`decision_making_method === "Champion pool optimization"`; `selected_cluster_id` and
`nat_lang_expl_similarity` only under `"Qualitative exploration"`; `valid_queues`, `user_puuid` and
`user_queue_type` only when `use_own_data === "Yes"`. A faithful union would be roughly:
```ts
type MethodState =
  | { method: "collaborative_filtering" }
  | { method: "mathematical_optimization"; scope: "Within cluster" | "Whole role"; byWinRate: boolean }
  | { method: "natural_language_exploration"; clusterId: string; preferSimilar: boolean };
```
</details>
