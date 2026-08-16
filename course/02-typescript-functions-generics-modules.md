# Module 2 — Functions, generics, and modules

**Goal:** write and type functions the way TypeScript expects, understand generics as TypeVars, and
learn the module system. By the end you can port helper logic from `rec_sys_functions.py` and know
where a function should live.

---

## 1. Function syntax

Three forms you will see constantly:

```ts
// Declaration
function championKey(name: string, role: Role): string {
  return `${name}__${role}`;
}

// Arrow function assigned to a const — the dominant style in React code
const championKey = (name: string, role: Role): string => `${name}__${role}`;

// Arrow with a body block
const championKey = (name: string, role: Role): string => {
  return `${name}__${role}`;
};
```

An arrow function with no braces returns its expression implicitly. Prefer arrows for callbacks and
short helpers; either style is fine for top-level functions, as long as you are consistent.

`` `${name}__${role}` `` is a template literal — Python's f-string, with backticks instead of a
prefix. It matches the `f"{champion}__{role}"` keys used throughout
[`recommender_system_flow.py`](../llm_integration/recommender_system_flow.py#L303).

### Parameters

```ts
// Optional (≈ default None)
function fetchTopK(champions: string[], topK?: number): string[] { /* topK: number | undefined */ }

// Default value (≈ def f(top_k=3))
function fetchTopK(champions: string[], topK = 3): string[] { /* topK: number, inferred */ }

// Rest (≈ *args)
function joinTags(...tags: string[]): string {
  return tags.join(", ");
}
```

**There are no keyword arguments.** This is a real ergonomic loss coming from Python, and the
idiomatic workaround is an options object:

```ts
interface RecommendOptions {
  role: Role;
  champion: string;
  topK?: number;
  minimumGames?: number;
}

function recommend({ role, champion, topK = 3, minimumGames = 1 }: RecommendOptions) { /* ... */ }

recommend({ role: "MIDDLE", champion: "Ahri", topK: 5 });
```

That `{ role, champion, topK = 3 }` in the parameter position is **destructuring** — pulling
properties out by name, with defaults. It is everywhere in React (props are destructured almost
universally), so get comfortable with it now:

```ts
const { title, champions } = category;              // objects, by key
const [first, second] = championList;               // arrays, by position
const { descriptions: descs = {} } = category;      // rename + default
const { title, ...rest } = category;                // rest properties
```

Array destructuring is how `useState` returns its pair, so you will read it in Module 4 whether or
not you write it.

### Return types

Annotate return types on **exported** functions. It documents intent and stops a refactor from
silently changing a public signature. Inside a module, let inference work.

```ts
function noReturn(): void { }                  // ≈ -> None
function alwaysThrows(): never { throw new Error("x"); }   // ≈ NoReturn
```

`void` means "returns nothing useful"; `never` means "never returns at all" (throws or loops
forever). You met `never` in Module 1 as the empty type — same idea, both faces of it.

---

## 2. Array methods replace comprehensions

You will not write many `for` loops. The array methods are the comprehension equivalents, and they
chain:

| Python | TypeScript |
|---|---|
| `[f(x) for x in xs]` | `xs.map(f)` |
| `[x for x in xs if p(x)]` | `xs.filter(p)` |
| `next((x for x in xs if p(x)), None)` | `xs.find(p)` → `T \| undefined` |
| `any(p(x) for x in xs)` | `xs.some(p)` |
| `all(p(x) for x in xs)` | `xs.every(p)` |
| `functools.reduce` | `xs.reduce(fn, init)` |
| `sorted(xs, key=f)` | `[...xs].sort(cmp)` — see the trap below |
| `len(xs)` | `xs.length` |
| `x in xs` (list) | `xs.includes(x)` |
| `x in d` (dict) | `key in obj` or `Object.hasOwn(obj, key)` |
| `d.items()` | `Object.entries(obj)` |
| `d.keys()` / `d.values()` | `Object.keys(obj)` / `Object.values(obj)` |
| `xs + ys` | `[...xs, ...ys]` |
| `{**a, **b}` | `{ ...a, ...b }` |

Types flow through all of it:

```ts
const champions = ["Ahri", "Zed", "Lux"];
const lengths = champions.map((c) => c.length);        // number[] — inferred
const long = champions.filter((c) => c.length > 3);    // string[]
const found = champions.find((c) => c === "Zed");      // string | undefined  ← note!
```

`find` returns `undefined` when nothing matches, and `strict` mode makes you handle it. Same
discipline as checking `if not result.empty:` after a pandas `.loc`, which the Python code does in
several places — except here you cannot forget.

The spread operator `...` deserves a moment: it is Python's `*` and `**` unpacking, unified into
one syntax that works for both arrays and objects. `{ ...state, role: "TOP" }` is
`{**state, "role": "TOP"}`. You will write that constantly in Module 4, because React state updates
must be immutable.

---

## 3. Generics — TypeVar with better ergonomics

You already know this idea:

```python
T = TypeVar("T")
def first(items: list[T]) -> T | None:
    return items[0] if items else None
```

```ts
function first<T>(items: T[]): T | undefined {
  return items[0];
}

const c = first(["Ahri", "Zed"]);    // string | undefined — T inferred as string
const n = first([1, 2, 3]);          // number | undefined
```

`<T>` declares the type parameter; TypeScript infers it at the call site. No separate `TypeVar`
declaration, and inference is generally better than mypy's.

### Constraints

```ts
// ≈ TypeVar("T", bound=...)
function byName<T extends { champion_name: string }>(rows: T[], name: string): T | undefined {
  return rows.find((row) => row.champion_name === name);
}
```

`extends` here means "must be assignable to", i.e. a bound. The payoff is that the *specific* input
type flows through to the output — pass in `ChampionRow[]`, get back `ChampionRow | undefined`, not
some widened base type.

This is exactly the shape of the repeated lookup in
[`_compute_math_optimization`](../llm_integration/recommender_system_flow.py#L853-L863), where the
code searches `counter_stats_df["champion_name"]` for a match and falls back to a normalized
comparison. Here is that logic ported, and it is a good example of a helper worth centralizing:

```ts
/** Match a champion name tolerantly: exact first, then ignoring case, spaces, apostrophes. */
export function resolveChampionName(candidates: string[], target: string): string | undefined {
  if (candidates.includes(target)) return target;
  const normalize = (s: string) => s.toLowerCase().replaceAll(" ", "").replaceAll("'", "");
  const wanted = normalize(target);
  return candidates.find((c) => normalize(c) === wanted);
}
```

Note it is written **once**, whereas the Python duplicates the loop at lines 858-863 and 886-890.
Porting is a decent opportunity to consolidate — but resist the urge to redesign the recommendation
math. That stays in Python; see Module 7.

### Utility types ≈ the `typing` module

Built-in generics that transform other types. These are used heavily in React code:

```ts
Partial<T>            // all properties optional        ≈ every field Optional
Required<T>           // all properties required
Readonly<T>           // all properties readonly        ≈ frozen dataclass
Pick<T, "a" | "b">    // keep only these keys
Omit<T, "a">          // drop these keys
Record<K, V>          // ≈ dict[K, V]
ReturnType<typeof f>  // the return type of a function
Awaited<T>            // unwrap a Promise              ≈ the value an await yields
NonNullable<T>        // strip null | undefined
```

Real uses:

```ts
type PromptDraft = Partial<ButtonPrompt>;                       // building one up incrementally
type ChampionSummary = Pick<ChampionRow, "champion_name" | "win_rate">;
type ClusterLookup = Record<string, ClusterRow>;
type WizardPatch = Partial<Omit<WizardState, "currentStep">>;    // update anything but the step
```

---

## 4. Modules — imports and exports

Every `.ts` file is a module with its own scope. Nothing is global.

```ts
// Named exports (the default choice)
export const TOP_K = 3;
export interface ClusterRow { /* ... */ }
export function assertNever(v: never): never { /* ... */ }

// Importing
import { TOP_K, assertNever } from "./lib/wizard";
import type { ClusterRow, Prompt } from "./types/wizard";   // type-only import
import { resolveChampionName as resolveName } from "./lib/champions";
```

| Python | TypeScript |
|---|---|
| `from x import y` | `import { y } from "./x"` |
| `from x import y as z` | `import { y as z } from "./x"` |
| `import x` | `import * as x from "./x"` |
| `__all__` | whatever you `export` |
| implicit module-level names | nothing is exported unless marked |

Key differences from Python:

- **Paths, not package names.** `"./lib/wizard"` is a relative file path. A bare specifier like
  `"react"` means a package in `node_modules`.
- **Extensions are omitted** for TypeScript source under Vite's default resolution
  (`./lib/wizard`, not `./lib/wizard.ts`).
- **`import type`** imports something used only as a type. With `verbatimModuleSyntax` on (you
  enabled it in Module 0) this is required for type-only imports, and it makes explicit that the
  import vanishes at compile time — no runtime cost, no accidental circular dependency.
- **`export default`** exists; avoid it. Named exports rename consistently, autocomplete better,
  and refactor safely. The one common exception is React components in some conventions — this
  course uses named exports throughout.

### Path aliases

Relative paths get ugly fast (`../../types/wizard`). Configure an alias once:

```ts
// vite.config.ts
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
});
```

```jsonc
// tsconfig.json — the compiler needs to know too
{
  "compilerOptions": {
    "baseUrl": ".",
    "paths": { "@/*": ["./src/*"] }
  }
}
```

Now `import type { Prompt } from "@/types/wizard";` works from anywhere. Both files must agree —
Vite resolves at runtime, `tsc` resolves at typecheck time, and they are separate systems.

---

## 5. Build: `src/lib/`

Create these three files.

**`src/lib/champions.ts`** — name handling, ported from the alias logic in
[`config/alias_mapping.py`](../llm_integration/config/alias_mapping.py) and the reverse-mapping
dance at
[`recommender_system_flow.py:538`](../llm_integration/recommender_system_flow.py#L538):

```ts
import type { Role } from "@/types/wizard";

/** The `{champion}__{ROLE}` key used for semantic-tag lookups. */
export const championKey = (champion: string, role: Role): string => `${champion}__${role}`;

export function resolveChampionName(candidates: string[], target: string): string | undefined {
  if (candidates.includes(target)) return target;
  const normalize = (s: string) => s.toLowerCase().replaceAll(" ", "").replaceAll("'", "");
  const wanted = normalize(target);
  return candidates.find((c) => normalize(c) === wanted);
}

/** Invert a display-name → internal-name map. */
export function invert(mapping: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(mapping).map(([k, v]) => [v, k]));
}
```

**`src/lib/format.ts`** — presentation helpers:

```ts
export const titleCase = (s: string): string =>
  s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();

export const percent = (value: number, digits = 1): string =>
  `${(value * 100).toFixed(digits)}%`;

/** Sort a copy, descending, by a numeric key. */
export function sortByDesc<T>(rows: readonly T[], key: (row: T) => number): T[] {
  return [...rows].sort((a, b) => key(b) - key(a));
}
```

**`src/lib/prompt.ts`** — the exhaustive helpers from Module 1:

```ts
import { assertNever, type Prompt } from "@/types/wizard";

export function promptTitle(prompt: Prompt): string {
  switch (prompt.kind) {
    case "button":
    case "dropdown":
    case "selectbox":
    case "text":
    case "continue":
    case "loading":
      return prompt.question;
    case "results":
      return "Your personalized champion recommendations";
    case "error":
      return "Something went wrong";
    default:
      return assertNever(prompt);
  }
}

export const expectsInput = (prompt: Prompt): boolean =>
  prompt.kind !== "loading" && prompt.kind !== "results" && prompt.kind !== "error";
```

---

## Exercises

1. Write `groupBy<T, K extends string>(rows: T[], key: (row: T) => K): Record<K, T[]>`. This is
   `itertools.groupby` without the sorting requirement — closer to a `defaultdict(list)` loop.
   Getting the generics right is the exercise.

2. Port `fetch_descriptions` from
   [`recommender_system_flow.py:298-309`](../llm_integration/recommender_system_flow.py#L298-L309).
   Signature:
   ```ts
   function fetchDescriptions(
     champions: string[],
     role: Role,
     semantics: readonly { id: string; description: string }[],
   ): Record<string, string>;
   ```
   Match the Python behaviour: missing champions map to `""`, not `undefined`.

3. Sorting trap. Predict the output of `[10, 9, 100, 1].sort()`, then run it. Explain the result,
   then write the correct numeric sort. (This one catches nearly everyone.)

4. Write `topK<T>(rows: T[], score: (row: T) => number, k = 3): T[]`, mirroring the `top_k=3`
   pattern used across `rec_sys_functions.py`. Do not mutate the input.

5. Explain why `import type { Prompt }` and `import { assertNever }` are two separate statements in
   `src/lib/prompt.ts`, and what would change if you dropped `type`.

---

## Traps

- **`.sort()` mutates and sorts as strings.** `[10, 9, 100].sort()` gives `[10, 100, 9]` because
  the default comparator stringifies. Always `[...xs].sort((a, b) => a - b)`. The copy matters
  because mutating an array React is rendering will not trigger a re-render (Module 4).
- **`.map()` on a dict does not exist.** Objects have no `.map`. Use
  `Object.entries(obj).map(...)` and `Object.fromEntries(...)` to get back.
- **`this` in arrow functions vs. `function`.** Arrows inherit `this` lexically; `function`
  declarations do not. In modern React you will never need `this` — if you find yourself reasoning
  about it, you have wandered into a class-component tutorial. Close the tab.
- **Equality is reference-based for objects.** `{a: 1} === {a: 1}` is `false`, and `[1] === [1]` is
  `false`. There is no `__eq__` to override. This drives the dependency-array rules in Module 5.
- **`for...in` vs `for...of`.** `for (const k in obj)` iterates *keys* (and inherited ones);
  `for (const v of arr)` iterates *values*. Python's `for x in xs` behaves like `for...of`. Prefer
  `for...of` and array methods; `for...in` is almost always a mistake.
- **Async is coming in Module 5.** Do not reach for it yet. But know: `async` functions return
  `Promise<T>`, not `T`, and forgetting `await` gives you a `Promise` object where you expected
  data — the same class of mistake as forgetting `await` on a coroutine in Python, except
  JavaScript will not warn you as loudly.

---

## Checkpoint

- [ ] `src/lib/champions.ts`, `format.ts`, `prompt.ts` exist and typecheck
- [ ] `@/` path alias resolves in both Vite and `tsc`
- [ ] You can write a generic function with a constraint without looking it up
- [ ] You can explain `import type` and why `export default` is discouraged
- [ ] You know why `[...xs].sort((a, b) => a - b)` has both the spread and the comparator

Commit: `git commit -m "Module 2: typed helpers and module structure"`

---

### Exercise answers

<details>
<summary>Reveal</summary>

**1.**
```ts
export function groupBy<T, K extends string>(rows: T[], key: (row: T) => K): Record<K, T[]> {
  const out = {} as Record<K, T[]>;
  for (const row of rows) {
    const k = key(row);
    (out[k] ??= []).push(row);
  }
  return out;
}
```
`??=` assigns only if the left side is null/undefined — a compact `setdefault`. The `{} as Record<K, T[]>`
assertion is one of the rare defensible ones: you are building the object up incrementally and the
type is only true once you are done.

**2.**
```ts
export function fetchDescriptions(
  champions: string[],
  role: Role,
  semantics: readonly { id: string; description: string }[],
): Record<string, string> {
  const byId = new Map(semantics.map((row) => [row.id, row.description]));
  return Object.fromEntries(
    champions.map((champion) => [champion, byId.get(championKey(champion, role)) ?? ""]),
  );
}
```
The `Map` turns the Python version's O(n·m) repeated `.loc` scan into one pass. `?? ""` reproduces
the `else: output[champion] = ""` branch exactly — and note it must be `??`, not `||`, or a
legitimately empty description would be indistinguishable.

**3.** `[1, 10, 100, 9]`. The default comparator converts elements to strings and compares
lexicographically, so `"10" < "9"`. Correct: `[...xs].sort((a, b) => a - b)`.

**4.**
```ts
export function topK<T>(rows: T[], score: (row: T) => number, k = 3): T[] {
  return [...rows].sort((a, b) => score(b) - score(a)).slice(0, k);
}
```

**5.** `Prompt` is only ever used in type position, so `import type` marks it for erasure at
compile time — nothing is emitted. `assertNever` is a real function called at runtime, so it needs
a value import. With `verbatimModuleSyntax: true`, mixing them without the `type` keyword is an
error; without that flag it would still work, but you would risk emitting a pointless runtime
import and, in circular-import situations, a genuine crash.
</details>
