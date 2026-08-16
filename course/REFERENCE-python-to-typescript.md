# Python → TypeScript cheat sheet

Keep this open in a tab. Organized by "what am I trying to do", not by language feature.

---

## Types

| Python | TypeScript |
|---|---|
| `str` | `string` |
| `int`, `float` | `number` (one type) |
| `bool` | `boolean` |
| `None` | `null` and `undefined` — two of them |
| `list[str]` | `string[]` |
| `dict[str, int]` | `Record<string, number>` |
| `tuple[str, int]` | `[string, number]` |
| `set[str]` | `Set<string>` |
| `Optional[str]` | `string \| null` (wire) / `string \| undefined` (internal) |
| `Union[A, B]` | `A \| B` |
| `Literal["TOP"]` | `"TOP"` |
| `Any` | `any` (banned) / `unknown` (use this) |
| `NoReturn` | `never` |
| `None` return | `void` |
| `Callable[[str], int]` | `(s: string) => number` |
| `TypeVar("T")` | `<T>` |
| `TypeVar("T", bound=X)` | `<T extends X>` |
| `Protocol` | structural typing — automatic, no declaration needed |
| `@dataclass` / `TypedDict` | `interface` / `type` |
| `Enum` | union of string literals |
| `Final` | `const`, `as const`, `readonly` |
| `cast(X, v)` | `v as X` — but this **checks nothing** |

### `typing` module → utility types

| Python | TypeScript |
|---|---|
| all fields optional | `Partial<T>` |
| all fields required | `Required<T>` |
| frozen dataclass | `Readonly<T>` |
| subset of keys | `Pick<T, "a" \| "b">` |
| minus some keys | `Omit<T, "a">` |
| `dict[K, V]` | `Record<K, V>` |
| return type of `f` | `ReturnType<typeof f>` |
| awaited value | `Awaited<T>` |
| strip `None` | `NonNullable<T>` |
| `d.keys()` as a type | `keyof T` |

---

## Modelling "one of several shapes"

The single most important pattern in this course. Python cannot check the invariant; TypeScript can.

```python
# Python — invariant lives in a comment and a prayer
@dataclass
class UIConfig:
    input_type: Optional[str] = None
    choices: Optional[List[str]] = None   # only when input_type == "button"
```

```ts
// TypeScript — invariant is enforced
type Prompt =
  | { kind: "button"; question: string; choices: string[] }
  | { kind: "text"; question: string; placeholder?: string };

function render(p: Prompt) {
  switch (p.kind) {
    case "button": return p.choices.length;   // ✅ narrowed; choices guaranteed
    case "text":   return p.placeholder ?? "";
    default:       return assertNever(p);     // ✅ exhaustive
  }
}

function assertNever(x: never): never {
  throw new Error(`Unhandled: ${JSON.stringify(x)}`);
}
```

Pydantic gets close with `Annotated[Union[...], Field(discriminator="kind")]` — use it at the API
boundary.

---

## Data manipulation

| Python | TypeScript |
|---|---|
| `[f(x) for x in xs]` | `xs.map(f)` |
| `[x for x in xs if p(x)]` | `xs.filter(p)` |
| `next((x for x in xs if p(x)), None)` | `xs.find(p)` → `T \| undefined` |
| `any(...)` / `all(...)` | `xs.some(p)` / `xs.every(p)` |
| `functools.reduce(f, xs, i)` | `xs.reduce(f, i)` |
| `sorted(xs, key=f)` | `[...xs].sort((a, b) => f(a) - f(b))` |
| `sorted(xs, reverse=True)` | `[...xs].sort((a, b) => b - a)` |
| `len(xs)` | `xs.length` |
| `x in xs` (list) | `xs.includes(x)` |
| `k in d` (dict) | `k in obj` / `Object.hasOwn(obj, k)` |
| `d.get(k, default)` | `obj[k] ?? default` |
| `d.items()` / `.keys()` / `.values()` | `Object.entries/keys/values(obj)` |
| `dict(pairs)` | `Object.fromEntries(pairs)` |
| `xs + ys` | `[...xs, ...ys]` |
| `{**a, **b}` | `{ ...a, ...b }` |
| `xs[1:3]` | `xs.slice(1, 3)` |
| `xs[-1]` | `xs.at(-1)` |
| `"".join(xs)` | `xs.join("")` |
| `s.split(",")` | `s.split(",")` |
| `s.strip()` | `s.trim()` |
| `s.replace(a, b)` (all) | `s.replaceAll(a, b)` |
| `f"{a} {b}"` | `` `${a} ${b}` `` |
| `str(x)` | `String(x)` |
| `int(s)` / `float(s)` | `Number.parseInt(s, 10)` / `Number.parseFloat(s)` |
| `round(x, 2)` | `x.toFixed(2)` → **string** |
| `math.floor` | `Math.floor` |

⚠️ `.sort()` **mutates** and sorts as strings by default: `[10, 9, 100].sort()` → `[10, 100, 9]`.
Always `[...xs].sort((a, b) => a - b)`.

---

## Null handling

| Intent | TypeScript |
|---|---|
| Safe attribute access | `obj?.prop` |
| Safe call | `fn?.()` |
| Safe index | `arr?.[0]` |
| Default when null/undefined | `value ?? fallback` |
| Default when falsy (rare) | `value \|\| fallback` — replaces `0` and `""` too |
| Assign if nullish | `obj.k ??= []` |
| Catch both nothings | `if (x == null)` — the only place `==` is right |

⚠️ `??` vs `||`: `winRate || 0.5` turns a real `0` into `0.5`. Use `??` for defaults.

---

## Functions

```ts
function f(a: string, b = 3): string { return a; }      // declaration, default arg
const f = (a: string, b = 3): string => a;              // arrow
const f = (...args: string[]) => args.join();           // rest (≈ *args)

// No keyword arguments — use an options object
function recommend({ role, topK = 3 }: { role: Role; topK?: number }) {}
recommend({ role: "MIDDLE", topK: 5 });

// Destructuring
const { title, champions } = category;
const [first, ...rest] = champions;
const { a: renamed = "default" } = obj;
```

---

## Async

| Python | TypeScript |
|---|---|
| `async def f()` | `async function f()` |
| coroutine | `Promise<T>` |
| `await x` | `await x` |
| `asyncio.gather(a, b)` | `Promise.all([a, b])` |
| `asyncio.wait(..., FIRST_COMPLETED)` | `Promise.race([a, b])` |
| `asyncio.sleep(1)` | `await new Promise(r => setTimeout(r, 1000))` |
| `try/except/finally` | `try/catch/finally` |
| `except E as e` | `catch (e) { if (e instanceof E) ... }` — `e` is `unknown` |

⚠️ **Promises are eager.** They start on creation, not on `await`.
⚠️ **`fetch` does not throw on 4xx/5xx.** Check `response.ok` yourself.

---

## Imports

| Python | TypeScript |
|---|---|
| `from x import y` | `import { y } from "./x"` |
| `from x import y as z` | `import { y as z } from "./x"` |
| `import x` | `import * as x from "./x"` |
| type-only import | `import type { T } from "./x"` |
| `__all__` | whatever you `export` |

Paths are relative file paths (`"./lib/api"`); bare names are packages (`"react"`).

---

## Equality and truthiness

```ts
1 === 1                  // true  — always use ===
"1" == 1                 // true  — never use == (except `== null`)
{a:1} === {a:1}          // false — objects compare by reference
[1] === [1]              // false — same
NaN === NaN              // false — use Number.isNaN(x)
```

**Falsy values:** `false`, `0`, `-0`, `0n`, `""`, `null`, `undefined`, `NaN`.
Everything else is truthy — including `[]` and `{}`, which are **truthy** in JavaScript and falsy in
Python. This one catches everybody:

```python
if not my_list:      # True when empty
```
```ts
if (myList.length === 0)   // the correct translation
if (!myList)               // ❌ always false — [] is truthy
```

---

## React quick reference

| Need | Hook / pattern |
|---|---|
| Local value that changes | `const [v, setV] = useState(initial)` |
| Several values changing together by rules | `useReducer(reducer, initial)` |
| Sync with something outside React | `useEffect(fn, [deps])` |
| Fetch server data | `useQuery` (TanStack Query) — not `useEffect` |
| Mutate server data | `useMutation` |
| Reuse stateful logic | custom hook, named `use*` |
| Avoid prop drilling | `useContext` — sparingly |
| Stable function reference | `useCallback` — only when needed |
| Expensive computation | `useMemo` — only when measured |
| Reference a DOM node | `useRef` |

### Rules that are actually enforced

1. Components and hooks must be **pure** during render.
2. Hooks are called **unconditionally, at the top level** — never in `if`, loops, or callbacks.
3. State updates are **asynchronous**: reading state right after setting it gives the old value.
4. State must be updated **immutably**: `setX([...xs, y])`, never `xs.push(y)`.
5. List items need a **stable unique `key`**.
6. Component names are **Capitalized**; files with JSX are `.tsx`.

### JSX gotchas

| Instead of | Write |
|---|---|
| `class=` | `className=` |
| `for=` | `htmlFor=` |
| `onclick=` | `onClick=` |
| `style="color:red"` | `style={{ color: "red" }}` |
| `{items.length && <X/>}` | `{items.length > 0 && <X/>}` — `0` renders! |
| multiple root elements | wrap in `<>...</>` |

---

## Tooling

| Python | JS/TS |
|---|---|
| `python` | `node` |
| `pip install X` | `npm install X` |
| `pip install -r requirements.txt` | `npm install` |
| reproducible install | `npm ci` |
| `requirements.txt` | `package.json` + `package-lock.json` |
| `venv/` | `node_modules/` (per-project, no activation) |
| `mypy .` | `npm run typecheck` (`tsc --noEmit`) |
| `ruff` / `flake8` | `eslint` |
| `black` | `prettier` |
| `pytest` | `vitest` |
| `pytest -k name` | `vitest -t name` |
| `pyproject.toml` scripts | `"scripts"` in `package.json` |

⚠️ The Vite dev server **does not typecheck**. Run `npm run typecheck` separately.

---

## The five mistakes you will actually make

1. **`arr.push(x); setArr(arr)`** — same reference, no re-render. Spread it.
2. **`value || default`** where you meant `??` — a real `0` becomes the default.
3. **No `response.ok` check** — a 500 sails through as success.
4. **Object or array literal in a dependency array** — new reference every render, infinite loop.
5. **`if (!myList)`** to test emptiness — `[]` is truthy. Use `.length === 0`.
