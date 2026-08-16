# Module 9 — Styling, forms, and validation

**Goal:** make the app look and *fail* like a product. Tailwind for styling, accessible forms, Zod
at the network boundary, and error boundaries so one bad response cannot blank the screen.

---

## 1. Tailwind CSS

```bash
npm install tailwindcss @tailwindcss/vite
```

```ts
// vite.config.ts
import tailwindcss from "@tailwindcss/vite";
export default defineConfig({ plugins: [react(), tailwindcss()] });
```

```css
/* src/index.css */
@import "tailwindcss";
```

Tailwind is utility classes: each does one thing, and you compose them in the markup.

```tsx
<button className="rounded-md bg-blue-600 px-4 py-2 font-medium text-white hover:bg-blue-700 disabled:opacity-50">
  Submit
</button>
```

The objection is immediate and reasonable — *this looks like inline styles, which we were told not
to do.* The differences that matter:

- The values come from a **design system**: `px-4` is a scale step, not an arbitrary number. Spacing
  and color stay consistent because there is no way to type `13px`.
- **Styles are local by definition.** No cascade, no specificity war, no fear that deleting a class
  breaks a page you have never opened. This is the actual problem CSS at scale has.
- **No naming.** Naming things is the hard part; utilities skip it.
- **Unused classes are stripped** at build time.

Learn ~30 utilities and you are productive:

| Need | Classes |
|---|---|
| Layout | `flex`, `grid`, `gap-4`, `items-center`, `justify-between` |
| Spacing | `p-4`, `px-6`, `mt-2`, `space-y-4` |
| Sizing | `w-full`, `max-w-2xl`, `h-10` |
| Text | `text-sm`, `font-medium`, `text-slate-600`, `text-center` |
| Surface | `bg-white`, `rounded-lg`, `border`, `shadow-sm` |
| State | `hover:`, `focus-visible:`, `disabled:`, `dark:` |

Conditional classes need a helper — string concatenation gets ugly fast:

```bash
npm install clsx
```

```tsx
import clsx from "clsx";

<button
  className={clsx(
    "rounded-md px-4 py-2 font-medium transition",
    isSelected ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-900 hover:bg-slate-200",
    disabled && "cursor-not-allowed opacity-50",
  )}
/>
```

### Dark mode

Tailwind's `dark:` variant follows the OS preference by default:

```tsx
<div className="bg-white text-slate-900 dark:bg-slate-900 dark:text-slate-100">
```

Add it as you go. Retrofitting dark mode across a finished app is miserable.

---

## 2. Accessible forms

This section is short and non-negotiable. The Streamlit version used
`label_visibility="collapsed"` throughout
([lines 138, 157, 178](../front_end/streamlit_script.py#L138)), which hides labels from *everyone* —
including screen readers. Do not carry that forward.

```tsx
<form onSubmit={handleSubmit} className="space-y-4">
  <div>
    <label htmlFor="riot-id" className="block text-sm font-medium">
      Riot ID
    </label>
    <input
      id="riot-id"
      name="riotId"
      value={value}
      onChange={(e) => setValue(e.target.value)}
      placeholder="Username#TAG"
      aria-describedby={error ? "riot-id-error" : "riot-id-hint"}
      aria-invalid={error ? true : undefined}
      className="mt-1 w-full rounded-md border px-3 py-2"
    />
    <p id="riot-id-hint" className="mt-1 text-sm text-slate-500">
      Your in-game name and tagline, e.g. Faker#KR1
    </p>
    {error && (
      <p id="riot-id-error" role="alert" className="mt-1 text-sm text-red-600">
        {error}
      </p>
    )}
  </div>

  <button type="submit" disabled={!value.trim()} className="...">Submit</button>
</form>
```

The rules, all cheap:

1. **Every input has a `<label htmlFor>` matching its `id`.** A placeholder is not a label — it
   vanishes when you type, and assistive tech ignores it.
2. **`aria-describedby`** links hint and error text to the input, so it is announced together.
3. **`role="alert"`** makes an error announced when it appears.
4. **Visible focus styles.** Never `outline: none` without a replacement. Use `focus-visible:` so
   the ring shows for keyboard users and not on mouse clicks.
5. **Real `<button type="submit">` inside a `<form>`** so Enter works.

Then test it: unplug your mouse and complete the wizard with Tab, Enter, and arrow keys. If you
cannot, neither can a meaningful share of your users.

---

## 3. Zod: Pydantic for the boundary

Recall the lie in `src/lib/api.ts` from Module 5:

```ts
return (await response.json()) as T;   // asserts, checks nothing
```

TypeScript's types are erased. If the backend sends `{"kind": "buton"}`, that assertion is a pure
fiction and your exhaustive `switch` falls to `assertNever`, which throws somewhere far from the
cause. **The compiler protects your code from itself; it cannot protect it from the network.**

Zod validates at runtime and *infers* the static type, so you write the shape once:

```bash
npm install zod
```

```ts
// src/lib/schemas.ts
import { z } from "zod";

const clusterRowSchema = z.object({
  id: z.string(),
  tags: z.string(),
  description: z.string(),
});

const recommendationCategorySchema = z.object({
  title: z.string(),
  champions: z.array(z.string()),
  descriptions: z.record(z.string(), z.string()),
});

export const promptSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("button"), question: z.string(), choices: z.array(z.string()) }),
  z.object({ kind: z.literal("text"), question: z.string(), placeholder: z.string().nullish() }),
  z.object({
    kind: z.literal("dropdown"), question: z.string(),
    choices: z.array(z.string()), placeholder: z.string().nullish(),
  }),
  z.object({
    kind: z.literal("selectbox"), question: z.string(),
    choices: z.array(z.string()), rows: z.array(clusterRowSchema),
  }),
  z.object({ kind: z.literal("continue"), question: z.string() }),
  z.object({ kind: z.literal("loading"), question: z.string() }),
  z.object({
    kind: z.literal("results"),
    recommendations: z.record(z.string(), recommendationCategorySchema),
  }),
  z.object({ kind: z.literal("error"), message: z.string() }),
]);

export const sessionResponseSchema = z.object({
  sessionId: z.string(),
  step: z.string(),
  prompt: promptSchema,
});

// The type is DERIVED from the validator — one source of truth, checked at both times.
export type Prompt = z.infer<typeof promptSchema>;
export type SessionResponse = z.infer<typeof sessionResponseSchema>;
```

`z.discriminatedUnion("kind", [...])` is the same construct as Module 1's `Prompt` and Module 6's
Pydantic `Field(discriminator="kind")` — the third time this pattern appears, in the third
language. It is the right way to model "one of these shapes" everywhere.

Use it in the API client:

```ts
async function request<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });

  if (!response.ok) {
    throw new ApiError(response.status, (await response.text()) || response.statusText);
  }

  const parsed = schema.safeParse(await response.json());
  if (!parsed.success) {
    console.error("Response failed validation", z.treeifyError(parsed.error));
    throw new ApiError(response.status, "The server returned unexpected data.");
  }
  return parsed.data;
}
```

Now a contract break fails **at the boundary, naming the field**, instead of surfacing three
components later as `Cannot read properties of undefined`. `safeParse` returns a result object
rather than throwing, which is what you want here — you are handling the failure, not propagating
it.

> **Reconciling Zod with Module 6's codegen.** Generated types describe what the backend *claims*;
> Zod checks what it *sent*. Keep both: generate types for compile-time coverage of the whole API,
> and hand-write Zod schemas for the few responses you actually consume. If maintaining two feels
> redundant, generate the Zod schemas from OpenAPI too (`openapi-zod-client`) — but understand what
> each does before automating it away.

---

## 4. Error boundaries

An uncaught error during render unmounts your entire app and leaves a blank white page. An **error
boundary** catches it and renders a fallback instead.

```bash
npm install react-error-boundary
```

```tsx
import { ErrorBoundary } from "react-error-boundary";

<ErrorBoundary
  fallbackRender={({ error, resetErrorBoundary }) => (
    <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-6">
      <h2 className="font-semibold text-red-900">Something went wrong</h2>
      <p className="mt-1 text-sm text-red-800">{error.message}</p>
      <button onClick={resetErrorBoundary} className="mt-4 ...">Try again</button>
    </div>
  )}
>
  <App />
</ErrorBoundary>
```

Wrap the app, and wrap risky subtrees separately — a chart that fails to render should not take the
recommendations list down with it. This is bulkheading, and it is the same instinct as isolating a
failing partition in a pipeline.

Note the limits: boundaries catch errors during **render**, not in event handlers, not in async
callbacks, not in `setTimeout`. Those you handle with `try`/`catch` where they happen.

### The three states, every time

Every piece of remote data has three states, and shipping only the happy path is the most common
frontend failure:

```tsx
if (isPending) return <LoadingIndicator message="Loading clusters..." />;
if (error) return <ErrorPanel message={error.message} onRetry={refetch} />;
if (rows.length === 0) return <EmptyState message="No clusters found for this role." />;
return <ClusterTable rows={rows} />;
```

Four, really — **empty** is distinct from loading and from error, and conflating them produces a
spinner that never resolves. Streamlit's synchronous model let you ignore this. You cannot now.

---

## 5. Build: the polish pass

1. Style every component with Tailwind. Aim for calm and legible, not clever.
2. Add the `dark:` variants as you go.
3. Give every input a real visible label.
4. Add Zod validation to the API client; delete the `as T`.
5. Wrap `App` in an error boundary; wrap `ResidualProfile` in its own.
6. Add loading / error / empty states everywhere data is fetched.
7. Replace the `<pre>{JSON.stringify(...)}</pre>` debug panel with a `<details>` block, or delete
   it. It has served its purpose.
8. Add a visible focus ring and check the full keyboard path.

---

## Exercises

1. Break the contract on purpose: change `"kind": "button"` to `"kind": "buttons"` in the FastAPI
   adapter. Compare the failure with and without Zod — where does each surface, and which one names
   the problem?

2. Add client-side validation for the Riot ID field: must contain exactly one `#`, with non-empty
   text on both sides. Show the error with `role="alert"` and `aria-invalid`. Note that the server
   still validates too — client validation is UX, never security.

3. Throw deliberately inside `ResidualProfile`. Confirm the boundary contains it and the rest of the
   page survives.

4. Complete the entire wizard using only the keyboard. Fix everything that blocks you.

5. Run Lighthouse (DevTools → Lighthouse → Accessibility). Fix everything it flags. Then note which
   issues it *missed* that you found by keyboard — automated tooling catches perhaps half.

6. Add a `prefers-reduced-motion` guard around any transition you added. Some users get motion
   sickness from animation; respecting the setting is two lines.

---

## Traps

- **`as T` on network data.** It is an assertion, not a check. This is the single highest-value fix
  in the module.
- **Placeholder as label.** It disappears on focus and is not announced.
- **`outline: none`** without a replacement makes the app unusable by keyboard.
- **Only the happy path.** Loading, error, and empty are three different states.
- **`div` with `onClick`.** Not focusable, not keyboard-operable, not announced. Use `<button>`.
- **Error boundaries do not catch async errors.** Handle those where they occur.
- **Dark mode retrofitted at the end.** Do it as you go.
- **Client validation treated as security.** The server validates. Always.

---

## Checkpoint

- [ ] The app is styled and legible in light and dark mode
- [ ] Every input has a visible, associated label
- [ ] Zod validates every API response; no `as T` remains
- [ ] Error boundaries wrap the app and the charts
- [ ] Loading, error, and empty states exist for every fetch
- [ ] You can complete the full wizard with the keyboard alone
- [ ] Lighthouse accessibility is ≥ 95

Commit: `git commit -m "Module 9: styling, accessible forms, runtime validation"`
