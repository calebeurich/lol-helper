# Module 3 — Components, JSX, and props

**Goal:** understand what a React component actually *is*, write JSX without fighting it, type props
properly, and build the static rendering layer for every prompt variant.

No state yet. Everything this module is a pure function of its inputs — which is the right way to
meet React.

---

## 1. A component is a function that returns UI

```tsx
function ChampionCard({ name, description }: { name: string; description: string }) {
  return (
    <div>
      <strong>{name}</strong> — {description}
    </div>
  );
}
```

That is the whole concept. A component takes an object of inputs (**props**) and returns a
description of UI. React calls it, gets that description, and figures out what to change in the
actual page.

Two rules, both enforced:

1. **The name must start with a capital letter.** `<ChampionCard />` is your component;
   `<div />` is an HTML element. Lowercase means HTML. This is not a style convention — it is how
   the compiler tells them apart.
2. **Components must be pure.** Same props in, same UI out. No network calls, no mutation of
   anything outside the function, no `Math.random()` in the render body. Side effects have a
   designated place (Module 5), and putting them here causes bugs that only appear intermittently.

> **The Streamlit bridge.** `st.markdown(f"**• {champ}** — {desc}")` *performs* an output as a side
> effect of running the script. `<ChampionCard name={champ} description={desc} />` *describes* the
> output and hands it back for React to apply. Streamlit's model is imperative and top-to-bottom;
> React's is declarative and tree-shaped. Everything else follows from that difference.

### The file extension matters

Files containing JSX must be `.tsx`, not `.ts`. Types go in `.ts`; components go in `.tsx`.

---

## 2. JSX: it is a function call wearing a costume

JSX looks like HTML inside your TypeScript. It compiles to plain function calls:

```tsx
<div className="card">Hello</div>
// compiles to roughly:
jsx("div", { className: "card", children: "Hello" })
```

Because it is an expression, it can be assigned, returned, stored in arrays, and passed as an
argument. There is no template language here — you have the whole of TypeScript available, and JSX
is just values.

### Syntax rules

```tsx
// Braces escape into TypeScript
<h1>{championName}</h1>
<p>{`${wins} / ${losses}`}</p>
<div>{champions.length > 0 && <ChampionList items={champions} />}</div>

// Attributes take strings or braced expressions
<input placeholder="Username#TAG" />
<input placeholder={prompt.placeholder ?? "Username#TAG"} />

// Self-close anything without children
<br />
<ChampionCard name="Ahri" description="burst mage" />

// One root element per return. Use a Fragment to avoid a pointless wrapper div:
return (
  <>
    <h2>{title}</h2>
    <ul>{items}</ul>
  </>
);
```

Attribute names differ from HTML in three places worth memorizing, because the error messages are
unhelpful:

| HTML | JSX | Why |
|---|---|---|
| `class` | `className` | `class` is a reserved word |
| `for` | `htmlFor` | same |
| `onclick` | `onClick` | camelCase for all event handlers |
| `style="color: red"` | `style={{ color: "red" }}` | an object, camelCased keys |

That double brace in `style={{ }}` is not special syntax: the outer brace escapes to TypeScript,
the inner one is an object literal.

### What renders and what does not

```tsx
{null}         {undefined}      {false}      // render nothing — this is the useful part
{0}                                          // renders "0"  ← the trap
{"text"}       {42}                          // render as text
{[<A key="1" />, <B key="2" />]}             // arrays render each element
{{ a: 1 }}                                   // ❌ error: objects are not valid children
```

The `{0}` case causes a classic bug:

```tsx
{champions.length && <ChampionList items={champions} />}   // ❌ renders "0" when empty
{champions.length > 0 && <ChampionList items={champions} />} // ✅
```

`&&` returns its left operand when falsy, and React renders `0` as text. Always compare explicitly.
This is the same family of mistake as `||` for defaults in Module 1 — JavaScript's falsy rules are
a persistent tax, and explicitness is the only reliable defence.

---

## 3. Props, typed

Props arrive as a single object. Destructure in the parameter list and type it with an interface:

```tsx
interface ChampionCardProps {
  name: string;
  description: string;
  isPrimary?: boolean;
}

export function ChampionCard({ name, description, isPrimary = false }: ChampionCardProps) {
  return (
    <div className={isPrimary ? "card card--primary" : "card"}>
      <strong>{name}</strong>
      {description && <span> — {description}</span>}
    </div>
  );
}
```

Props are **read-only**. Never assign to one. They are function arguments, and reassigning them
does nothing useful — React will pass the same value again on the next render.

Notice the interface is doing real work: `<ChampionCard name="Ahri" />` fails to compile because
`description` is required, and `<ChampionCard name="Ahri" desc="..." />` fails because `desc` is
not a prop. That is the entire class of "I renamed a prop and missed a call site" bug, gone.

### Children

```tsx
interface PanelProps {
  title: string;
  children: React.ReactNode;
}

export function Panel({ title, children }: PanelProps) {
  return (
    <section>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

// used as:
<Panel title="Recommendations">
  <ChampionCard name="Ahri" description="burst mage" />
</Panel>
```

`children` is the content between the tags — the mechanism for composition, and the reason React
needs no equivalent of template inheritance. `React.ReactNode` is the type for "anything
renderable".

### Typing event handlers passed as props

```tsx
interface ChoiceButtonsProps {
  choices: string[];
  onSelect: (choice: string) => void;
}
```

Functions as props are how children talk to parents. `onSelect` is a callback the parent supplies;
the child calls it. That is the entire data-flow story in React: **props down, callbacks up.** Get
this straight now and Module 7 will be easy.

---

## 4. Rendering lists, and the `key` rule

```tsx
export function ChampionList({ champions, descriptions }: ChampionListProps) {
  return (
    <ul>
      {champions.map((champion) => (
        <ChampionCard
          key={champion}
          name={champion}
          description={descriptions[champion] ?? ""}
        />
      ))}
    </ul>
  );
}
```

`.map()` over an array producing elements — Module 2's array methods, now producing UI. It is a
list comprehension that yields DOM.

**Every element in a list needs a stable, unique `key`.** React uses keys to match elements across
re-renders and decide what to move, keep, or destroy. Without them you get a warning, and worse,
subtle bugs where an input's typed value jumps to the wrong row after a re-order.

- ✅ `key={champion}` — a stable domain identifier
- ✅ `key={row.id}` — a real ID
- ⚠️ `key={index}` — only if the list is never reordered, filtered, or inserted into
- ❌ `key={Math.random()}` — destroys and recreates everything every render

For this app, champion names and cluster IDs are natural keys. Use them.

---

## 5. Build: the prompt components

Create `src/components/`. Each component maps to one `Prompt` variant from Module 1, and the whole
set replaces
[`streamlit_script.py:112-200`](../front_end/streamlit_script.py#L112-L200).

**`src/components/ChoiceButtons.tsx`** — replaces the `st.button` branch:

```tsx
interface ChoiceButtonsProps {
  choices: string[];
  onSelect: (choice: string) => void;
  disabled?: boolean;
}

export function ChoiceButtons({ choices, onSelect, disabled = false }: ChoiceButtonsProps) {
  return (
    <div className="choices">
      {choices.map((choice) => (
        <button
          key={choice}
          type="button"
          disabled={disabled}
          onClick={() => onSelect(choice)}
        >
          {choice}
        </button>
      ))}
    </div>
  );
}
```

Compare to the Streamlit original, which had to branch on `len(choices) <= 5` to decide between
columns and a stacked layout ([lines 118-128](../front_end/streamlit_script.py#L118-L128)). Here
layout is CSS's job (Module 9), so the component stays about *behaviour*. That separation is worth
noticing — it is one of the concrete wins of moving off Streamlit.

**`src/components/ChampionList.tsx`** — replaces the recommendation loop at
[lines 64-74](../front_end/streamlit_script.py#L64-L74):

```tsx
import type { Recommendations } from "@/types/wizard";

interface RecommendationsViewProps {
  recommendations: Recommendations;
}

export function RecommendationsView({ recommendations }: RecommendationsViewProps) {
  return (
    <div>
      {Object.entries(recommendations).map(([key, category]) => (
        <section key={key}>
          <h3>{category.title}</h3>
          <ul>
            {category.champions.map((champion) => (
              <li key={champion}>
                <strong>{champion}</strong>
                {category.descriptions[champion] ? ` — ${category.descriptions[champion]}` : null}
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
```

Also build, following the same pattern:

- **`LoadingIndicator.tsx`** — props `{ message: string }`; replaces `st.spinner`
- **`ErrorPanel.tsx`** — props `{ message: string; onRestart: () => void }`; replaces `st.error` +
  the "Start Over" button
- **`ChampionInfo.tsx`** — props for champion/cluster tags and descriptions plus `onContinue`;
  replaces the markdown blob at
  [`recommender_system_flow.py:413-423`](../llm_integration/recommender_system_flow.py#L413-L423)

**`src/components/PromptRenderer.tsx`** — the dispatcher, and the point of the whole exercise:

```tsx
import { assertNever, type Prompt } from "@/types/wizard";
import { ChoiceButtons } from "./ChoiceButtons";
import { LoadingIndicator } from "./LoadingIndicator";
import { ErrorPanel } from "./ErrorPanel";
import { RecommendationsView } from "./ChampionList";

interface PromptRendererProps {
  prompt: Prompt;
  onSubmit: (value: string) => void;
  onRestart: () => void;
}

export function PromptRenderer({ prompt, onSubmit, onRestart }: PromptRendererProps) {
  switch (prompt.kind) {
    case "button":
      return <ChoiceButtons choices={prompt.choices} onSelect={onSubmit} />;
    case "continue":
      return <ChoiceButtons choices={["Continue →"]} onSelect={() => onSubmit("__continue__")} />;
    case "loading":
      return <LoadingIndicator message={prompt.question} />;
    case "results":
      return <RecommendationsView recommendations={prompt.recommendations} />;
    case "error":
      return <ErrorPanel message={prompt.message} onRestart={onRestart} />;
    case "text":
    case "dropdown":
    case "selectbox":
      return <p>TODO — Module 4</p>;   // these need state
    default:
      return assertNever(prompt);
  }
}
```

Look at what you just built. It is the same dispatch as
[`streamlit_script.py:117-192`](../front_end/streamlit_script.py#L117-L192), but the compiler now
guarantees three things the Python version cannot: every variant is handled, `prompt.choices`
exists wherever you read it, and adding a variant breaks the build until you handle it.

The three `TODO` cases need to remember what the user has typed or selected before they submit —
which is state. That is Module 4.

---

## Exercises

1. Build `ChampionInfo.tsx` from the Streamlit markdown blob at
   [`recommender_system_flow.py:413-423`](../llm_integration/recommender_system_flow.py#L413-L423).
   Give it real structure — headings and definition lists — instead of one bold-tagged string. This
   is the first place the React version is plainly better than the original; enjoy it.

2. Render `PromptRenderer` from `App.tsx` with a hardcoded prompt:
   ```tsx
   const prompt: Prompt = {
     kind: "button",
     question: "What is your desired role?",
     choices: ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"],
   };
   ```
   Pass `onSubmit={(v) => console.log(v)}`. Click through and watch the browser console.

3. Add a `variant?: "primary" | "secondary"` prop to `ChoiceButtons` and use it to set a class.
   Note that the union type means autocomplete offers you exactly two options and typos fail to
   compile.

4. Deliberately trigger the `key` warning: render a list without keys and read the console. Then
   add `key={index}`, reverse the array, and reason about why that is risky.

5. Write `<Panel>` with a `children` prop and wrap each recommendation category in it. Then answer:
   why can `children` not be typed as `string`?

---

## Traps

- **`class` → `className`.** You will do this a dozen times before it sticks.
- **`{0}` renders.** Guard with `length > 0`, never bare `length &&`.
- **Missing `key`, or `key={Math.random()}`.** The first warns; the second silently destroys state
  and performance.
- **A component defined inside another component** is redefined on every render, so React treats it
  as a brand-new type and throws away its entire subtree — including any state and focus. Always
  define components at module top level.
- **Returning multiple roots.** Wrap in `<>...</>`.
- **Calling a component as a function** — `ChampionCard({name: "Ahri"})` instead of
  `<ChampionCard name="Ahri" />`. It sometimes appears to work and then breaks in confusing ways.
  Always use JSX.
- **Mutating props.** They are inputs. If you want to change something, ask the parent via a
  callback.
- **Reaching for `useEffect` because the data is not there yet.** Not yet. This module is pure
  functions of props; keep it that way until Module 5.

---

## Checkpoint

- [ ] `src/components/` holds `ChoiceButtons`, `ChampionList`, `LoadingIndicator`, `ErrorPanel`,
      `ChampionInfo`, `PromptRenderer`
- [ ] `PromptRenderer` switches exhaustively over `Prompt` with `assertNever`
- [ ] Clicking a role button logs the value to the console
- [ ] `npm run typecheck` passes
- [ ] You can explain "props down, callbacks up" and why components must be pure

Commit: `git commit -m "Module 3: static prompt components"`
