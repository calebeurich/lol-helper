# Module 4 — State and events

**Goal:** understand React's re-render model by contrasting it with Streamlit's rerun model, use
`useState` correctly, and finish the three interactive prompt variants.

By the end of this module the wizard is fully clickable against mock data.

---

## 1. The re-render model — you already half know this

Streamlit's execution model:

```
user clicks → ENTIRE SCRIPT reruns top to bottom
            → st.session_state values survive the rerun
            → widgets are redrawn from scratch
```

React's execution model:

```
user clicks → setState is called
            → React re-runs THAT COMPONENT'S function (and its children)
            → useState values survive the re-run
            → React diffs the returned UI against the last one and patches only the differences
```

These are the same idea at different granularity. Streamlit reruns a *script*; React reruns a
*function*. Both persist state in a side channel that survives the rerun. If you have internalized
"my Streamlit script runs again from the top every time someone clicks something," you have already
internalized the hard part of React.

Three differences that matter in practice:

1. **Granularity.** React re-runs only the component whose state changed, plus its subtree.
   Streamlit reruns everything, which is why it needs `@st.cache_data` so urgently.
2. **Diffing.** React compares the new UI description to the old one and touches only what changed,
   so scroll position, focus, and typed text survive. Streamlit redraws widgets and relies on keys
   to reattach state — which is why `streamlit_script.py` is full of `key="text_input"`,
   `key=f"btn_{choice}"`, and so on.
3. **No `st.rerun()` needed.** Calling a state setter *is* the rerun request. The explicit
   `st.rerun()` calls at [lines 79, 100, 200](../front_end/streamlit_script.py#L200) have no React
   equivalent — and looking for one is a common early mistake.

---

## 2. `useState`

```tsx
import { useState } from "react";

export function UsernameInput({ onSubmit }: { onSubmit: (value: string) => void }) {
  const [value, setValue] = useState("");

  return (
    <form onSubmit={(e) => { e.preventDefault(); onSubmit(value); }}>
      <input value={value} onChange={(e) => setValue(e.target.value)} />
      <button type="submit">Submit</button>
    </form>
  );
}
```

`useState` returns a pair: the current value and a setter. That is array destructuring from
Module 2 — the names are yours to choose, and `[thing, setThing]` is the universal convention.

```tsx
const [value, setValue] = useState("");                    // inferred: string
const [count, setCount] = useState(0);                     // number
const [champion, setChampion] = useState<string | null>(null);  // needs the annotation
const [rows, setRows] = useState<ClusterRow[]>([]);        // needs it too
```

Annotate when the initial value does not tell the whole story. `useState(null)` alone infers `null`
and nothing else, so you must write `useState<string | null>(null)`.

### What actually happens on `setValue`

```tsx
const [value, setValue] = useState("");

function handleChange(next: string) {
  setValue(next);
  console.log(value);   // ← still the OLD value. Always.
}
```

**State updates are not immediate.** `value` is a `const` captured by this particular render; it
cannot change. `setValue` schedules a re-render, and the *next* run of the function gets the new
value. This is the single most confusing thing about `useState` for newcomers, and it has a name —
each render "closes over" its own snapshot of state.

The Python instinct is that `x = 5` makes `x` be 5 on the next line. Here, `setValue(5)` is closer
to sending a message: *"next time you run me, `value` should be 5."*

### Updater functions

When the new state depends on the old, pass a function instead of a value:

```tsx
setRetryCount(retryCount + 1);        // ⚠️ uses this render's snapshot
setRetryCount((prev) => prev + 1);    // ✅ always uses the latest
```

With two rapid calls the first form loses an update (both read the same stale `retryCount`); the
second is correct. Use the updater form whenever the next value derives from the previous — it
costs nothing and removes a whole bug category. The retry logic at
[`recommender_system_flow.py:687`](../llm_integration/recommender_system_flow.py#L687)
(`self.state.retry_count += 1`) is exactly this shape.

### Immutability is required

React decides whether to re-render by comparing the old and new state with `Object.is` — a
reference check. Mutating an object leaves the reference identical, so React concludes nothing
changed and skips the render.

```tsx
// ❌ Nothing happens. Same array reference.
champions.push("Ahri");
setChampions(champions);

// ✅ New array.
setChampions([...champions, "Ahri"]);

// ❌ Same object reference.
state.role = "TOP";
setState(state);

// ✅ New object.
setState({ ...state, role: "TOP" });
```

This is Module 2's spread syntax doing load-bearing work. The Python code mutates `self.state`
freely — `self.state.role = value` at
[line 499](../llm_integration/recommender_system_flow.py#L499) — and that is fine there. In React
it silently does nothing, and you will lose twenty minutes to it at least once.

Useful immutable patterns:

```tsx
setItems([...items, newItem]);                              // append
setItems(items.filter((i) => i.id !== targetId));           // remove
setItems(items.map((i) => (i.id === id ? { ...i, done: true } : i)));   // update one
setRecord({ ...record, [key]: value });                     // set a computed key
```

---

## 3. Events

```tsx
<button onClick={() => onSelect(choice)}>{choice}</button>
<input onChange={(e) => setValue(e.target.value)} />
<form onSubmit={(e) => { e.preventDefault(); submit(); }}>
<select onChange={(e) => setChoice(e.target.value)}>
```

- Handlers are camelCase and take a *function*, not a call. `onClick={handleClick()}` calls it
  during render — a bug that usually shows up as an infinite loop.
- `e.preventDefault()` on form submit stops the browser's default full-page reload.
- Event types are inferred when the handler is inline. When you extract one, annotate:
  ```tsx
  function handleChange(e: React.ChangeEvent<HTMLInputElement>) { setValue(e.target.value); }
  function handleClick(e: React.MouseEvent<HTMLButtonElement>) { /* ... */ }
  ```
  Hover the inline version to discover the type rather than memorizing the list.

**Prefer `<form onSubmit>` over `<button onClick>` for text input.** It gives you Enter-to-submit
for free and is what screen readers expect. The Streamlit version required a separate Submit button
click ([lines 141-145](../front_end/streamlit_script.py#L141-L145)) with no Enter support; you get
better behaviour for less code.

---

## 4. Controlled inputs

An input whose value comes from state and whose changes write back to state is **controlled**:

```tsx
<input value={value} onChange={(e) => setValue(e.target.value)} />
```

State is the single source of truth; the DOM just reflects it. Do this by default — it makes
validation, resets, and derived UI straightforward.

Two failure modes to recognize:

```tsx
<input value={value} />                    // ❌ read-only: typing does nothing, React warns
<input value={value ?? ""} onChange={...} />  // ✅ never pass null/undefined to value
```

Passing `undefined` to `value` flips the input to *uncontrolled*, and React warns loudly about the
switch. Always coalesce.

---

## 5. Derived state: compute it, do not store it

The most common `useState` mistake is storing what you can calculate:

```tsx
// ❌ two sources of truth that can disagree
const [champions, setChampions] = useState<string[]>([]);
const [count, setCount] = useState(0);

// ✅ one source of truth
const [champions, setChampions] = useState<string[]>([]);
const count = champions.length;
```

Ask of every piece of state: *can I derive this from other state or props?* If yes, derive it.
Re-renders are cheap; inconsistent state is expensive. This is the same discipline as not
denormalizing a column you can compute — and as a data engineer you already have the instinct.

Applied to this project: `isDone` should not be state. It is
`prompt.kind === "results" || prompt.kind === "error"` — derived from the prompt, exactly as
[`is_done()`](../llm_integration/recommender_system_flow.py#L642-L644) derives it from
`current_step` rather than storing a flag.

---

## 6. Build: the interactive prompts

Fill in the three `TODO` cases from Module 3.

**`src/components/TextPrompt.tsx`** — replaces
[`streamlit_script.py:133-145`](../front_end/streamlit_script.py#L133-L145):

```tsx
import { useState } from "react";

interface TextPromptProps {
  placeholder?: string;
  onSubmit: (value: string) => void;
}

export function TextPromptInput({ placeholder, onSubmit }: TextPromptProps) {
  const [value, setValue] = useState("");
  const trimmed = value.trim();

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (trimmed) onSubmit(trimmed);
      }}
    >
      <input
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder={placeholder ?? ""}
        aria-label="Answer"
      />
      <button type="submit" disabled={!trimmed}>Submit</button>
    </form>
  );
}
```

Note `disabled={!trimmed}` — derived, not stored. The Streamlit version showed a warning *after* an
empty submit ([line 145](../front_end/streamlit_script.py#L145)); disabling the button prevents the
mistake instead of reporting it. Preventing beats reporting.

**`src/components/DropdownPrompt.tsx`** — replaces
[lines 150-164](../front_end/streamlit_script.py#L150-L164):

```tsx
import { useState } from "react";

interface DropdownPromptProps {
  choices: string[];
  placeholder?: string;
  onSubmit: (value: string) => void;
}

export function DropdownPrompt({ choices, placeholder, onSubmit }: DropdownPromptProps) {
  const [selected, setSelected] = useState("");

  return (
    <div>
      <select value={selected} onChange={(e) => setSelected(e.target.value)} aria-label="Select an option">
        <option value="" disabled>{placeholder ?? "Choose an option"}</option>
        {choices.map((choice) => (
          <option key={choice} value={choice}>{choice}</option>
        ))}
      </select>
      <button type="button" disabled={!selected} onClick={() => onSubmit(selected)}>
        Confirm
      </button>
    </div>
  );
}
```

**`src/components/SelectboxPrompt.tsx`** — the cluster picker with its table
([lines 169-185](../front_end/streamlit_script.py#L169-L185)). Same as the dropdown, plus a table
of `prompt.rows` above it. Render a plain `<table>` for now; Module 8 replaces it with something
sortable.

Then wire them into `PromptRenderer`:

```tsx
case "text":
  return <TextPromptInput placeholder={prompt.placeholder} onSubmit={onSubmit} />;
case "dropdown":
  return <DropdownPrompt choices={prompt.choices} placeholder={prompt.placeholder} onSubmit={onSubmit} />;
case "selectbox":
  return <SelectboxPrompt choices={prompt.choices} rows={prompt.rows} onSubmit={onSubmit} />;
```

The `assertNever` default is now genuinely unreachable, and the compiler knows it.

**`src/App.tsx`** — a mock-driven wizard. Hardcode a small array of prompts and step through them
on submit. No network yet:

```tsx
import { useState } from "react";
import { PromptRenderer } from "@/components/PromptRenderer";
import type { Prompt } from "@/types/wizard";

const MOCK_PROMPTS: Prompt[] = [
  { kind: "button", question: "What is your desired role?", choices: ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] },
  { kind: "button", question: "Do you wish to use your own data?", choices: ["Yes", "No"] },
  { kind: "text", question: "Enter your account Username and Tag:", placeholder: "Username#TAG" },
  { kind: "loading", question: "Fetching your account data..." },
  {
    kind: "results",
    recommendations: {
      similar_playstyle: {
        title: "Champions played by users with a similar playstyle to yours",
        champions: ["Ahri", "Orianna", "Syndra"],
        descriptions: { Ahri: "Mobile burst mage", Orianna: "Control mage", Syndra: "Long-range burst" },
      },
    },
  },
];

export function App() {
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<string[]>([]);

  const prompt = MOCK_PROMPTS[index];
  if (!prompt) return <p>Out of prompts.</p>;   // noUncheckedIndexedAccess earns its keep

  return (
    <main>
      <h1>League Champion Recommender</h1>
      <h2>{"question" in prompt ? prompt.question : ""}</h2>
      <PromptRenderer
        prompt={prompt}
        onSubmit={(value) => {
          setAnswers((prev) => [...prev, value]);
          setIndex((prev) => prev + 1);
        }}
        onRestart={() => { setIndex(0); setAnswers([]); }}
      />
      <pre>{JSON.stringify(answers, null, 2)}</pre>
    </main>
  );
}
```

That `<pre>` is your debug panel, equivalent to the `st.expander("Debug Info")` at
[`streamlit_script.py:208-213`](../front_end/streamlit_script.py#L208-L213). Keep it until
Module 9.

Also note `"question" in prompt` — the `in` operator narrows a union to just the variants that have
that property. It is the escape hatch for when you want a property most, but not all, variants
share.

---

## Exercises

1. **See the stale closure.** In `TextPromptInput`, add `console.log(value)` immediately after
   `setValue(...)` inside `onChange`. Type "abc" and read the console. Explain why it logs one
   character behind.

2. **Break immutability on purpose.** Change `setAnswers((prev) => [...prev, value])` to
   `answers.push(value); setAnswers(answers);`. Observe the debug panel stop updating. Then explain
   it in one sentence.

3. Add a "Back" button to `App.tsx` that decrements the index and drops the last answer. Then
   consider: why can this app do that when the Streamlit version could not without significant
   rework? (Hint: where does the history live in each?)

4. **Derived vs. stored.** Add `const isDone = prompt.kind === "results" || prompt.kind === "error";`
   and use it to hide the debug panel. Resist adding a `useState` for it.

5. Give `ChoiceButtons` a "selected" visual state that persists after a click, using `useState`
   inside the component. Then argue whether that state belongs in `ChoiceButtons` or in its parent.
   (There is a real answer, and Module 7 formalizes it — but reason it out first.)

---

## Traps

- **Reading state right after setting it.** It has not changed yet. If you need the new value for
  something else, use the local variable you already have, not the state.
- **Mutating instead of replacing.** `push`, `sort`, `splice`, `obj.k = v` on state — all invisible
  to React. Spread first.
- **`onClick={handleClick()}`** calls during render. It is `onClick={handleClick}` or
  `onClick={() => handleClick(arg)}`.
- **Hooks must be called unconditionally, at the top level of a component.** Never inside `if`,
  loops, or nested functions. React tracks hooks by call order, so a conditional hook desynchronizes
  everything after it. The ESLint rule catches this — do not disable it.
- **Storing derived values.** Two sources of truth will disagree eventually.
- **`value={undefined}`** flips an input to uncontrolled mid-life. Coalesce with `?? ""`.
- **State is per-component-instance.** Two `<ChoiceButtons />` have entirely separate state. That is
  a feature, but it surprises people expecting module-level globals.

---

## Checkpoint

- [ ] All eight `Prompt` variants render, three of them interactive
- [ ] You can click through the mock wizard from role selection to results
- [ ] The debug panel shows accumulated answers
- [ ] You can explain why `setX(v); console.log(x)` logs the old value
- [ ] You can explain why `arr.push(); setArr(arr)` does nothing
- [ ] `npm run typecheck` passes

Commit: `git commit -m "Module 4: interactive prompts with local state"`
