# Module 8 — Tables and charts

**Goal:** replace `st.dataframe` with a real table, and add the visualizations Streamlit made
awkward. This is the module where your data background pays off — and where you learn that most
charting mistakes are *design* mistakes, not code mistakes.

---

## 1. Tables: `st.dataframe`, unpacked

[`streamlit_script.py:171`](../front_end/streamlit_script.py#L171) is one line:

```python
st.dataframe(pd.DataFrame(ui_config.dataframe), use_container_width=True)
```

That one line hides sorting, column sizing, and scrolling. You are about to build those, and you
should know why it is worth it:

- **You control the columns.** The commit history notes the cluster table currently shows three ID
  columns — an artifact of dumping a DataFrame straight to the UI. Explicit columns fix that by
  construction.
- **You control formatting.** Win rates as `54.2%`, not `0.5423871`.
- **You control interaction.** Clicking a row *is* selecting a cluster, rather than reading an ID
  from a table and then finding it again in a separate dropdown
  ([lines 169-185](../front_end/streamlit_script.py#L169-L185)).

That last point is a genuine UX bug in the current app, and you are going to fix it.

### TanStack Table

```bash
npm install @tanstack/react-table
```

It is **headless**: it computes sorting, filtering, and row models, and renders nothing. You supply
the markup. That is more code than `st.dataframe` and it is why the result can actually be good.

```tsx
// src/components/ClusterTable.tsx
import {
  createColumnHelper, flexRender, getCoreRowModel, getSortedRowModel,
  useReactTable, type SortingState,
} from "@tanstack/react-table";
import { useState } from "react";
import type { ClusterRow } from "@/types/wizard";

const columnHelper = createColumnHelper<ClusterRow>();

const columns = [
  columnHelper.accessor("id", { header: "Cluster", cell: (info) => `#${info.getValue()}` }),
  columnHelper.accessor("tags", { header: "Semantic tags" }),
  columnHelper.accessor("description", { header: "Description", enableSorting: false }),
];

interface ClusterTableProps {
  rows: ClusterRow[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}

export function ClusterTable({ rows, selectedId, onSelect }: ClusterTableProps) {
  const [sorting, setSorting] = useState<SortingState>([]);

  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  return (
    <table>
      <thead>
        {table.getHeaderGroups().map((group) => (
          <tr key={group.id}>
            {group.headers.map((header) => (
              <th
                key={header.id}
                aria-sort={
                  header.column.getIsSorted() === "asc" ? "ascending"
                  : header.column.getIsSorted() === "desc" ? "descending"
                  : undefined
                }
              >
                {header.column.getCanSort() ? (
                  <button type="button" onClick={header.column.getToggleSortingHandler()}>
                    {flexRender(header.column.columnDef.header, header.getContext())}
                  </button>
                ) : (
                  flexRender(header.column.columnDef.header, header.getContext())
                )}
              </th>
            ))}
          </tr>
        ))}
      </thead>
      <tbody>
        {table.getRowModel().rows.map((row) => (
          <tr
            key={row.id}
            onClick={() => onSelect(row.original.id)}
            aria-selected={row.original.id === selectedId}
          >
            {row.getVisibleCells().map((cell) => (
              <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
```

Three things to notice:

- `createColumnHelper<ClusterRow>()` makes column definitions type-safe. `accessor("tag")` fails to
  compile because `ClusterRow` has no such key — the whole Module 1 investment, still paying.
- **The data prop must be referentially stable.** Passing `data={rows.filter(...)}` inline creates a
  new array every render and the table recomputes everything, every time. Compute it in `useMemo`
  or above the component. This is Module 5's dependency-array trap, in a new outfit.
- `aria-sort` and a real `<button>` in the header are not garnish. A `<div onClick>` is invisible to
  keyboard and screen-reader users; a `<button>` gets focus, Enter, and Space for free. Prefer the
  semantic element over rebuilding its behaviour.

---

## 2. Charts: choose the form before the color

The most common charting error is picking a chart type by habit. Pick it by **the job the reader has
to do**:

| The reader must… | Form | Color job |
|---|---|---|
| Compare magnitudes | bar | sequential — one hue, more is darker |
| Tell distinct series apart | grouped bar / multi-line | categorical |
| See above/below a baseline | **diverging** bar | diverging — two hues, neutral middle |
| Read one headline number | **stat tile**, not a one-bar chart | — |
| Compare 8+ labelled things | a **table** | — |

Two rules to take on faith and never break:

- **Never a dual-axis chart.** Two y-scales on one plot lets the author manufacture any correlation
  they like. Two measures → two charts, or index both to a common base.
- **Never generate more hues to fit more series.** Past ~6, fold the tail into "Other" or facet
  into small multiples. A ninth generated hue is indistinguishable from an existing one for a
  colorblind reader.

### The palette

Use a palette that has been checked for colorblind separation and contrast — do not pick colors by
eye, and do not let a charting library's defaults decide. The values below come from a validated
reference palette; if you substitute your own, run them through a CVD/contrast validator before
shipping.

```css
/* src/styles/viz.css */
.viz-root {
  color-scheme: light;
  --surface-1:      #fcfcfb;
  --text-primary:   #0b0b0b;
  --text-secondary: #52514e;
  --grid:           #e6e5e1;

  /* sequential (magnitude): one blue hue, light → dark */
  --seq-200: #9ec5f4;
  --seq-350: #5598e7;
  --seq-450: #2a78d6;
  --seq-600: #184f95;

  /* diverging (polarity): blue ↔ red, neutral gray midpoint */
  --div-pos:  #2a78d6;
  --div-mid:  #f0efec;
  --div-neg:  #e34948;
}

@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --text-primary: #ffffff; --text-secondary: #c3c2b7; --grid: #383835;
    --seq-200: #9ec5f4; --seq-350: #5598e7; --seq-450: #3987e5; --seq-600: #184f95;
    --div-pos: #3987e5; --div-mid: #383835; --div-neg: #e66767;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --surface-1: #1a1a19; --text-primary: #ffffff; --text-secondary: #c3c2b7; --grid: #383835;
  --seq-200: #9ec5f4; --seq-350: #5598e7; --seq-450: #3987e5; --seq-600: #184f95;
  --div-pos: #3987e5; --div-mid: #383835; --div-neg: #e66767;
}
```

Dark mode is a **selected** set of steps validated against the dark surface, not an automatic
inversion. Flipping colors programmatically reliably produces something unreadable.

---

## 3. Build: the residual profile chart

This is the best chart this app can have, and it is a textbook diverging case.

The clustering pipeline computes each champion's **residual vector** — its deviation from its
cluster centroid. Residuals are *signed deviations from a baseline*, which is precisely what a
diverging bar chart is for: positive one hue, negative the other, neutral gray at zero. Using a
categorical palette here would be wrong, because the series are not identities — they are
magnitudes with a direction.

```bash
npm install recharts
```

```tsx
// src/components/ResidualProfile.tsx
import {
  Bar, BarChart, CartesianGrid, Cell, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

export interface Residual {
  feature: string;
  value: number;   // signed deviation from the cluster centroid
}

interface ResidualProfileProps {
  champion: string;
  residuals: Residual[];
}

export function ResidualProfile({ champion, residuals }: ResidualProfileProps) {
  // Largest absolute deviations first: the reader wants the champion's distinguishing traits.
  const ordered = [...residuals].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 10);

  return (
    <figure className="viz-root">
      <figcaption>
        <strong>{champion}</strong> vs. its cluster average
        <span> Bars right of the line are above the cluster centroid; left, below.</span>
      </figcaption>

      <ResponsiveContainer width="100%" height={340}>
        <BarChart data={ordered} layout="vertical" margin={{ left: 8, right: 24 }}>
          <CartesianGrid horizontal={false} stroke="var(--grid)" />
          <XAxis type="number" stroke="var(--text-secondary)" tickLine={false} />
          <YAxis
            type="category"
            dataKey="feature"
            width={140}
            stroke="var(--text-secondary)"
            tickLine={false}
            axisLine={false}
          />
          <ReferenceLine x={0} stroke="var(--text-secondary)" />
          <Tooltip
            cursor={{ fill: "var(--grid)", fillOpacity: 0.3 }}
            formatter={(v: number) => [v.toFixed(3), "Residual"]}
          />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {ordered.map((row) => (
              <Cell
                key={row.feature}
                fill={row.value >= 0 ? "var(--div-pos)" : "var(--div-neg)"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <details>
        <summary>View as table</summary>
        <table>
          <thead><tr><th>Feature</th><th>Residual</th></tr></thead>
          <tbody>
            {ordered.map((r) => (
              <tr key={r.feature}><td>{r.feature}</td><td>{r.value.toFixed(3)}</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
```

Design decisions worth naming, because each is a rule and not a preference:

- **Horizontal bars.** Feature names are long; horizontal layout gives them room without rotated
  labels, which are slow to read.
- **Sorted by absolute magnitude, top 10.** The chart answers "what makes this champion unusual?",
  so the largest deviations come first and the tail is cut. A chart with 40 bars answers nothing.
- **`ReferenceLine` at zero.** A diverging chart is meaningless without a visible baseline.
- **`radius={[0, 4, 4, 0]}`** rounds only the data end; the baseline end stays square and anchored.
- **A table view in `<details>`.** Required, not optional — it is the fallback for screen readers
  and for anyone who cannot distinguish the two hues.
- **`isAnimationActive={false}`.** Entry animations on data charts delay reading and add nothing.

### And the sequential case

For the recommended champions' win rates — magnitude, no polarity — use **one hue**, and give the
single series direct labels instead of a legend:

```tsx
<Bar dataKey="winRate" fill="var(--seq-450)" radius={[0, 4, 4, 0]}>
  <LabelList dataKey="winRate" position="right" formatter={(v: number) => percent(v)} />
</Bar>
```

One series needs no legend — the title names it. Two or more always do.

---

## 4. Wire it into the flow

Two places benefit immediately:

1. **`SelectboxPrompt`** — swap the plain table for `ClusterTable`, and make row-clicking select the
   cluster. The separate dropdown disappears. The prompt still submits `prompt.choices` values, so
   the backend contract is untouched.

2. **`ChampionInfo`** — add `ResidualProfile` beside the tags and description. This needs residual
   data the API does not yet return, so extend the backend: add `residuals: list[Residual]` to a new
   `ChampionInfoPrompt` in `schemas.py`, populate it from `champion_residuals_df` in
   [`_pull_tags_and_descriptions`](../llm_integration/recommender_system_flow.py#L768-L793), and
   regenerate the types.

That last task is the point of the whole course arc: a full-stack feature, from pandas to Pydantic
to generated TypeScript to a validated chart, with the compiler checking every seam. Do it
end-to-end and you will have understood the architecture.

---

## Exercises

1. Add a text filter above `ClusterTable` using TanStack Table's `getFilteredRowModel`. Confirm you
   pass a memoized `data` array.

2. Fix the three-ID-column problem: define the visible columns explicitly and confirm extra fields
   in the payload never reach the screen.

3. Build a `StatTile` component (value, label, optional delta) and use it for "champions analyzed"
   and "cluster size". Then explain why a one-bar bar chart would be worse.

4. **Make a deliberately bad chart**, then fix it: plot win rate and play rate on a dual y-axis,
   look at how easy it is to imply a correlation, then split it into two charts sharing an x-axis.

5. Add keyboard support to `ClusterTable` rows: arrow keys move, Enter selects. Then reconsider —
   would a `<button>` inside each row have given you this for free? (It would. That is the lesson:
   reach for the semantic element first.)

6. Take the residual chart to a colorblindness simulator (Chrome DevTools → Rendering → Emulate
   vision deficiencies). Check deuteranopia and protanopia. Note that the `<details>` table is what
   makes the chart *safe*, not the colors alone.

---

## Traps

- **Inline `data={rows.filter(...)}`** → new reference each render → recompute each render.
- **Dual-axis charts.** Never.
- **Rainbow sequential scales.** One hue, light to dark. Rainbow ramps imply category boundaries
  that do not exist in continuous data.
- **A hue at a diverging midpoint.** The middle must be neutral gray, or "no deviation" reads as a
  value.
- **Color as the only encoding.** Always pair it with labels, a legend, or a table view.
- **Auto-inverting for dark mode.** Choose dark steps and validate them against the dark surface.
- **Charting every number.** A table is often the honest answer, and a stat tile beats a one-bar
  chart every time.
- **Animating data charts.** It delays comprehension. Turn it off.
- **Rendering 500 rows.** Add `@tanstack/react-virtual` past a few hundred; the DOM is not a
  DataFrame.

---

## Checkpoint

- [ ] `ClusterTable` sorts, is keyboard-accessible, and selects on row click
- [ ] The three-ID-column issue is gone
- [ ] `ResidualProfile` renders diverging bars with a zero baseline and a table fallback
- [ ] Charts are readable in both light and dark mode, and under a CVD simulator
- [ ] You can state the form → color rule without looking
- [ ] You can explain why residuals get diverging color and win rates get sequential

Commit: `git commit -m "Module 8: cluster table and residual visualization"`
