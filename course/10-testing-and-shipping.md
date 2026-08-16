# Module 10 — Testing and shipping

**Goal:** test the frontend the way you already test Python, wire up linting and CI, produce a
production build, and deploy. Then know what to learn next.

---

## 1. Vitest — pytest, for the frontend

```bash
npm install -D vitest @vitest/coverage-v8 jsdom \
  @testing-library/react @testing-library/user-event @testing-library/jest-dom
```

```ts
// vite.config.ts
export default defineConfig({
  plugins: [react(), tailwindcss()],
  test: {
    environment: "jsdom",        // a fake DOM, since Node has none
    setupFiles: ["./src/test/setup.ts"],
    globals: true,
  },
});
```

```ts
// src/test/setup.ts
import "@testing-library/jest-dom/vitest";
```

The mapping to pytest is close enough to be uninteresting, which is the point:

| pytest | Vitest |
|---|---|
| `def test_x():` | `it("does x", () => {})` |
| `class TestFoo:` | `describe("Foo", () => {})` |
| `assert x == y` | `expect(x).toBe(y)` (primitives) / `toEqual` (deep) |
| `pytest.raises` | `expect(fn).toThrow()` |
| fixtures | `beforeEach` / plain helper functions |
| `monkeypatch` | `vi.mock()` / `vi.spyOn()` |
| `pytest.mark.parametrize` | `it.each([...])` |

Files are `*.test.ts` / `*.test.tsx`, colocated with the code. Run with `npm run test`.

### Pure logic first

```ts
// src/lib/champions.test.ts
import { describe, expect, it } from "vitest";
import { resolveChampionName, championKey } from "./champions";

describe("resolveChampionName", () => {
  const candidates = ["Kai'Sa", "Lee Sin", "Ahri"];

  it("returns an exact match unchanged", () => {
    expect(resolveChampionName(candidates, "Ahri")).toBe("Ahri");
  });

  it.each([
    ["kaisa", "Kai'Sa"],
    ["LEESIN", "Lee Sin"],
    ["lee sin", "Lee Sin"],
  ])("normalizes %s to %s", (input, expected) => {
    expect(resolveChampionName(candidates, input)).toBe(expected);
  });

  it("returns undefined when nothing matches", () => {
    expect(resolveChampionName(candidates, "Garen")).toBeUndefined();
  });
});
```

These run in milliseconds and catch real bugs. Module 2's helpers are all pure functions — test
them exhaustively, and note that this is only possible because you *extracted* them. The equivalent
logic in `recommender_system_flow.py` is embedded inside `_compute_math_optimization` and cannot be
tested without S3 credentials and a wizard instance. **Testability is a consequence of structure**,
and that is the lesson worth carrying back to your Python.

### Component tests

```tsx
// src/components/ChoiceButtons.test.tsx
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ChoiceButtons } from "./ChoiceButtons";

describe("ChoiceButtons", () => {
  it("calls onSelect with the clicked choice", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();

    render(<ChoiceButtons choices={["TOP", "JUNGLE"]} onSelect={onSelect} />);
    await user.click(screen.getByRole("button", { name: "JUNGLE" }));

    expect(onSelect).toHaveBeenCalledExactlyOnceWith("JUNGLE");
  });

  it("does not fire when disabled", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();

    render(<ChoiceButtons choices={["TOP"]} onSelect={onSelect} disabled />);
    await user.click(screen.getByRole("button", { name: "TOP" }));

    expect(onSelect).not.toHaveBeenCalled();
  });
});
```

**The central principle of React Testing Library:** query the way a user perceives the page, not the
way it is implemented.

```tsx
screen.getByRole("button", { name: "Submit" });   // ✅ best — role + accessible name
screen.getByLabelText("Riot ID");                 // ✅ for form fields
screen.getByText("No clusters found");            // ✅ for content
screen.getByTestId("submit-btn");                 // ⚠️ last resort
container.querySelector(".btn-primary");          // ❌ tests the CSS, not the behaviour
```

The payoff is twofold: refactoring class names and DOM structure does not break your tests, and
**a component that is hard to query by role is usually inaccessible.** If `getByRole("button")`
cannot find your clickable `<div>`, neither can a screen reader. The test suite becomes an
accessibility check you get for free.

Query variants: `getBy*` throws if absent, `queryBy*` returns null (use it to assert absence),
`findBy*` returns a Promise (use it to await async appearance).

### Mocking the API

```tsx
import { vi } from "vitest";
import * as api from "@/lib/api";

vi.spyOn(api, "createSession").mockResolvedValue({
  sessionId: "test-session",
  step: "ASK_ROLE",
  prompt: { kind: "button", question: "What is your desired role?", choices: ["TOP", "JUNGLE"] },
});
```

For anything more than a couple of endpoints, use **MSW** (`msw`), which intercepts at the network
layer so your real `fetch` code — including the Zod validation — is exercised. Mocking the module
skips the part most likely to be wrong.

### What to test, and what not to

- ✅ Pure functions in `src/lib/` — cheap, high value, test thoroughly
- ✅ Component behaviour: clicks call callbacks, states render, disabled means disabled
- ✅ The `PromptRenderer` switch: one test per variant
- ✅ Zod schemas against real captured payloads
- ❌ Implementation details: internal state, hook call counts, class names
- ❌ Third-party libraries: Recharts and TanStack Table have their own tests
- ❌ Chasing 100% coverage. Coverage finds untested code; it does not find untested *behaviour*.

---

## 2. Linting and formatting

```bash
npm install -D eslint @eslint/js typescript-eslint \
  eslint-plugin-react-hooks eslint-plugin-jsx-a11y prettier
```

```js
// eslint.config.js
import js from "@eslint/js";
import tseslint from "typescript-eslint";
import reactHooks from "eslint-plugin-react-hooks";
import jsxA11y from "eslint-plugin-jsx-a11y";

export default tseslint.config(
  js.configs.recommended,
  ...tseslint.configs.recommendedTypeChecked,
  {
    files: ["**/*.{ts,tsx}"],
    languageOptions: { parserOptions: { projectService: true } },
    plugins: { "react-hooks": reactHooks, "jsx-a11y": jsxA11y },
    rules: {
      ...reactHooks.configs.recommended.rules,
      ...jsxA11y.configs.recommended.rules,
      "@typescript-eslint/no-explicit-any": "error",
      "@typescript-eslint/no-floating-promises": "error",
    },
  },
);
```

Three rules are worth more than the rest combined:

- **`react-hooks/rules-of-hooks`** — catches conditional hooks, the bug from Module 4 that produces
  incomprehensible symptoms.
- **`react-hooks/exhaustive-deps`** — catches missing effect dependencies, the bug from Module 5.
  When it complains, fix the dependency; do not silence it. If a correct dependency array causes a
  loop, the effect is wrong.
- **`@typescript-eslint/no-floating-promises`** — catches the un-awaited Promise from Module 5's
  eager-execution gotcha. Python's "coroutine was never awaited" warning, recovered.

Prettier handles formatting. Do not argue about it; run it on save.

---

## 3. CI

`.github/workflows/frontend.yml`:

```yaml
name: frontend
on:
  push: { branches: [main] }
  pull_request:

jobs:
  check:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: web_app/frontend
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 22
          cache: npm
          cache-dependency-path: web_app/frontend/package-lock.json
      - run: npm ci
      - run: npm run typecheck
      - run: npm run lint
      - run: npm run test -- --run
      - run: npm run build
```

`npm ci` installs strictly from the lockfile and fails if `package.json` and the lock disagree — the
reproducible-install command. Never use `npm install` in CI.

**Add a contract-drift check.** Since Module 6 generates types from OpenAPI, CI should verify the
committed file is current:

```yaml
      - run: npm run generate:api && git diff --exit-code src/types/api.generated.ts
```

That requires the backend running in CI, or a committed `openapi.json` exported by a backend test.
The latter is simpler and catches the case that matters: someone changes a Pydantic model and
forgets to regenerate. Without this check, the contract silently drifts and the compile-time
guarantee you built in Module 6 quietly stops being true.

---

## 4. Production build

```bash
npm run build     # → dist/
npm run preview   # serve dist/ locally — ALWAYS check this before deploying
```

`npm run preview` matters because the dev server and the production build differ: minification,
env-var inlining, and asset paths all change. Bugs that appear only in the build are real and
common.

Set the API URL per environment:

```
# .env.development
VITE_API_URL=http://localhost:8000

# .env.production
VITE_API_URL=https://api.your-domain.com
```

Once more, and for the last time: **`VITE_*` values are inlined into the bundle and are public.**
Run `grep -r "VITE_" dist/` and see them. `RIOT_API_KEY` and `AWS_SECRET` never come near this
directory.

### Deployment shape

The frontend is static files; the backend is a Python process:

```
                    ┌─────────────────────────────┐
   Browser ────────►│ CDN / static host           │  dist/  (S3+CloudFront, Vercel, Netlify)
                    └─────────────────────────────┘
        │
        └──/api/──► ┌─────────────────────────────┐
                    │ FastAPI (uvicorn)           │  → S3, Bedrock, Riot API
                    └─────────────────────────────┘
```

Checklist before it is real:

- [ ] CORS `allow_origins` lists the production frontend origin, not `*`
- [ ] `.env.production` points at the deployed API over HTTPS
- [ ] The backend runs a **single worker**, or sessions move to Redis (Module 6 §6). Multiple
      workers with the in-memory `SESSIONS` dict will hand users other people's sessions or 404 at
      random.
- [ ] Session TTL eviction exists, or the process leaks memory until it dies
- [ ] Secrets come from the deployment environment, never a committed file
- [ ] `npm run preview` was actually checked

---

## 5. What to learn next

You now know enough to build real applications. In rough order of value for this project:

1. **A router** — [TanStack Router](https://tanstack.com/router) or React Router. Deep-linkable
   URLs (`/session/:id`, `/clusters/:role`), back-button support. The single biggest UX gap
   remaining.
2. **React 19's concurrent features** — `useTransition`, `useOptimistic`, `<Suspense>`. Directly
   applicable to the slow Bedrock steps.
3. **Playwright** — end-to-end tests driving a real browser through the whole wizard against the
   real backend. Complements, not replaces, the unit tests.
4. **The React Compiler** — auto-memoization; removes most hand-written `useMemo`/`useCallback`.
5. **Performance profiling** — React DevTools Profiler, before optimizing anything.
6. **Next.js** — *only* if you later need server-side rendering or SEO. You do not for an
   authenticated internal tool, and adopting it early would have cost you the clean client/server
   split you now have.

### And carry two things back to Python

- **Discriminated unions.** You met them three times in three languages. `UIConfig` would be better
  as a Pydantic discriminated union even if the frontend never existed — Module 6 §3 shows the
  adapter that would enforce it today.
- **Extract pure functions from I/O.** The reason `src/lib/` is trivially testable and
  `_compute_math_optimization` is not has nothing to do with the language.

---

## Exercises

1. Write tests for every `Prompt` variant in `PromptRenderer`. Then delete a `case` and confirm the
   compiler catches it *before* the test does — two independent safety nets, in the right order.

2. Test `useWizard` with `renderHook` from RTL and a mocked API. Assert that a failed submit shows
   an error and preserves the session.

3. Set up MSW and rewrite one test to intercept at the network layer. Note that the Zod schemas now
   run inside the test.

4. Add the OpenAPI drift check to CI. Verify it fails by changing a Pydantic field without
   regenerating.

5. Run `npm run build` and inspect `dist/` sizes. Which dependency is largest? (It will be Recharts.)
   Then read about `React.lazy` and code-splitting, and lazy-load the chart.

6. Deploy the frontend somewhere real. Hitting the CORS and env-var problems once, for real, teaches
   more than this paragraph can.

---

## Traps

- **Testing implementation details.** Assert on rendered output and callbacks, not internal state.
- **`getByTestId` as a default.** If you cannot find it by role, it is probably inaccessible.
- **Disabling `exhaustive-deps`.** The warning is correct. Fix the effect.
- **`npm install` in CI.** Use `npm ci`.
- **Deploying without `npm run preview`.** Dev and production builds genuinely differ.
- **Multiple backend workers with in-memory sessions.** Silent, intermittent, and infuriating.
- **Coverage as a goal.** 100% coverage of the wrong assertions proves nothing.
- **`act()` warnings.** They mean a state update happened outside React's knowledge — usually a
  missing `await` on a `userEvent` call. Fix them; do not suppress them.

---

## Checkpoint — and the end of the course

- [ ] `npm run test` passes with meaningful tests for `lib/` and components
- [ ] `npm run lint` passes with hooks and a11y rules enabled
- [ ] CI runs typecheck, lint, test, and build on every PR
- [ ] The OpenAPI drift check is in place
- [ ] `npm run preview` serves a working production build
- [ ] The app is deployed, and the Streamlit script can be retired

Commit: `git commit -m "Module 10: tests, linting, CI, production build"`

---

## You are done

Look back at what you can now do that you could not eleven modules ago:

- Model a domain precisely enough that illegal states fail to compile
- Read and write React without treating hooks as incantations
- Design and version a typed API contract across two languages
- Build accessible, tested interfaces that fail gracefully
- Judge where state belongs — and defend the choice

The Streamlit script was 213 lines that only ran inside Streamlit. What replaced it is a typed
frontend, a documented API, and a Python state machine that is now reusable by anything that speaks
HTTP. That is not a rewrite. It is the same system, with its seams in the right places.
