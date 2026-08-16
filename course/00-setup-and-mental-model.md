# Module 0 — Setup & the mental model

**Goal:** a running TypeScript/React dev server, and a correct mental model of what a "frontend" is
compared to the Python programs you write.

---

## 1. The thing that is actually different

When you run `streamlit run front_end/streamlit_script.py`, one Python process on one machine holds
everything: the S3 cache, the `WizardState`, the boto3 clients, the pandas DataFrames. The browser
receives pictures of the UI and sends clicks back. All the logic is server-side.

A React frontend is a **separate program, written in a different language, running on someone
else's computer** (their browser), talking to your Python over HTTP. That single fact causes almost
every difference you are about to encounter:

| | Streamlit | React frontend |
|---|---|---|
| Where the code runs | Your server | The user's browser |
| Where the data lives | In-process (`S3Cache`, DataFrames) | Must be fetched over the network |
| Access to S3 / Bedrock / secrets | Direct | **Never.** Anything shipped to the browser is public. |
| Restart to pick up code changes | Yes | No — hot module reload |
| State on refresh | `st.session_state`, server-side | Gone, unless you persist it deliberately |
| Latency of "get the data" | Milliseconds | Tens to hundreds of ms, and it can fail |

That last row is why Module 5 exists. In Python you write `df = cache.get(role, "clusters")` and
the next line has the data. In a browser, *every* data access is asynchronous and fallible, and the
UI must have something to show during and after a failure. Most of the difficulty in learning
frontend work is not syntax; it is that you can no longer pretend data retrieval is instant.

> **Security note, stated once, permanently:** `RIOT_API_KEY`, `AWS_KEY`, `AWS_SECRET` and
> `PROFILE_ARN` must never appear in frontend code, not in an env var, not in a config file, not
> "just for local dev". Vite inlines anything named `VITE_*` into the JavaScript bundle that ships
> to the browser, where anyone can read it. Credentials stay in the FastAPI process (Module 6).

---

## 2. Why there is a build step

Python runs `.py` files directly. Browsers run JavaScript, and they have never heard of TypeScript.
So there is a compile step:

```
  .tsx / .ts  ──tsc/esbuild──►  .js  ──bundler──►  one optimized bundle  ──►  browser
   your code    strips types       what browsers    (tree-shaken, minified)
                & checks them      can execute
```

Two things worth internalizing now:

1. **Types are erased at runtime.** TypeScript is a *compile-time* checker, exactly like `mypy`.
   There is no runtime type enforcement whatsoever. A JSON response that claims to be a `Prompt`
   but is not will sail straight through and blow up later. That is why Module 9 adds Zod
   (≈ Pydantic) at the network boundary. `tsc` protects your code from *itself*; Zod protects it
   from *the outside world*.
2. **The dev server is not the production build.** `npm run dev` serves modules unbundled and fast;
   `npm run build` produces the artifact you deploy. Things can break in the second that worked in
   the first (Module 10).

---

## 3. Node and npm

**Node.js** is a JavaScript runtime outside the browser — the equivalent of the `python`
interpreter. You need it because your tooling (compiler, dev server, test runner) is itself written
in JavaScript.

**npm** is the package manager — `pip`, plus a task runner.

| Python | JS/TS |
|---|---|
| `python` | `node` |
| `pip` | `npm` |
| `requirements.txt` / `pyproject.toml` | `package.json` |
| `pip freeze` output / lockfile | `package-lock.json` |
| `venv/` | `node_modules/` (always per-project — there is no global install to pollute) |
| `pip install -r requirements.txt` | `npm install` |
| `pip install X` | `npm install X` |
| `pip install --dev X` | `npm install -D X` |
| `python -m pytest` | `npm run test` |
| console scripts in `pyproject.toml` | `"scripts"` in `package.json` |

The nicest difference: `node_modules/` is per-project by default, so there is no venv discipline to
maintain. The worst difference: it is enormous and full of transitive dependencies. This is normal.
It is gitignored.

### Install Node (WSL2 / Ubuntu)

`node` is not currently installed on this machine. Use **nvm**, the version manager — the system
apt package is usually years out of date, and you will eventually need to switch versions per
project.

```bash
# Install nvm
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash

# Reload your shell config so `nvm` is on PATH
source ~/.bashrc

# Install and activate the current LTS
nvm install --lts
nvm use --lts

# Verify
node --version    # v22.x or newer
npm --version     # 10.x or newer
```

Two WSL2-specific notes that will save you an afternoon:

- **Keep the project on the Linux filesystem** (`/home/lnostre1/...`, where it already is), not
  under `/mnt/c/`. Filesystem watching across the Windows boundary is slow and unreliable, and
  hot reload will silently stop working.
- Run `npm` from your WSL shell, not from Windows. Never mix a Windows `node_modules` with a Linux
  one; native binaries differ.

---

## 4. Scaffold the project

The frontend lives at `web_app/frontend/`, which currently holds only a `.gitignore`. Scaffold in
place:

```bash
cd /home/lnostre1/lol-helper/web_app
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install
npm run dev
```

Open the URL it prints (usually `http://localhost:5173`). You should see the Vite + React starter
page. Edit `src/App.tsx`, save, and watch the browser update without a reload — that is **hot
module replacement**, and it is a genuinely better feedback loop than Streamlit's full rerun.

> If `npm create vite` complains that `frontend/` is not empty (because of the existing
> `.gitignore`), let it scaffold to a temp name and move the files, or answer "ignore files and
> continue" when prompted. Keep the existing `.gitignore`.

### What got created

```
web_app/frontend/
├── index.html          ← the real entry point. The browser loads THIS.
├── package.json        ← deps + scripts
├── tsconfig.json       ← compiler config (≈ mypy.ini / [tool.mypy])
├── vite.config.ts      ← dev server + build config
└── src/
    ├── main.tsx        ← boots React, mounts it into index.html's <div id="root">
    ├── App.tsx         ← your first component
    └── index.css
```

The chain is worth tracing once, out loud: `index.html` has an empty `<div id="root">` and a
`<script type="module" src="/src/main.tsx">`. `main.tsx` finds that div and tells React to render
`<App />` into it. Everything you build hangs off that. There is no other magic.

---

## 5. Turn the strictness up

Open `tsconfig.json` (or `tsconfig.app.json`, depending on the template version) and make sure
these are on:

```jsonc
{
  "compilerOptions": {
    "strict": true,                           // the big one — like mypy --strict
    "noUncheckedIndexedAccess": true,         // arr[0] is T | undefined, because it might be
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true,
    "verbatimModuleSyntax": true
  }
}
```

`noUncheckedIndexedAccess` is the one people switch off in frustration. Do not. It is telling you
the truth: in Python, `df["champion_name"][0]` on an empty result raises immediately and loudly;
in JavaScript, `arr[0]` on an empty array returns `undefined` and then fails three functions later
with `Cannot read properties of undefined`. This flag drags that failure back to compile time. The
existing Python code hits this exact class of bug and guards it manually — see the `if not
result.empty:` checks in
[`recommender_system_flow.py:777-793`](../llm_integration/recommender_system_flow.py#L777-L793).

Now add a typecheck script to `package.json`:

```json
{
  "scripts": {
    "dev": "vite",
    "build": "tsc -b && vite build",
    "preview": "vite preview",
    "typecheck": "tsc --noEmit"
  }
}
```

`npm run typecheck` is your `mypy .`. Run it often. **The dev server does not typecheck** — Vite
strips types for speed without checking them, so your app can run happily while `tsc` would reject
it. This surprises everyone once.

---

## 6. Editor setup

You are in VS Code already. Install:

- **ESLint** (`dbaeumer.vscode-eslint`)
- **Prettier** (`esbenp.prettier-vscode`)
- **Tailwind CSS IntelliSense** (`bradlc.vscode-tailwindcss`) — for Module 9

TypeScript support is built in; do not install a TypeScript extension. Then, in workspace settings:

```jsonc
{
  "editor.formatOnSave": true,
  "editor.defaultFormatter": "esbenp.prettier-vscode",
  "typescript.tsdk": "web_app/frontend/node_modules/typescript/lib"
}
```

That last line makes VS Code use the project's TypeScript version rather than its bundled one, so
the editor and `npm run typecheck` agree. Mismatches here produce maddening "but it works in the
editor" bugs.

**Learn one keybinding now:** hover a variable to see its inferred type, and `F12` to jump to a
definition. In TypeScript, hovering is how you interrogate the type system. You will do it hundreds
of times a day, and it is the fastest way to learn the language.

---

## Exercises

1. In `src/App.tsx`, delete the starter content and return `<h1>League Champion Recommender</h1>`.
   Confirm hot reload updates the page without a full refresh.
2. Add this to `App.tsx` and run `npm run typecheck`:
   ```ts
   const role: string = 5;
   ```
   Read the error carefully. Then run `npm run dev` — note that the app **still runs**. Explain to
   yourself why. (Answer: types are erased; Vite never typechecks.)
3. Fix it, then try `const role: string = "TOP";` and hover over `role`. Now try
   `const role = "TOP";` (no annotation) and hover again. The second is inferred as the *literal
   type* `"TOP"`, not `string`. That distinction is the whole of Module 1 — sit with it for a
   moment.
4. Run `npm run build`. Look at `dist/`. Open the generated `.js` file and find your `<h1>` text.
   This is what ships to users, and why secrets cannot live here.

---

## Traps

- **`node_modules` is not a venv you activate.** There is nothing to source. `npm run x` finds
  local binaries automatically.
- **Two package managers, one project.** Pick npm and stay with it. Mixing `yarn`/`pnpm`/`npm`
  produces conflicting lockfiles and irreproducible installs.
- **`npm install` with no argument** installs from `package.json` (≈ `pip install -r`). `npm
  install <pkg>` adds a new dependency *and* writes it to `package.json` — there is no separate
  "remember to update requirements.txt" step. This is strictly better than pip; use it.
- **Do not commit `node_modules/`.** It is already in the `.gitignore`. **Do** commit
  `package-lock.json` — it is the reproducibility guarantee, the thing `requirements.txt` pinning
  is trying to be.
- **The dev server running ≠ the code being correct.** Say it again. `npm run typecheck`.

---

## Checkpoint

Before Module 1, all of these must be true:

- [ ] `node --version` prints v22 or newer
- [ ] `npm run dev` serves a page showing your own heading
- [ ] `npm run typecheck` exits 0
- [ ] `npm run build` produces `dist/`
- [ ] Hovering a variable in VS Code shows an inferred type
- [ ] `strict` and `noUncheckedIndexedAccess` are `true`

Commit: `git add web_app/frontend && git commit -m "Scaffold Vite React TS frontend"`
