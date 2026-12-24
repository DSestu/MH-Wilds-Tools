# Spec: MH Wilds Tools web interface — V1

Status: implemented. Product facts and audience: [PRODUCT.md](PRODUCT.md).

## Objective

Replace the Gradio app with a custom French web interface that is good-looking, easy to use and understandable without instructions. The solver's logic and results stay the same.

User stories:

1. I browse skills by type, read what each level does, and add one with a click.
2. I set each wanted skill's level and priority, pick my weapon, and get a full build.
3. I see each piece, its jewels in their slots, and which wanted skills were reached.
4. I load my own talismans, jewels and sets by choosing or dropping my game save.
5. I look up which quests reward an item.
6. I load one of my sets saved in the game, then tweak its skills and optimize it.

## Tech stack

- **Server:** FastAPI + uvicorn, Python 3.12, existing OR-Tools solver and polars data. Both are already installed through Gradio; they become direct dependencies.
- **Frontend:** plain HTML, CSS and JavaScript modules, served by FastAPI. No framework, no npm, no build step.
- **Hosting:** the same app locally and in a Hugging Face Docker Space (port 7860).
- **Removed:** `gradio`, `display.py` (markdown tables), and `tabulate` if nothing else uses it.

## Screen

Approved look: "Classique". Near-black greys, one orange accent for the main action and current selection, system font, no game images.

| Region | Contents |
|---|---|
| Top bar | Name, tabs "Équipement" and "Récompenses de quêtes", help, gear status, "Importer" button |
| Left: explorer | Search on name and effect (ignores case and accents), four drawers with counts: armure, arme, série, groupe. A skill unfolds to show each level's effect. "Ajouter" adds it |
| Middle: wanted skills | Weapon class then weapon, Gogma weapons to compare it with (none, mine, all possible), wanted skills with clickable level pips, priority and remove button, gear switches, "Trouver mon équipement" |
| Right: build | Wanted skills reached, then seven cards: weapon, five armor pieces, talisman. Each shows its useful skills, "+N autres" (unfolds), and its slots with jewel names. "Voir tous les talents obtenus" lists every skill, level and effect |

Skill types always have a shape and a colour: armor blue circle, weapon red diamond, series yellow hexagon, group purple square.

**Series and group skills** count pieces, not levels: "2 pièces sur 4". Only levels that exist can be picked.

**Priority:** Basse, Moyenne, Haute map to solver weights 1, 2, 3. New skills start at Basse with the maximum level, like today.

**States:**

- First visit: the build area explains the three steps and offers one example to load.
- Solving: the button shows progress; the previous build stays visible but dimmed.
- Target missed: the skill shows the level reached and the level asked.
- Settings changed after solving: the build is marked as out of date.
- Error: says what failed and what to do; settings are never lost.

**Phone (under 900 px):** one column; the explorer opens as a full-height drawer.

**Saved sets:** "Partir d’un de mes sets" (shown when the gear file has sets) lists them with weapon and active skills, searchable on all three. "Charger" sets the weapon and one wanted skill per active skill, at its current level and priority Moyenne, and shows the set in the build area as the starting point.

**Saved lists and builds:** two drawers under the skill ones, "Mes listes de talents" and "Mes équipements". Each saves the current one under a name (the same name replaces it), loads one on click, and removes one after confirmation. A saved build keeps its weapon, wanted skills and pieces, and shows again without a search.

Wanted skills, weapon, imported gear, saved lists and builds are remembered in the browser.

## API

| Route | Purpose |
|---|---|
| `GET /api/data` | Skills with type and levels, weapons, quest rewards. Loaded once |
| `GET /api/gear` | The local `data/owned_gear.json`, or nothing when the file is absent (Hugging Face) |
| `POST /api/sets` | Sets from the gear file. Returns each one as a build, with its weapon choice and the names missing from the game data |
| `POST /api/solve` | Wanted skills, weapon (with the skills rolled on it, for Artian weapons), optional gear, "only my jewels", Gogma weapons (none, a list of owned ones, or `"all"`). Returns the build |

`POST /api/solve` returns pieces with their skills, each slot with its level, kind and jewel, and the totals per skill. The server assigns jewels to slots, because the solver only returns counts.

Solver changes, nothing else:

- Talismans and jewel stock become arguments of `solve()` instead of values loaded at import, so two visitors never share gear.
- A 30-second limit. If the best build is not proven optimal by then, it is returned and labelled as such.
- One solve at a time; others wait their turn.

## Own gear

- Input: the game save (`data001Slot.bin`), decoded in the browser by `tools/wilds_save_export` compiled to WebAssembly. The save is never sent. Its key, the owner's SteamID64, is searched for once (up to about two minutes) and then remembered in the browser.
- Fallback input: the JSON written by the same tool as a command, pasted or dropped. It holds talismans, jewels and, since 2026-12-23, saved sets and Gogma weapons. Files without them still work.
- If several hunters are in the file, the user picks one.
- Checked in the browser for quick feedback, then again on the server: 1 MB maximum, known fields and types, slot levels 1 to 3, bounded list lengths.
- Unknown talismans are skipped and named in a message, not silently dropped.
- Switches: "Seulement mes talismans" (on when gear is loaded) and "Seulement mes joyaux" (off by default, as today).
- Never logged and never written to disk on the server.

## Commands

```
Run:    uv run app
Test:   uv run pytest
Lint:   uv run ruff check . && uv run ruff format --check .
Docker: docker build -t mh-wilds-tools . && docker run -p 7860:7860 mh-wilds-tools
```

## Project structure

```
src/MH_Wilds_tools/app.py         FastAPI app, routes, request checks (replaces the Gradio app)
src/MH_Wilds_tools/build_view.py  Solver result to pieces, slots and totals
src/MH_Wilds_tools/solver.py      Existing solver, gear passed as arguments
src/MH_Wilds_tools/owned_gear.py  Existing gear loading, reused for uploads
src/MH_Wilds_tools/web/           index.html, style.css, JavaScript modules
src/MH_Wilds_tools/web/save_reader/  Generated by tools/wilds_save_export/build_web.sh
tools/wilds_save_export/          Save reader (Rust): browser version and command
tests/                            pytest
Dockerfile, .dockerignore         .dockerignore excludes data/owned_gear.json
```

The root `app.py` wrapper exists only for Gradio on Hugging Face and is deleted.

## Code style

Python follows the existing code: typed, ruff-formatted, French only in user-facing text. JavaScript stays small and direct, and game or user text is only inserted with `textContent`:

```js
function skillRow(skill, onAdd) {
  const row = template("skill-row");
  row.querySelector(".name").textContent = skill.name;
  row.querySelector(".add").addEventListener("click", () => onAdd(skill.name));
  return row;
}
```

## Testing

- **Same results:** for three fixed requests, the new `solve()` reaches the same objective score as the current one, captured before any change. Builds may differ when several are equally good.
- **Slot placement:** every jewel gets a slot of the right kind and sufficient level; none is lost.
- **Gear checks:** valid export accepted; oversized, malformed and wrong-type files refused with a clear message.
- **No sharing:** two requests with different gear do not affect each other.
- **Interface:** checked by hand in a browser at 1440, 1024 and 390 px, with keyboard only.

## Boundaries

- **Always:** run tests and lint before a commit; validate gear on the server; keep names exactly as in the data.
- **Ask first:** new dependencies beyond FastAPI, uvicorn and pytest; changes to the objective or data files; commits; any deployment to Hugging Face.
- **Never:** publish `owned_gear.json`; use Capcom images; edit the scrapers or exporter as part of this work.

## Success criteria

1. Someone new to the app gets a build without help.
2. Everything the Gradio app does still works: skill search and filter, level, priority, weapon choice, owned jewels, full results, quest rewards.
3. The reference request (six skills, Tranchesombre Urgeom) returns in under 10 seconds on the owner's PC. It took 3.3 seconds when measured on 2026-12-23.
4. Text contrast meets WCAG AA and every action works with the keyboard.
5. `gradio` no longer appears in the code or dependencies.
6. The Docker image runs the app and contains no personal gear.

## Out of scope (deferred)

- Build comparison, piece locking, accounts, English, game images.

## Open questions

None blocking.
