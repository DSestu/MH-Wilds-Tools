import { $, TYPES, el, lineIcon, slotIcon, typeIcon } from "./dom.js";
import { markAdded, setupExplorer } from "./explorer.js";
import { loadLocalGear, setupGearDialog } from "./gear.js";
import { setupQuests } from "./quests.js";
import { setupSaved } from "./saved.js";
import { setupSets } from "./sets.js";

const STORAGE_KEY = "mh-wilds-tools";
const MAX_WANTED = 30; // Server limit
const CROSS = "M3 3l8 8M11 3l-8 8";
const PRIORITIES = { 1: "Basse", 2: "Moyenne", 3: "Haute" };
const WEAPON_CLASSES = {
  LONG_SWORD: "Grande épée",
  TACHI: "Épée longue",
  SHORT_SWORD: "Épée et bouclier",
  TWIN_SWORD: "Lames doubles",
  HAMMER: "Marteau",
  WHISTLE: "Corne de chasse",
  LANCE: "Lance",
  GUN_LANCE: "Lancecanon",
  SLASH_AXE: "Morpho-hache",
  CHARGE_AXE: "Volto-hache",
  ROD: "Insectoglaive",
  LIGHT_BOWGUN: "Fusarbalète léger",
  HEAVY_BOWGUN: "Fusarbalète lourd",
  BOW: "Arc",
};
const EXAMPLE = {
  weapon: { weapon_class: "LONG_SWORD", name: "Tranchesombre Urgeom" },
  wanted: [
    { name: "Maître d'armes", target_level: -1, weight: 3 },
    { name: "Contre-attaque", target_level: -1, weight: 3 },
    { name: "Mise à mort", target_level: -1, weight: 2 },
    { name: "Tyrannie du Gore Magala", target_level: 2, weight: 2 },
    { name: "Maîtrise des écailles", target_level: -1, weight: 1 },
  ],
};

let talents; // Map name -> skill
let weapons;
let result = null; // { build, request, wanted } of the last search, plus a title if it was loaded
let solving = false;
let refreshSaved = () => {};
let state = {
  wanted: [], // { name, target_level (-1 = max), weight }
  weapon: { ...EXAMPLE.weapon },
  gear: null,
  gearFrom: "local", // "local" (this computer's export), "import" or "none"
  onlyTalismans: true,
  onlyJewels: false,
  gogma: "none", // Gogma weapons to compare with the chosen one: "none", "mine" or "all"
};

function save() {
  // The local export is read again at each visit, so a new export is picked up
  const kept = { ...state, gear: state.gearFrom === "import" ? state.gear : null };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
  } catch {
    // Storage full or blocked: the app still works, it only forgets between visits
  }
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (saved) state = { ...state, ...saved };
  } catch {
    localStorage.removeItem(STORAGE_KEY);
  }
  state.wanted = state.wanted.filter((w) => talents.has(w.name));
  if (!findWeapon(state.weapon)) state.weapon = { ...EXAMPLE.weapon };
}

const findWeapon = ({ weapon_class, name }) => weapons.find((w) => w.class === weapon_class && w.name === name);
const maxLevel = (name) => talents.get(name).levels.at(-1).lvl;
const goal = (wanted) => (wanted.target_level === -1 ? maxLevel(wanted.name) : wanted.target_level);
const byPieces = (name) => ["Series", "Group"].includes(talents.get(name).group);

function buildRequest() {
  return {
    weapon: state.weapon,
    talents: state.wanted,
    talismans: state.gear && state.onlyTalismans ? state.gear.talismans : null,
    jewels: state.gear && state.onlyJewels ? state.gear.jewels : null,
    gogma: state.gogma === "all" ? "all" : state.gogma === "mine" ? myGogma() : [],
  };
}

const myGogma = () => (state.gear?.gogma ?? []).filter((g) => g.weapon_class === state.weapon.weapon_class);

function changed() {
  save();
  $("solve").disabled = solving || !state.wanted.length;
  markAdded(new Set(state.wanted.map((w) => w.name)));
  refreshSaved();
  if (result) $("build").classList.toggle("stale", JSON.stringify(buildRequest()) !== result.request);
}

/* Wanted skills */

const typeRank = ({ name }) => Object.keys(TYPES).indexOf(talents.get(name).group);
const byTypeThenLevel = (a, b) => typeRank(a) - typeRank(b) || goal(b) - goal(a) || a.name.localeCompare(b.name, "fr");

function levelPicker(wanted) {
  const { levels } = talents.get(wanted.name);
  const pieces = byPieces(wanted.name);
  const unit = (level) => (pieces ? `${level} pièces` : `Niveau ${level}`);
  if (levels.length === 1) return el("p", { className: "dim" }, unit(levels[0].lvl));
  const caption = el("span", { className: "dim" }, `${unit(goal(wanted))} sur ${maxLevel(wanted.name)}`);
  const pips = levels.map(({ lvl }) => {
    const input = el("input", {
      type: "radio",
      name: `level-${wanted.name}`,
      checked: lvl === goal(wanted),
      onchange: () => {
        wanted.target_level = lvl === maxLevel(wanted.name) ? -1 : lvl;
        renderWanted();
        // The row may have moved: keep the keyboard on it
        document.querySelector(`#wanted-list input[name="${CSS.escape(input.name)}"]:checked`).focus();
      },
    });
    input.setAttribute("aria-label", unit(lvl));
    return el("label", { className: "pip", title: unit(lvl) }, input);
  });
  const type = talents.get(wanted.name).group;
  return el("div", { className: `level ${type}`, role: "radiogroup", "aria-label": `Niveau voulu, ${wanted.name}` },
    el("span", { className: "pips" }, ...pips), caption);
}

function wantedRow(wanted) {
  const priority = el(
    "select",
    {
      onchange: (event) => {
        wanted.weight = Number(event.target.value);
        changed();
      },
    },
    ...Object.entries(PRIORITIES).map(([value, text]) =>
      el("option", { value, selected: Number(value) === wanted.weight }, text),
    ),
  );
  const remove = el(
    "button",
    {
      type: "button",
      className: "remove",
      onclick: () => {
        state.wanted = state.wanted.filter((w) => w !== wanted);
        renderWanted();
        $("wanted-title").focus();
      },
    },
    lineIcon(CROSS),
  );
  remove.setAttribute("aria-label", `Retirer ${wanted.name}`);
  return el(
    "li",
    {},
    typeIcon(talents.get(wanted.name).group),
    el("div", { className: "wanted-skill" }, el("strong", {}, wanted.name), levelPicker(wanted)),
    el("label", { className: "priority" }, "Priorité", priority),
    remove,
  );
}

function renderWanted() {
  state.wanted.sort(byTypeThenLevel);
  $("wanted-list").replaceChildren(
    ...(state.wanted.length
      ? state.wanted.map(wantedRow)
      : [el("li", { className: "none dim" }, "Aucun talent. Ajoutez-en depuis l’explorateur.")]),
  );
  changed();
}

function addTalent(name) {
  if (state.wanted.some((w) => w.name === name)) return;
  state.wanted.push({ name, target_level: -1, weight: 1 });
  renderWanted();
}

/* Weapon */

function renderWeapon() {
  const { weapon_class, name } = state.weapon;
  const names = weapons
    .filter((w) => w.class === weapon_class)
    .map((w) => w.name)
    .sort((a, b) => a.localeCompare(b, "fr"));
  $("weapon-class").value = weapon_class;
  $("weapon-name").replaceChildren(...names.map((n) => el("option", { value: n }, n)));
  $("weapon-name").value = name;
  const weapon = findWeapon(state.weapon);
  const parts = [`Attaque ${weapon.raw}`];
  if (weapon.affinity) parts.push(`affinité ${weapon.affinity > 0 ? "+" : "−"}${Math.abs(weapon.affinity)} %`);
  parts.push(weapon.slots.length ? `emplacements ${weapon.slots.join(", ")}` : "aucun emplacement");
  const rolled = state.weapon.skills ?? [];
  if (rolled.length) parts.push(`talents ${rolled.map((s) => s.name).join(" et ")}`);
  $("weapon-info").textContent = parts.join(", ");
  renderGogma();
}

function renderGogma() {
  $("gogma").value = state.gogma;
  const count = myGogma().length;
  const mine = !state.gear
    ? "Chargez votre équipement pour utiliser vos armes Gogma."
    : !state.gear.gogma
      ? "Vos armes Gogma n’ont pas été lues. Chargez votre sauvegarde à nouveau."
      : `${count || "Aucune"} arme${count > 1 ? "s" : ""} Gogma de ce type.`;
  $("gogma-info").textContent = state.gogma === "mine" ? mine : "";
}

function setupWeapon() {
  $("weapon-class").append(
    ...Object.entries(WEAPON_CLASSES).map(([value, text]) => el("option", { value }, text)),
  );
  $("weapon-class").addEventListener("change", (event) => {
    const first = weapons
      .filter((w) => w.class === event.target.value)
      .sort((a, b) => a.name.localeCompare(b.name, "fr"))[0];
    state.weapon = { weapon_class: first.class, name: first.name };
    renderWeapon();
    changed();
  });
  $("weapon-name").addEventListener("change", (event) => {
    state.weapon = { weapon_class: state.weapon.weapon_class, name: event.target.value };
    renderWeapon();
    changed();
  });
  $("gogma").addEventListener("change", (event) => {
    state.gogma = event.target.value;
    renderGogma();
    changed();
  });
}

/* Own gear */

function renderGear() {
  $("gear-switches").hidden = !state.gear;
  $("sets-open").hidden = !state.gear?.sets?.length;
  const count = state.gear?.talismans.length;
  $("gear-status").textContent = state.gear ? `${count} talisman${count > 1 ? "s" : ""} chargé${count > 1 ? "s" : ""}` : "";
  $("only-talismans").checked = state.onlyTalismans;
  $("only-jewels").checked = state.onlyJewels;
  renderGogma();
  changed();
}

function setupGear() {
  for (const [id, key] of [["only-talismans", "onlyTalismans"], ["only-jewels", "onlyJewels"]]) {
    $(id).addEventListener("change", (event) => {
      state[key] = event.target.checked;
      changed();
    });
  }
  setupGearDialog({
    current: () => state.gear,
    onSave: (gear) => {
      Object.assign(state, { gear, gearFrom: "import", onlyTalismans: true });
      renderGear();
    },
    onRemove: () => {
      Object.assign(state, { gear: null, gearFrom: "none" });
      renderGear();
    },
  });
}

/* Saved sets */

const activeSkills = (build) => build.totals.filter((total) => total.level > 0);

function describeSet({ weapon, build }) {
  return {
    weapon: weapon ? `${WEAPON_CLASSES[weapon.weapon_class]}, ${weapon.name}` : "Sans arme",
    skills: activeSkills(build).map(skillChip),
  };
}

function loadSet({ name, weapon, build }) {
  if (weapon) state.weapon = { ...weapon };
  state.wanted = activeSkills(build)
    .slice(0, MAX_WANTED)
    .map((s) => ({ name: s.name, target_level: s.level === maxLevel(s.name) ? -1 : s.level, weight: 2 }));
  renderWeapon();
  renderWanted();
  result = { build, request: JSON.stringify(buildRequest()), wanted: structuredClone(state.wanted), title: `Votre set « ${name || "Sans nom"} »` };
  $("message").textContent = "";
  renderBuild();
  changed();
}

/* Saved skill lists and builds */

const countSkills = (wanted) => `${wanted.length} talent${wanted.length > 1 ? "s" : ""}`;

function loadWanted(wanted) {
  state.wanted = structuredClone(wanted.filter((w) => talents.has(w.name)));
  renderWanted();
  if (document.body.classList.contains("exploring")) openExplorer(false);
}

function loadBuild({ name, weapon, wanted, build }) {
  if (findWeapon(weapon)) state.weapon = structuredClone(weapon);
  renderWeapon();
  loadWanted(wanted);
  // A skill gone from the game data cannot be drawn
  const known = (skill) => talents.has(skill.name);
  const shown = {
    ...build,
    totals: build.totals.filter(known),
    pieces: build.pieces.map((piece) => ({ ...piece, skills: piece.skills.filter(known) })),
  };
  result = { build: shown, request: JSON.stringify(buildRequest()), wanted: structuredClone(state.wanted), title: `Votre équipement « ${name} »` };
  $("message").textContent = "";
  renderBuild();
  changed();
  if (matchMedia("(max-width: 900px)").matches) $("build").scrollIntoView();
}

function setupSavedDrawers() {
  const refreshers = [
    setupSaved({
      kind: "skills",
      title: "Mes listes de talents",
      icon: "M5 3h7M5 7h7M5 11h7M2 3h.5M2 7h.5M2 11h.5",
      empty: "Aucun talent voulu",
      current: () => (state.wanted.length ? { wanted: state.wanted } : null),
      describe: ({ wanted }) => countSkills(wanted),
      onPick: ({ wanted }) => loadWanted(wanted),
    }),
    setupSaved({
      kind: "builds",
      title: "Mes équipements",
      icon: "M7 1.5l4.5 1.5v4c0 3-2 4.8-4.5 5.5-2.5-.7-4.5-2.5-4.5-5.5V3z",
      empty: "Aucune recherche",
      // The build with the settings that gave it, even if they changed since
      current: () => result && { weapon: JSON.parse(result.request).weapon, wanted: result.wanted, build: result.build },
      describe: ({ build, wanted }) => `${build.pieces[0]?.name ?? "Vide"}, ${countSkills(wanted)}`,
      onPick: loadBuild,
    }),
  ];
  refreshSaved = () => refreshers.forEach((refresh) => refresh());
}

/* Build */

function skillChip({ name, level }) {
  return el("li", {}, typeIcon(talents.get(name).group), `${name} ${level}`);
}

function pieceCard(piece, wantedNames) {
  const useful = piece.skills.filter((s) => wantedNames.has(s.name));
  const others = piece.skills.filter((s) => !wantedNames.has(s.name));
  const list = el("ul", { className: "chips" }, ...useful.map(skillChip));
  if (others.length) {
    const more = el(
      "button",
      { type: "button", className: "more" },
      useful.length ? `+${others.length} autre${others.length > 1 ? "s" : ""}` : `${others.length} talent${others.length > 1 ? "s" : ""}`,
    );
    more.addEventListener("click", () => more.parentElement.replaceWith(...others.map(skillChip)));
    list.append(el("li", {}, more));
  }
  const slots = piece.slots.map((slot) =>
    el(
      "li",
      { className: slot.jewel ? "" : "free" },
      slotIcon(slot.kind, slot.level, Boolean(slot.jewel)),
      el("span", { className: "sr-only" }, `Emplacement ${slot.kind === "weapon" ? "d’arme" : "d’armure"} ${slot.level} :`),
      el("span", {}, slot.jewel ? slot.jewel.name.replace(/ \[\d\]$/, "") : "Libre"),
      slot.jewel
        ? el("span", { className: "dim" }, slot.jewel.skills.map((s) => `${s.name} ${s.level}`).join(", "))
        : null,
    ),
  );
  return el(
    "li",
    { className: "piece" },
    el("p", { className: "dim" }, piece.slot),
    el("div", {}, el("h3", {}, piece.name), list),
    el("ul", { className: "slots" }, ...slots),
  );
}

function reachedList(wanted, totals) {
  return el(
    "ul",
    { className: "reached" },
    ...wanted.map((w) => {
      const points = totals.get(w.name)?.points ?? 0;
      const target = goal(w);
      const missed = points < target;
      const got = Math.min(points, target);
      return el(
        "li",
        { className: missed ? "missed" : "" },
        typeIcon(talents.get(w.name).group),
        el("strong", {}, w.name),
        byPieces(w.name) ? ` ${got} pièces sur ${target}` : ` niveau ${got} sur ${target}`,
        missed ? el("span", { className: "tag" }, "Non atteint") : null,
      );
    }),
  );
}

function totalsTable(totals) {
  return el(
    "details",
    { className: "totals" },
    el("summary", {}, `Voir tous les talents obtenus (${totals.length})`, lineIcon("M3 5l4 4 4-4")),
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, el("th", {}, "Talent"), el("th", { className: "num" }, "Points"), el("th", {}, "Effet"))),
      el(
        "tbody",
        {},
        ...totals.map((total) => {
          const { group, levels } = talents.get(total.name);
          const effect = levels.find((l) => l.lvl === total.level)?.description;
          return el(
            "tr",
            {},
            el("td", {}, typeIcon(group), total.name),
            el("td", { className: "num" }, `${total.points} sur ${levels.at(-1).lvl}`),
            el("td", { className: effect ? "" : "dim" }, effect ?? `Actif à partir de ${levels[0].lvl} pièces`),
          );
        }),
      ),
    ),
  );
}

function renderBuild() {
  const { build, wanted, title } = result;
  const totals = new Map(build.totals.map((t) => [t.name, t]));
  const names = new Set(wanted.map((w) => w.name));
  const reached = wanted.filter((w) => (totals.get(w.name)?.points ?? 0) >= goal(w)).length;
  const slots = build.pieces.flatMap((p) => p.slots);
  const free = slots.filter((s) => !s.jewel).length;
  const ignored = [...new Set(build.ignored_talismans)];
  $("build").replaceChildren(
    el("p", { className: "stale-note" }, "Vos réglages ont changé. Relancez la recherche pour mettre à jour cet équipement."),
    el("h2", {}, title ?? (reached === wanted.length ? "Tous vos talents sont atteints" : `${reached} talent${reached > 1 ? "s" : ""} sur ${wanted.length} atteint${reached > 1 ? "s" : ""}`)),
    el("p", { className: "dim" }, `${slots.length - free} joyaux posés, ${free} emplacement${free > 1 ? "s" : ""} libre${free > 1 ? "s" : ""}`),
    reachedList(wanted, totals),
    build.optimal
      ? ""
      : el("p", { className: "note" }, "Recherche arrêtée après 30 secondes : un meilleur équipement existe peut-être."),
    el("ul", { className: "pieces" }, ...build.pieces.map((piece) => pieceCard(piece, names))),
    ignored.length ? el("p", { className: "note" }, `Talismans inconnus de l’outil, ignorés : ${ignored.join(", ")}.`) : "",
    totalsTable(build.totals),
  );
}

function renderWelcome() {
  $("build").replaceChildren(
    el(
      "div",
      { className: "welcome" },
      el("h2", {}, "Trouvez votre meilleur équipement"),
      el(
        "ol",
        {},
        el("li", {}, "Ajoutez les talents que vous voulez."),
        el("li", {}, "Choisissez votre arme."),
        el("li", {}, "Lancez la recherche : armures, talisman et joyaux s’affichent ici."),
      ),
      el("button", { type: "button", className: "ghost", onclick: tryExample }, "Essayer avec un exemple"),
    ),
  );
}

function tryExample() {
  state.weapon = { ...EXAMPLE.weapon };
  state.wanted = structuredClone(EXAMPLE.wanted);
  renderWeapon();
  renderWanted();
  solve();
}

async function solve() {
  if (solving || !state.wanted.length) return;
  const request = JSON.stringify(buildRequest());
  const wanted = structuredClone(state.wanted);
  solving = true;
  $("message").textContent = "";
  $("solve").disabled = true;
  $("solve").classList.add("busy");
  $("solve").textContent = "Recherche en cours…";
  $("build").classList.add("solving");
  try {
    const response = await fetch("api/solve", { method: "POST", body: request });
    const answer = await response.json().catch(() => null);
    if (!response.ok || !answer) throw new Error(answer?.detail ?? "Le serveur a rencontré une erreur. Réessayez.");
    result = { build: answer, request, wanted };
    renderBuild();
    if (matchMedia("(max-width: 900px)").matches) $("build").scrollIntoView();
  } catch (error) {
    $("message").textContent =
      error instanceof TypeError ? "Le serveur ne répond pas. Vérifiez qu’il est lancé, puis réessayez." : error.message;
  } finally {
    solving = false;
    $("solve").classList.remove("busy");
    $("solve").textContent = "Trouver mon équipement";
    $("build").classList.remove("solving");
    changed();
  }
}

/* Page */

function showPage() {
  const page = location.hash === "#quetes" ? "quetes" : "equipement";
  for (const id of ["equipement", "quetes"]) $(id).hidden = id !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.dataset.page === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  scrollTo(0, 0);
}

function openExplorer(open) {
  document.body.classList.toggle("exploring", open);
  for (const node of document.querySelectorAll(".top, .wanted, .build")) node.inert = open;
  $(open ? "explorer-close" : "explorer-open").focus();
}

function setupPage() {
  addEventListener("hashchange", showPage);
  showPage();
  $("wanted-title").tabIndex = -1;
  $("solve").addEventListener("click", solve);
  $("help-open").addEventListener("click", () => $("help-dialog").showModal());
  for (const button of document.querySelectorAll("[data-close]")) {
    button.addEventListener("click", () => button.closest("dialog").close());
  }
  $("explorer-open").addEventListener("click", () => openExplorer(true));
  $("explorer-close").addEventListener("click", () => openExplorer(false));
  addEventListener("keydown", (event) => {
    if (event.key === "Escape" && document.body.classList.contains("exploring")) openExplorer(false);
  });
  // Widening the window past the phone layout must not leave the page inert
  matchMedia("(max-width: 900px)").addEventListener("change", () => {
    if (document.body.classList.contains("exploring")) openExplorer(false);
  });
}

async function start() {
  setupPage();
  renderWelcome();
  let data;
  try {
    data = await (await fetch("api/data")).json();
  } catch {
    $("message").textContent = "Impossible de charger les données du jeu. Rechargez la page.";
    return;
  }
  talents = new Map(data.talents.map((t) => [t.name, t]));
  weapons = data.weapons;
  restore();
  setupExplorer(data.talents, addTalent);
  setupSavedDrawers();
  setupQuests(data.quests);
  setupWeapon();
  setupGear();
  setupSets({ sets: () => state.gear.sets, describe: describeSet, onPick: loadSet });
  renderWeapon();
  renderWanted();
  if (state.gearFrom === "local") {
    try {
      state.gear = await loadLocalGear();
    } catch (error) {
      $("message").textContent = `Équipement local illisible : ${error.message}`;
    }
  }
  renderGear();
}

start();
