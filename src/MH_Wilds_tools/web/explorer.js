import { $, TYPES, el, lineIcon, plain, typeIcon } from "./dom.js";

const rows = [];
const drawers = {};
let openBeforeSearch = null; // Drawers go back as they were once the search is cleared

function levelLabel(talent, level) {
  return ["Series", "Group"].includes(talent.group) ? `${level} pièces` : `${level}`;
}

function skillRow(talent, onAdd) {
  const details = el("div", { className: "skill-details", hidden: true });
  const toggle = el(
    "button",
    {
      type: "button",
      className: "skill-name",
      "aria-expanded": "false",
      onclick: () => {
        details.hidden = !details.hidden;
        toggle.setAttribute("aria-expanded", String(!details.hidden));
        if (details.childElementCount) return;
        details.append(
          el("p", {}, talent.description),
          el(
            "dl",
            {},
            ...talent.levels.flatMap((l) => [
              el("dt", {}, levelLabel(talent, l.lvl)),
              el("dd", {}, l.description),
            ]),
          ),
        );
      },
    },
    lineIcon("M5 3l4 4-4 4"),
    talent.name,
  );
  const add = el("button", { type: "button", className: "add", onclick: () => onAdd(talent.name) }, "Ajouter");
  add.setAttribute("aria-label", `Ajouter ${talent.name}`);
  const node = el("li", {}, el("div", { className: "skill-row" }, toggle, add), details);
  const text = plain([talent.name, talent.description, ...talent.levels.map((l) => l.description)].join(" "));
  rows.push({ talent, node, add, text });
  return node;
}

function filter() {
  const words = plain($("search").value).split(/\s+/).filter(Boolean);
  const counts = Object.fromEntries(Object.keys(TYPES).map((type) => [type, 0]));
  for (const row of rows) {
    const match = words.every((word) => row.text.includes(word));
    row.node.hidden = !match;
    if (match) counts[row.talent.group] += 1;
  }
  if (words.length && !openBeforeSearch) {
    openBeforeSearch = Object.keys(drawers).filter((type) => drawers[type].node.open);
  }
  let total = 0;
  for (const [type, drawer] of Object.entries(drawers)) {
    drawer.count.textContent = counts[type];
    drawer.node.hidden = counts[type] === 0;
    if (words.length) drawer.node.open = true;
    else if (openBeforeSearch) drawer.node.open = openBeforeSearch.includes(type);
    total += counts[type];
  }
  if (!words.length) openBeforeSearch = null;
  if (!words.length) $("search-status").textContent = "";
  else if (total) $("search-status").textContent = `${total} talent${total > 1 ? "s" : ""}`;
  else $("search-status").textContent = "Aucun talent trouvé. Essayez un mot plus court.";
}

export function setupExplorer(talents, onAdd) {
  for (const [type, { title }] of Object.entries(TYPES)) {
    const list = talents.filter((talent) => talent.group === type);
    const count = el("span", { className: "count" });
    const node = el(
      "details",
      { className: "drawer" },
      el("summary", {}, typeIcon(type), el("span", {}, title), count, lineIcon("M3 5l4 4 4-4")),
      el("ul", {}, ...list.map((talent) => skillRow(talent, onAdd))),
    );
    drawers[type] = { node, count };
    $("drawers").append(node);
  }
  $("search").addEventListener("input", filter);
  filter();
}

export function markAdded(names) {
  for (const { talent, add } of rows) {
    const added = names.has(talent.name);
    add.textContent = added ? "Ajouté" : "Ajouter";
    add.setAttribute("aria-label", `${add.textContent} : ${talent.name}`);
    add.disabled = added;
  }
}
