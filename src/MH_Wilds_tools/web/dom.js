// Text always goes through textContent / text nodes: skill names and imported gear are never HTML.
export const $ = (id) => document.getElementById(id);

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null));
  return node;
}

export const plain = (text) =>
  text
    .normalize("NFD")
    .replace(/\p{Diacritic}/gu, "")
    .replace(/œ/gi, "oe")
    .replace(/’/g, "'")
    .toLowerCase();

// Skill types have a shape and a colour, so colour is never the only clue
export const TYPES = {
  Equip: { title: "Talents d’armure", short: "Armure", shape: "M12 2a10 10 0 1 0 0 20a10 10 0 1 0 0-20Z" },
  Weapon: { title: "Talents d’arme", short: "Arme", shape: "M12 1 23 12 12 23 1 12Z" },
  Series: { title: "Talents de série", short: "Série", shape: "M12 1 22 6.5v11L12 23 2 17.5v-11Z" },
  Group: { title: "Talents de groupe", short: "Groupe", shape: "M3 3H21V21H3Z" },
};

function svg(tag, attributes, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

export function typeIcon(type) {
  return svg(
    "svg",
    { viewBox: "0 0 24 24", class: `icon ${type}`, role: "img", "aria-label": TYPES[type].short },
    svg("path", { d: TYPES[type].shape }),
  );
}

export function slotIcon(kind, level, filled) {
  const type = kind === "weapon" ? "Weapon" : "Equip";
  const text = svg("text", { x: 12, y: 12.5 });
  text.textContent = level;
  return svg(
    "svg",
    { viewBox: "-1 -1 26 26", class: `slot-icon ${type}${filled ? "" : " empty"}`, "aria-hidden": "true" },
    svg("path", { d: TYPES[type].shape }),
    text,
  );
}

export function lineIcon(path) {
  return svg("svg", { viewBox: "0 0 14 14", class: "line-icon", "aria-hidden": "true" }, svg("path", { d: path }));
}
