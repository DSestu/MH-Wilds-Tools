// Skill lists and builds the user names and keeps in this browser, one drawer for each
import { $, el, lineIcon } from "./dom.js";

const STORAGE_KEY = "mh-wilds-tools-saved";

// Read again each time, so two open tabs do not erase each other's entries
function read(kind) {
  try {
    const entries = JSON.parse(localStorage.getItem(STORAGE_KEY))?.[kind];
    return Array.isArray(entries) ? entries : [];
  } catch {
    return [];
  }
}

function write(kind, entries) {
  let all = {};
  try {
    all = JSON.parse(localStorage.getItem(STORAGE_KEY)) ?? {};
  } catch {
    // Unreadable: replaced
  }
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...all, [kind]: entries }));
}

// current: what to save now, or null. describe: dim line under the name. onPick: loads an entry.
// Returns a function to call when `current` may have changed.
export function setupSaved({ kind, title, icon, empty, current, describe, onPick }) {
  const count = el("span", { className: "count" });
  const name = el("input", { type: "text", maxLength: 60, required: true, placeholder: "Nom", "aria-label": `Nom, ${title}` });
  const button = el("button", { type: "submit", className: "add" }, "Enregistrer");
  const message = el("p", { className: "saved-message dim", role: "status" });
  const list = el("ul");

  const isNamed = (entry) => entry.name === name.value.trim();

  function store(entries) {
    try {
      write(kind, entries);
      message.textContent = "";
    } catch {
      message.textContent = "Enregistrement impossible : la mémoire du navigateur est pleine ou bloquée.";
      return false;
    }
    render();
    return true;
  }

  function row(entry) {
    const load = el(
      "button",
      { type: "button", className: "skill-name", onclick: () => onPick(entry) },
      el("span", {}, entry.name, el("span", { className: "dim" }, describe(entry))),
    );
    const remove = el(
      "button",
      {
        type: "button",
        className: "remove",
        onclick: () => {
          if (!confirm(`Supprimer « ${entry.name} » ?`)) return;
          if (store(read(kind).filter((e) => e.name !== entry.name))) name.focus();
        },
      },
      lineIcon("M3 3l8 8M11 3l-8 8"),
    );
    remove.setAttribute("aria-label", `Supprimer ${entry.name}`);
    return el("li", { className: "skill-row" }, load, remove);
  }

  function render() {
    const entries = read(kind);
    count.textContent = entries.length;
    list.replaceChildren(...entries.map(row));
    refresh();
  }

  function refresh() {
    const ready = current() !== null;
    name.disabled = button.disabled = !ready;
    name.placeholder = ready ? "Nom" : empty;
    button.textContent = read(kind).some(isNamed) ? "Remplacer" : "Enregistrer";
  }

  const form = el(
    "form",
    {
      className: "saved-form",
      onsubmit: (event) => {
        event.preventDefault();
        const entry = { ...current(), name: name.value.trim() };
        if (!entry.name) return;
        const entries = [...read(kind).filter((e) => !isNamed(e)), entry];
        if (!store(entries.sort((a, b) => a.name.localeCompare(b.name, "fr")))) return;
        message.textContent = `« ${entry.name} » enregistré.`;
        name.value = "";
        refresh();
      },
    },
    name,
    button,
  );
  name.addEventListener("input", refresh);

  $("saved-drawers").append(
    el(
      "details",
      { className: "drawer" },
      el("summary", {}, el("span", { className: "saved-icon" }, lineIcon(icon)), el("span", {}, title), count, lineIcon("M3 5l4 4 4-4")),
      form,
      message,
      list,
    ),
  );
  addEventListener("storage", render); // Saved from another tab
  render();
  return refresh;
}
