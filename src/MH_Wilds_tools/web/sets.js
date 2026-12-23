import { $, el, plain } from "./dom.js";

// Sets saved in the game, read by the server when the dialog opens for the first time
export function setupSets({ sets, describe, onPick }) {
  const dialog = $("sets-dialog");
  let source = null; // The saved sets the rows were built from
  let rows = [];

  function filter() {
    const words = plain($("sets-search").value).split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const row of rows) {
      row.node.hidden = !words.every((word) => row.text.includes(word));
      if (!row.node.hidden) shown += 1;
    }
    $("sets-status").textContent = `${shown} set${shown > 1 ? "s" : ""}`;
  }

  function setRow(saved) {
    const { weapon, skills } = describe(saved);
    const name = saved.name || "Sans nom";
    const pick = el(
      "button",
      {
        type: "button",
        className: "add",
        onclick: () => {
          dialog.close();
          onPick(saved);
        },
      },
      "Charger",
    );
    pick.setAttribute("aria-label", `Charger ${name}`);
    const missing = saved.build.unknown;
    const node = el(
      "li",
      {},
      el("div", {}, el("h3", {}, name), el("p", { className: "dim" }, weapon)),
      pick,
      el("ul", { className: "chips" }, ...skills),
      missing.length ? el("p", { className: "dim" }, `Inconnu de l’outil : ${missing.join(", ")}.`) : null,
    );
    return { node, text: plain(node.textContent) };
  }

  async function load() {
    const wanted = sets();
    if (wanted === source) return;
    rows = [];
    $("sets-list").replaceChildren();
    $("sets-status").textContent = "Lecture de vos sets…";
    try {
      const response = await fetch("api/sets", { method: "POST", body: JSON.stringify({ sets: wanted }) });
      const answer = await response.json().catch(() => null);
      if (!response.ok || !answer) throw new Error(answer?.detail ?? "Le serveur a rencontré une erreur. Réessayez.");
      rows = answer.map(setRow);
      $("sets-list").replaceChildren(...rows.map((row) => row.node));
      source = wanted;
      filter();
    } catch (error) {
      $("sets-status").textContent =
        error instanceof TypeError ? "Le serveur ne répond pas. Vérifiez qu’il est lancé, puis réessayez." : error.message;
    }
  }

  $("sets-search").addEventListener("input", filter);
  $("sets-open").addEventListener("click", () => {
    dialog.showModal();
    load();
  });
}
