import { $, el, plain } from "./dom.js";

export function setupQuests(quests) {
  const rows = quests.map((quest) => ({
    text: plain(`${quest.item} ${quest.name}`),
    node: el(
      "tr",
      {},
      el("td", {}, quest.item),
      el("td", { className: "num" }, String(quest.quantity)),
      el("td", {}, quest.name),
    ),
  }));
  $("quest-rows").append(...rows.map((row) => row.node));

  function filter() {
    const words = plain($("quest-search").value).split(/\s+/).filter(Boolean);
    let count = 0;
    for (const row of rows) {
      row.node.hidden = !words.every((word) => row.text.includes(word));
      if (!row.node.hidden) count += 1;
    }
    $("quest-status").textContent = count
      ? `${count} récompense${count > 1 ? "s" : ""}`
      : "Aucune récompense trouvée. Essayez un mot plus court.";
  }
  $("quest-search").addEventListener("input", filter);
  filter();
}
