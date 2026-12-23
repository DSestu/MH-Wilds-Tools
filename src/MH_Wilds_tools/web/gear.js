import { $, el } from "./dom.js";

const MAX_BYTES = 1_000_000;

// Only what the server needs, so requests stay small. Throws a message for the user.
function readGear(text) {
  if (new Blob([text]).size > MAX_BYTES) throw new Error("Ce fichier dépasse 1 Mo.");
  let file;
  try {
    file = JSON.parse(text);
  } catch {
    throw new Error("Ce texte n’est pas un export valide. Copiez le fichier en entier.");
  }
  if (!Array.isArray(file?.hunters) || !file.hunters.length) {
    throw new Error("Aucun chasseur dans ce fichier. Utilisez le fichier créé par l’exporteur.");
  }
  try {
    return file.hunters.map((hunter) => ({
      slot: hunter.save_slot,
      talismans: hunter.talismans.map((t) => ({
        name: t.name,
        random: t.random,
        skills: (t.skills ?? []).map((s) => ({ name: s.name, level: s.level })),
        slots: (t.slots ?? []).map((s) => ({ type: s.type, level: s.level })),
      })),
      jewels: hunter.jewels.map((j) => ({ name: j.name, count: j.count })),
      // Missing from exports made before Gogma weapons were supported
      gogma: hunter.gogma?.map((g) => ({
        weapon_class: g.weapon_class,
        weapon_id: g.weapon_id,
        skill_type: g.skill_type,
      })),
      sets: hunter.sets ?? [], // Missing from files exported before sets were read
    }));
  } catch {
    throw new Error("Il manque des talismans ou des joyaux dans ce fichier. Exportez-le à nouveau.");
  }
}

export async function loadLocalGear() {
  const response = await fetch("api/gear");
  const file = response.ok ? await response.json() : null;
  return file ? readGear(JSON.stringify(file))[0] : null;
}

export function setupGearDialog({ current, onSave, onRemove }) {
  const dialog = $("gear-dialog");
  let hunters = [];

  const say = (text) => ($("gear-message").textContent = text);

  function read(text) {
    hunters = [];
    say("");
    if (text.trim()) {
      try {
        hunters = readGear(text);
      } catch (error) {
        say(error.message);
      }
    }
    $("hunter").replaceChildren(
      ...hunters.map((h, i) =>
        el("option", { value: i }, `Emplacement ${Number(h.slot) + 1} : ${h.talismans.length} talismans`),
      ),
    );
    $("hunter-field").hidden = hunters.length < 2;
    $("gear-save").disabled = !hunters.length;
    if (hunters.length === 1) {
      say(`Fichier lu : ${hunters[0].talismans.length} talismans, ${hunters[0].jewels.length} types de joyaux.`);
    }
  }

  async function readFile(file) {
    if (!file) return;
    if (file.size > MAX_BYTES) return say("Ce fichier dépasse 1 Mo.");
    $("gear-text").value = await file.text();
    read($("gear-text").value);
  }

  $("gear-open").addEventListener("click", () => {
    $("gear-text").value = "";
    $("gear-file").value = "";
    read("");
    $("gear-remove").hidden = !current();
    dialog.showModal();
  });
  $("gear-text").addEventListener("input", (event) => read(event.target.value));
  $("gear-file").addEventListener("change", (event) => readFile(event.target.files[0]));
  for (const type of ["dragover", "dragleave", "drop"]) {
    dialog.addEventListener(type, (event) => {
      event.preventDefault();
      $("drop").classList.toggle("over", type === "dragover");
      if (type === "drop") readFile(event.dataTransfer.files[0]);
    });
  }
  $("gear-save").addEventListener("click", () => {
    onSave(hunters[$("hunter").value || 0]);
    dialog.close();
  });
  $("gear-remove").addEventListener("click", () => {
    onRemove();
    dialog.close();
  });
}
