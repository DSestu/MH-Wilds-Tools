import { $, el } from "./dom.js";
import { decodeSave, forgetSaveKey } from "./save.js";

const MAX_BYTES = 1_000_000;
const MAX_SAVE_BYTES = 10_000_000;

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
  let reading = null; // AbortController while a save is being read

  const say = (text) => ($("gear-message").textContent = text);

  function stopReading() {
    reading?.abort();
    reading = null;
  }

  function read(text) {
    stopReading();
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
      say(`Fichier lu : ${hunters[0].talismans.length} talismans, ${hunters[0].jewels.length} types de joyaux, ${hunters[0].sets.length} sets.`);
    }
  }

  async function readSave(file) {
    if (file.size > MAX_SAVE_BYTES) return say("Ce fichier est trop gros pour être une sauvegarde.");
    $("gear-text").value = "";
    say("Lecture de votre sauvegarde… La première fois, trouver sa clé peut prendre une minute ou deux.");
    const mine = (reading = new AbortController());
    try {
      const gear = await decodeSave(await file.arrayBuffer(), mine.signal);
      if (reading === mine) read(gear);
    } catch (error) {
      if (reading !== mine) return;
      console.error(error);
      say("Cette sauvegarde n’a pas pu être lue. Choisissez data001Slot.bin, d’une version Steam du jeu.");
    }
  }

  async function readFile(file) {
    if (!file) return;
    read("");
    if ((await file.slice(0, 4).text()) === "DSSS") return readSave(file);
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
  dialog.addEventListener("close", stopReading);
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
    forgetSaveKey();
    onRemove();
    dialog.close();
  });
}
