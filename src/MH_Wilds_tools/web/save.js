// Reads a game save in the browser. The save never leaves it.

const KEY = "mh-wilds-tools-steam-id"; // Key of the last save read, slow to find again
const FIRST_ID = 76561197960265728n; // SteamID64 of account 0. Accounts are numbered on 32 bits
const ACCOUNTS = 2 ** 32;
const CHUNK = 2 ** 24;

function ask(worker, save, firstId, count) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data.gear));
    worker.onerror = (event) => reject(new Error(event.message ?? "worker failed"));
    worker.postMessage({ save, firstId, count: BigInt(count) });
  });
}

// Lowest account numbers first, shared between workers
function search(workers, save) {
  let next = 0;
  return new Promise((resolve, reject) => {
    const work = async (worker) => {
      while (next < ACCOUNTS) {
        const first = next;
        next += CHUNK;
        const gear = await ask(worker, save, FIRST_ID + BigInt(first), CHUNK);
        if (gear) return resolve(gear);
      }
    };
    Promise.all(workers.map(work)).then(() => reject(new Error("no Steam account opens this save")), reject);
  });
}

// Gear as text, in the exporter's format. Once aborted, never settles.
export async function decodeSave(save, signal) {
  const cores = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
  const workers = [];
  const start = () => {
    workers.push(new Worker(new URL("save_worker.js", import.meta.url), { type: "module" }));
    return workers.at(-1);
  };
  const stop = () => workers.forEach((worker) => worker.terminate());
  signal.addEventListener("abort", stop);
  try {
    const known = readKey();
    let gear = await ask(start(), save, known ?? FIRST_ID, 1); // Also refuses a file that is not a save
    if (!gear) {
      while (workers.length < cores) start();
      gear = await search(workers, save);
    }
    keepKey(JSON.parse(gear).steam_id);
    return gear;
  } finally {
    stop();
  }
}

function readKey() {
  try {
    return BigInt(localStorage.getItem(KEY)) || null;
  } catch {
    return null; // Nothing usable stored, or storage blocked
  }
}

function keepKey(steamId) {
  try {
    localStorage.setItem(KEY, steamId);
  } catch {
    // Storage blocked: the key is searched for each time
  }
}

export function forgetSaveKey() {
  localStorage.removeItem(KEY);
}
