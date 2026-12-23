// Runs apart from the page, which stays usable during a long key search
import init, { read_save } from "./save_reader/save_reader.js";

onmessage = async ({ data: { save, firstId, count } }) => {
  try {
    await init();
    postMessage({ gear: read_save(new Uint8Array(save), firstId, count) });
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
