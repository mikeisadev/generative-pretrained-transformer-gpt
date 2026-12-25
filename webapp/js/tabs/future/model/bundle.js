/**
 * Lettura dei mini-modelli esportati da `gpt/frontier` (vedi `gpt/frontier/bundle.py`).
 *
 * Un bundle è un manifesto JSON più un file binario con i tensori uno dopo l'altro. Il manifesto si controlla
 * prima di usarlo: un file a metà o di un'altra versione deve dare un errore chiaro, non numeri sbagliati.
 */
import { fetchBuffer, fetchJson, float16ToFloat32 } from "../../../core/binary.js";

export const BUNDLE_FORMAT_VERSION = 1;
const DEFAULT_BASE = "data/future/";

/** Per ogni tipo del manifesto: byte per elemento e come leggerlo. I float16 diventano float32, gli altri restano viste. */
const READERS = {
  f32: { bytes: 4, read: (buffer, offset, count) => new Float32Array(buffer, offset, count) },
  f16: { bytes: 2, read: (buffer, offset, count) => float16ToFloat32(buffer.slice(offset, offset + 2 * count)) },
  i32: { bytes: 4, read: (buffer, offset, count) => new Int32Array(buffer, offset, count) },
  u16: { bytes: 2, read: (buffer, offset, count) => new Uint16Array(buffer, offset, count) },
  u8: { bytes: 1, read: (buffer, offset, count) => new Uint8Array(buffer, offset, count) },
};

/**
 * @typedef {object} Bundle
 * @property {string} id
 * @property {string} title
 * @property {object} config        configurazione del modello
 * @property {object} results       numeri misurati in Python, da mostrare così come sono
 * @property {object} provenance    comando, seme, passi
 * @property {Record<string, Float32Array|Int32Array|Uint16Array|Uint8Array>} tensors
 * @property {Record<string, number[]>} shapes
 */

/**
 * Carica un bundle.
 * @param {string} id nome del file senza estensione
 * @param {{ base?: string, loadJson?: (url: string) => Promise<object>, loadBuffer?: (url: string) => Promise<ArrayBuffer> }} [options]
 *   in Node (test) si passano caricatori che leggono dal disco
 * @returns {Promise<Bundle>}
 */
export async function loadBundle(id, { base = DEFAULT_BASE, loadJson = fetchJson, loadBuffer = fetchBuffer } = {}) {
  const manifest = await loadJson(`${base}${id}.json`);
  checkManifest(manifest, id);
  return decodeBundle(manifest, await loadBuffer(`${base}${manifest.file}`));
}

/** Manifesto + byte → bundle. Separata dal caricamento perché i test la usano con dati costruiti a mano. */
export function decodeBundle(manifest, buffer) {
  if (buffer.byteLength !== manifest.bytes) {
    throw new Error(`${manifest.id}: attesi ${manifest.bytes} byte, ricevuti ${buffer.byteLength}`);
  }
  const tensors = {};
  const shapes = {};
  for (const { name, dtype, shape, offset, numel } of manifest.tensors) {
    const reader = READERS[dtype];
    if (!reader) throw new Error(`${manifest.id}: tipo sconosciuto ${dtype} per ${name}`);
    const fits = Number.isInteger(offset) && offset >= 0 && offset % 4 === 0 && offset + numel * reader.bytes <= buffer.byteLength;
    if (!fits || shape.reduce((a, b) => a * b, 1) !== numel) {
      throw new Error(`${manifest.id}: posizione o forma di ${name} non valida`);
    }
    tensors[name] = reader.read(buffer, offset, numel);
    shapes[name] = shape;
  }
  const { id, title, config, results, provenance } = manifest;
  return { id, title, config, results, provenance, tensors, shapes };
}

function checkManifest(manifest, id) {
  if (manifest?.format_version !== BUNDLE_FORMAT_VERSION) {
    throw new Error(`${id}: formato ${manifest?.format_version} non supportato (atteso ${BUNDLE_FORMAT_VERSION})`);
  }
  if (manifest.id !== id) throw new Error(`atteso il bundle ${id}, trovato ${manifest.id}`);
  if (manifest.byte_order !== "little" || !Array.isArray(manifest.tensors)) throw new Error(`${id}: manifesto non valido`);
}
