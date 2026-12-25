// Lettura dei mini-modelli del tab «Oltre il transformer» (js/tabs/future/model/bundle.js).
import assert from "node:assert/strict";
import test from "node:test";

import { decodeBundle, loadBundle } from "../js/tabs/future/model/bundle.js";

const base = { format_version: 1, id: "prova", title: "Prova", byte_order: "little", file: "prova.bin", config: {}, results: {}, provenance: {} };

function sample() {
  const buffer = new ArrayBuffer(16);
  new Float32Array(buffer, 0, 2).set([1.5, -2]);
  new Uint8Array(buffer, 8, 3).set([7, 8, 9]);
  new Uint16Array(buffer, 12, 2).set([0x3c00, 0xc000]); // 1 e −2 in float16
  const tensors = [
    { name: "w", dtype: "f32", shape: [1, 2], offset: 0, numel: 2 },
    { name: "ids", dtype: "u8", shape: [3], offset: 8, numel: 3 },
    { name: "h", dtype: "f16", shape: [2], offset: 12, numel: 2 },
  ];
  return { manifest: { ...base, bytes: 16, tensors }, buffer };
}

test("ogni tipo torna con i valori e la forma dichiarati", async () => {
  const { manifest, buffer } = sample();
  const asked = [];
  const bundle = await loadBundle("prova", {
    base: "x/",
    loadJson: async (url) => (asked.push(url), manifest),
    loadBuffer: async (url) => (asked.push(url), buffer),
  });
  assert.deepEqual(asked, ["x/prova.json", "x/prova.bin"]);
  assert.deepEqual([...bundle.tensors.w], [1.5, -2]);
  assert.deepEqual([...bundle.tensors.ids], [7, 8, 9]);
  assert.deepEqual([...bundle.tensors.h], [1, -2]);
  assert.deepEqual(bundle.shapes.w, [1, 2]);
});

test("un file incompleto o un manifesto sbagliato danno un errore chiaro", async () => {
  const { manifest, buffer } = sample();
  assert.throws(() => decodeBundle(manifest, buffer.slice(0, 12)), /attesi 16 byte, ricevuti 12/);
  const outside = structuredClone(manifest);
  outside.tensors[2].offset = 16;
  assert.throws(() => decodeBundle(outside, buffer), /posizione o forma di h/);
  const reshaped = structuredClone(manifest);
  reshaped.tensors[0].shape = [3];
  assert.throws(() => decodeBundle(reshaped, buffer), /posizione o forma di w/);
  await assert.rejects(loadBundle("prova", { loadJson: async () => ({ ...manifest, format_version: 9 }) }), /formato 9 non supportato/);
  await assert.rejects(loadBundle("altro", { loadJson: async () => manifest }), /atteso il bundle altro/);
});
