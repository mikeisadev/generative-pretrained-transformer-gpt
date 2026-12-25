// I colori hanno una sola fonte: js/core/theme.js e css/tokens.css, con gli stessi nomi e valori.
//   node --test webapp/tests/theme.test.mjs
// Un colore scritto a mano altrove sfugge al tema: qui si elencano le sole eccezioni, con il loro motivo.
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { hue } from "../js/core/theme.js";

const ROOT = fileURLToPath(new URL("../", import.meta.url));

/** File in cui i colori sono dati o materiali fisici, non scelte di tema. */
const DATA_FILES = [
  /^js\/core\/theme\.js$/,
  /^css\/tokens\.css$/,
  /^js\/core\/brain\//, // tinte dei tessuti e delle regioni anatomiche
  /^js\/core\/ui\/chartMath\.js$/, // tavolozza dei grafici, validata per i daltonici
  /^js\/shared\/weights\/display\.js$/, // scala dei valori dei pesi
];

/** Colori fuori tavolozza ancora in uso: l'elenco può solo accorciarsi. */
const LEFTOVERS = new Set(
  `#ffffff #000000 #1e3a5f #d95926 #5b6577 #1e2532 #141922 #fff4d6 #3b1f5e #123b33 #0a1120 #1e1b2e #2e2850 #0a101d #3f1d1d #14231a #0e4a5c #3987e5 #0f1b31 #12233f #101a2e #16233d #7c8aa0 #0e2a44 #173152`.split(" "),
);

const filesOf = (dir, ext) =>
  readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return filesOf(path, ext);
    return path.endsWith(ext) ? [path] : [];
  });

const cssName = (name) => `--${name.replace(/(\d+)$/, "-$1")}`;
const withoutComments = (text) => text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*(\/\/|\*).*$/gm, "");

/** Tutti i colori scritti a mano in un file: "#rrggbb" e, nel JavaScript, 0xrrggbb. */
function handwritten(path) {
  const text = withoutComments(readFileSync(path, "utf8"));
  const pattern = path.endsWith(".js") ? /(?:(["'`])#|\b0x)([0-9a-fA-F]{6})(?![0-9a-fA-F])/g : /()#([0-9a-fA-F]{6})\b/g;
  return [...text.matchAll(pattern)].map((m) => `#${m[2].toLowerCase()}`);
}

test("tema: theme.js e tokens.css hanno gli stessi nomi e gli stessi valori", () => {
  const css = readFileSync(join(ROOT, "css/tokens.css"), "utf8");
  const declared = Object.fromEntries([...css.matchAll(/(--[a-z]+-\d+):\s*(#[0-9a-f]{6});/g)].map((m) => [m[1], m[2]]));
  const expected = Object.fromEntries(Object.entries(hue).map(([name, value]) => [cssName(name), value]));
  assert.deepEqual(declared, expected);
});

test("tema: nessun nuovo colore scritto a mano fuori dal tema", () => {
  const wrong = [];
  for (const path of [...filesOf(join(ROOT, "js"), ".js"), ...filesOf(join(ROOT, "css"), ".css")]) {
    const file = relative(ROOT, path).replaceAll("\\", "/");
    if (DATA_FILES.some((re) => re.test(file))) continue;
    for (const color of handwritten(path)) if (!LEFTOVERS.has(color)) wrong.push(`${file}: ${color}`);
  }
  assert.deepEqual(wrong, [], "usa un token di js/core/theme.js (o aggiungine uno)");
});

test("tema: i token sono testo, quindi niente setHex() con i colori del tema", () => {
  const wrong = filesOf(join(ROOT, "js"), ".js")
    .filter((path) => !/js\/core\/brain\//.test(path))
    .filter((path) => /\.setHex\(/.test(withoutComments(readFileSync(path, "utf8"))))
    .map((path) => relative(ROOT, path));
  assert.deepEqual(wrong, [], "THREE.Color.set() accetta testo e numeri; setHex() solo numeri");
});
