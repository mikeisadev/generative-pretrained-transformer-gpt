# Punti di contatto di un tab nuovo

Copia la lista nel tuo piano e spuntala. L'ultima colonna dice chi si accorge se il punto manca: dove c'è scritto
"nessuno" devi controllare tu.

| # | File | Che cosa ci va | Chi se ne accorge |
|---|---|---|---|
| 1 | `webapp/js/tabs/<id>/content.js` | passi del Percorso e fonti, soli dati: `{ id, title, children: [{ id, title, text, focus?, code?, math? }] }` | `search.test.mjs`, inventario |
| 2 | `webapp/js/tabs/<id>/search.js` | `searchIndex`: ogni passo, azione e vista `{ id, kind: "step" \| "action" \| "view", title, text?, keywords? }`, senza three.js | `search.test.mjs`; se manca, 404 in console |
| 3 | `webapp/js/tabs/<id>/index.js` | `createTab(root, app)` → `{ tab, activate, deactivate, goto, lesson }`: `lesson` da `createLessonAdapter` (`contratti.md`, "Adattatore del tab"), `tab` con `ui` e `menu`; con `createTabLayout(root, { code: true, charts: true, player: true })`, `Menu` con `tabId`, `installStepKeys` | si vede all'apertura |
| 4 | `webapp/js/app.js` | voce in `TABS`: `id`, `title` (lo stesso della scheda, punto 6), `description`, `keywords`, `load`, `search` | il tab non compare |
| 5 | `webapp/css/tabs/<id>.css` e `webapp/index.html`; tinta dell'argomento in `tokens.css` e `theme.js` | foglio di stile con prefisso di classe del tab e il suo `<link>`; `[data-tab="<id>"]` e `ACCENT_HUES` con la stessa tinta | nessuno: il tab appare senza stile, o con la tinta del Transformer |
| 6 | `webapp/js/tabs/<id>/topic.js`, `lesson/index.js`, `lesson/chapter-<n>.js`, `quadri/` | la scheda che legge la Mappa (`contratti.md`, "Scheda dell'argomento"); la lezione, soli dati, con `composeLesson(topic, …)`; le scene, ognuna anche nel `catalog` dell'adattatore | `topics.test.mjs` (scheda e lezione dicono la stessa cosa), i test delle lezioni; un quadro fuori dal catalogo non lo nota nessuno |
| 7 | `webapp/js/tabs/<id>/network.js`, `brain.js` | specifiche di soli dati per Rete neurale e Cervello, collegate con `installRepresentations` prima del pannello Fonti | `*-reps.test.mjs` del tab, da scrivere |
| 8 | `webapp/js/core/glossary.js` e `TAB_STEPS` in `webapp/tests/search.test.mjs` | i termini nuovi, con definizione, analogia e `go` verso un passo che esiste; il nome dell'elenco dei passi del tab | `search.test.mjs` ("tab sconosciuto") |
| 9 | `webapp/tests/screenshot.mjs` | id in `ALL_TABS`, viste principali in `VIEWS`, viste pesanti in `HEAVY` | nessuno: il tab non viene fotografato |
| 10 | `webapp/tests/contentInventory.mjs` | scheda in `TAB_CARDS` se il tab non segue la forma standard, poi `--aggiorna` | **nessuno**: finché non lo lanci il tab nuovo non è protetto, e una frase tolta passa in silenzio |
| 11 | `webapp/tests/contentInventory.browser.mjs` | oggetto del tab in `HANDLES`, poi `--aggiorna` anche qui | `content-inventory.test.mjs`, dopo il punto 10 |
| 12 | `webapp/tests/<id>*.test.mjs` | il test minimo qui sotto, poi i moduli puri del tab: numeri, stati, coerenza con le fonti | nessuno: un risultato di ricerca che porta a un passo inesistente non lo nota nessun altro |
| 13 | `webapp/tests/fidelity-fixes.test.mjs` | id in `TABS`, se il tab ha un `brain.js` | nessuno |
| 14 | `webapp/ARCHITECTURE.md`, `README.md` | riga nella tabella "Gli altri tab", riga nella tabella dei tab del README, numero dei tab dove è scritto a parole | nessuno: cerca "sei tab" |
| 15 | `window.__<nome>Tab` | l'oggetto del tab per console e script di verifica | lo script al punto 11 |

**Chi li fa.** Con il lavoro diviso per blocchi (`webapp/docs/progetto.md`, "Chi fa che cosa") chi scrive l'argomento tocca solo 1, 2, 3, 6, 7, 12, 15 e il suo foglio di stile.
Gli altri punti sono file comuni: prepara il testo esatto da inserire e consegnalo nel resoconto, li applica chi integra.

## Voce in `TABS`

```js
{
  id: "inference",
  title: "Inferenza dalla A alla Z",
  description: "Dal prompt al token dentro un server vero, fino al transistor.",
  keywords: ["gpu", "server", "hbm", "vram", "memoria unificata"],
  load: () => import("./tabs/inference/index.js"),
  search: () => import("./tabs/inference/search.js"),
},
```

L'`id` finisce negli indirizzi e nei progressi: corto, minuscolo, definitivo.

## Il test minimo

```js
// webapp/tests/<id>.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { STEPS } from "../js/tabs/<id>/content.js";
import { searchIndex } from "../js/tabs/<id>/search.js";

test("ogni passo del Percorso sta nella ricerca, e viceversa", () => {
  const path = STEPS.flatMap((section) => section.children.map((step) => step.id));
  assert.equal(new Set(path).size, path.length, "id dei passi unici");
  assert.deepEqual(searchIndex.filter((entry) => entry.kind === "step").map((entry) => entry.id).sort(), [...path].sort());
});
```

## Quando rifare la fotografia dei contenuti

I punti 10 e 11 si fanno **insieme e alla fine**, a tab completo: lo script nel browser presuppone grafici, player, Rete neurale e Cervello, e senza si ferma con un
errore poco chiaro (`reading 'isOpen'`, `reading 'show'`). Scrivono lo stesso file in `webapp/tests/data/`: se due tab nascono in parallelo li lancia una persona sola, dopo tutti e due.

## `goto`, il minimo

```js
async goto({ kind, id }) {
  if (await reps.goto({ kind, id })) return true;                               // view:rete, view:cervello
  if (kind === "step") return tab.menu.reveal(id, { sidebar: ui.sidebar });
  if (kind === "action") { if (!ACTION_IDS.has(id)) return false; ui.sidebar.select("azioni"); ui.player.start(id); return true; }
  if (kind === "view") return tab.showView(id);                                  // false se l'id non esiste; scene, lesson e read li apre il nucleo
  return false;
}
```

`false` fa comparire l'avviso "questo link non esiste più": non restituire `true` per un id sconosciuto.

## Prima di dichiarare finito il collegamento

- Apri il tab da un indirizzo diretto a pagina appena caricata, non solo dal menu.
- Passa a un altro tab e torna: la scena riprende da dov'era, senza errori in console.
- Cerca (`Ctrl+K`) una parola del tab prima di averlo mai aperto: i passi escono.
