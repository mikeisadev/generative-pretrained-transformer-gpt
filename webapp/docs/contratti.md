# Contratti delle due modalità

API congelate: chi le implementa le rispetta alla lettera, chi le usa non aspetta l'implementazione. Se un contratto non basta, si cambia **qui** prima che nel codice.
Identificatori in inglese, commenti e testi in italiano, id visibili negli indirizzi in italiano (`indovina-la-lettera`).

Indice: [1 Modalità](#1-modalità-e-finestra) · [2 Indirizzi](#2-indirizzi) · [3 Palcoscenico](#3-palcoscenico) · [4 Quadri](#4-quadri) ·
[5 Dati di una lezione](#5-dati-di-una-lezione) · [6 Adattatore del tab](#6-adattatore-del-tab) · [7 Motore](#7-motore-della-lezione) · [8 Memoria](#8-memoria-dello-studio) ·
[9 Player](#9-player-delle-azioni) · [10 Regole tecniche](#10-regole-tecniche) · [11 Scheda dell'argomento](#11-scheda-dellargomento) · [12 Livelli](#12-livelli-dal-tavolo-allatomo) ·
[13 Guscio](#13-guscio) · [14 Scheda della lezione](#14-scheda-della-lezione) · [15 Esplora](#15-esplora)

---

## 1. Modalità e finestra

```js
// js/core/mode.js — unico proprietario di html[data-mode]
import { mode } from "./core/mode.js";
mode.current;                              // "lesson" | "explore"
mode.set("explore", { reason: "user" });   // aggiorna html[data-mode], salva, avvisa. reason: "user" | "link" | "boot"
mode.onChange((current, previous, { reason }) => {});   // → funzione che toglie l'ascolto
```

Il predefinito è `lesson`. Il CSS legge `html[data-mode="lesson"]`; nessun modulo scrive quella proprietà a mano.
Le pagine sopra tutto (Mappa, Leggi) stanno in `html[data-overlay="map" | "read"]`, assente quando non c'è niente aperto.

```js
// js/core/viewport.js — la soglia del telefono in un posto solo
export const NARROW = "(max-width: 900px)";
viewport.narrow;  viewport.reducedMotion;  viewport.onChange(fn);   // → funzione che toglie l'ascolto
```

```js
// js/core/quality.js — quanto può permettersi questa macchina
quality.tier;                 // "low" (niente GPU) | "medium" | "high"; si forza con ?quality=high
quality.shadows; quality.environment; quality.bloom; quality.antialias; quality.maxPixelRatio;
```

## 2. Indirizzi

Tutti gli indirizzi di oggi restano validi e significano la stessa cosa.

| Indirizzo | Effetto |
|---|---|
| vuoto, `#mappa` | Mappa |
| `#<tab>` | apre l'argomento: in Lezione riprende da dov'eri (la prima volta, la copertina), in Esplora la scena libera |
| `#<tab>/go=lesson:4.1@2` | Lezione, tappa 4.1, battuta 2 |
| `#<tab>/go=lesson:4.1@previsione` `@verifica` | la domanda della tappa |
| `#<tab>/go=lesson:0` · `lesson:4@fine` | copertina · fine del capitolo 4 |
| `#<tab>/go=read:4.1` | Leggi, dalla tappa 4.1 |
| `#<tab>/go=scene:<id>` | Esplora, quadro `<id>` |
| `#<tab>/go=action:<id>@<n>` | Esplora, azione ferma alla fine del passo n (da 1) |
| `step:` `action:` `view:` `term:` `tensor:` `run:` … | Esplora, come oggi |

`KINDS` di `core/search.js` guadagna `lesson: "Lezione"`, `scene: "Esperimento"`, `read: "Testo"`. `app.navigate(hash, { replace })` cambia indirizzo senza far ripartire il
routing. Nella Lezione ogni **tappa** crea una voce nella cronologia, le battute la sostituiscono: «indietro» del browser torna alla tappa prima.

## 3. Palcoscenico

`ui` è ciò che restituisce `createTabLayout`; `host`, `director`, `nav` restano quelli di oggi, con queste aggiunte.

```js
// margini: ogni pannello dichiara quanto copre, con una sua chiave. Vale il massimo per lato.
host.setInsets("lesson", { left: 0, right: 0, top: 56, bottom: 280 }, { animate: true });
host.setInsets("lesson", null);            // toglie la chiave
host.insets;                               // { left, right, top, bottom } risultante, in px
ui.freeRect();                             // { left, top, width, height } in px dentro lo stage: l'area non coperta

// scena alternativa disegnata al posto di quella del tab (la usano i quadri)
host.show(scene);  host.show(null);  host.activeScene;  host.overridden;    // con una scena alternativa host.pick() → []

// riflettore: tutto scende a `level` del suo colore sullo schermo tranne gli oggetti dati. null = luce piena
host.spotlight([object3D, …], { level: 0.55, duration: 0.35 });

// disegno solo quando serve (i tab non migrati restano «sempre»)
host.renderMode = "always" | "demand";   host.invalidate();   const release = host.keepAlive("motivo");

director.focus(target, { margin, direction, minDistance, duration, showFrame });   // usa l'area libera, non lo stage intero
director.finish();                          // porta subito il volo alla meta

ui.callouts.show([{ key: "a", at: anchor, name: "Query", note: "16 × 64", side: "auto" }]);   // al massimo 4 con lettera
ui.callouts.clear();
```

- **Etichette** (`js/core/stage/callouts.js`): HTML a corpo fisso (nome 16 px, nota 14 px) con linea di richiamo SVG; `at` è un `Object3D`, un `Vector3`, un `Box3` o una funzione che
  restituisce uno dei tre. Si dispongono da sole ai lati dell'area libera senza accavallarsi; se il punto esce dallo schermo o finisce dietro, la linea sparisce e l'etichetta si attenua.
  `side`: `"left" | "right" | "top" | "bottom" | "auto"`. Senza `key` l'etichetta è neutra (niente lettera).
- **Riflettore** (`js/core/stage/spotlight.js`): scena intera → velo del colore di sfondo → secondo disegno dei soli oggetti accesi (layer 31) con lo stesso depth buffer. Non tocca i materiali.
- **Contesti WebGL**: `SceneHost` ne tiene vivi al massimo 4; i più vecchi si perdono con `forceContextLoss()` e si riprendono al ritorno.

## 4. Quadri

Un quadro è una scena autonoma: ha un suo stato, sa animare il passaggio da uno stato all'altro e sa descriversi a parole. È l'unità di tutte le scene nuove, nella Lezione
(`scene: { quadro }`) e in Esplora («Esperimenti»).

```js
// js/tabs/<tab>/quadri/<id>.js
/** @type {import("../../../core/quadro/types.js").Quadro} */
export const quadro = {
  id: "indovina-la-lettera",
  title: "Indovina la lettera",
  summary: "Le 65 probabilità dopo la frase, vere, calcolate mentre guardi.",
  truth: "vero",
  async create(ctx) {
    // … costruisce la scena una volta sola …
    return {
      root,                                   // THREE.Group: tutto ciò che si vede (senza luci né pavimento: li mette il palco)
      anchors: { frase, barre, "barra.o": mesh },     // nomi per camera, etichette e riflettore; anche funzione (id) => oggetto
      views: { frase: { target: "frase", direction: [0, 0.15, 1], margin: 1.3 }, barre: { … } },     // la prima è quella predefinita
      defaults: { text: "…", temperature: 1, reveal: false },
      set(state, { animate, motion }) {},     // riceve lo stato COMPLETO; con animate:false l'immagine è subito quella finale. Può restituire una Promise
      update(dt, elapsed) {},                 // facoltativa: solo per ciò che si muove da solo
      widgets: [ … ],                         // facoltativi, vedi sotto
      describe(state) { return "…"; },        // che cosa si vede, in una o due frasi
      dispose() {},                           // libera ciò che il palco non può sapere (ciò che sta sotto root lo libera lui)
    };
  },
};
```

**`ctx`**

| Campo | Che cos'è |
|---|---|
| `THREE` | la libreria |
| `theme` | `js/core/theme.js`: colori, ruoli, tavolozze dei dati |
| `kit` | `js/core/quadro/kit.js`: mattoni pronti (testo, targhe, tessere, matrici, barre, tubi, frecce, cornici, contatori) |
| `motion` | `js/core/quadro/motion.js`: transizioni che si possono completare di colpo |
| `load(path)` | legge un file di `webapp/data/` (JSON o binario), con cache |
| `quality`, `viewport` | §1 |
| `stage(options)` | sceglie il palco: `{ floor: "rings" \| "none", light: "theatre" \| "hardware", background }` |
| `emit(patch)` | il quadro cambia stato da solo (un clic su un oggetto): il palco richiama `set` e avvisa chi ascolta |
| `pointer` | `onClick(object, fn)`, `onHover(object, fn)`, `onDrag(object, fn)` già collegati alla navigazione |

**Comandi (`widgets`)**: dati, non DOM. Li disegna la scheda della lezione (nel margine) o il pannello di Esplora, uguali ovunque.

```js
{ id: "temperature", type: "slider", label: "Temperatura", min: 0.1, max: 2, step: 0.1, format: (v) => v.toFixed(1), key: "temperature" }
{ id: "head", type: "choice", label: "Head", options: [{ value: 0, label: "1" }, …], key: "head" }
{ id: "testo", type: "text", label: "Scrivi una frase", maxLength: 32, key: "text" }
{ id: "scopri", type: "button", label: "Scopri", patch: { reveal: true } }
{ id: "peso", type: "toggle", label: "Mostra i numeri", key: "numbers" }
```
`key` è la proprietà dello stato che cambia.

**Suono.** Un quadro può restituire anche `clips: [{ id: "originale", label: "Il brano originale" }, …]` e `sound(id) → Promise<{ samples: Float32Array, sampleRate }>`; un adattatore (§6) può offrire le stesse due cose per le scene di oggi.
Il margine (o Esplora) disegna i pulsanti con nome e durata; `js/core/sound.js` suona, uno per tutta l'app: mai da solo, un suono per volta, si ferma cambiando battuta. Per la testina che scorre: `ctx.sound.position(id)`, in secondi, `null` se non sta suonando.

**Regole.** (1) `set` dichiara tutto lo stato, mai la differenza. (2) Con `animate: false` nessuna animazione resta in corso. (3) Le animazioni passano da `motion`, così `finish()` le completa.
(4) Una cosa sola illuminata: il centro dell'attenzione è un'ancora. (5) Nessuna scritta sotto i 13 px alla vista predefinita: i nomi vanno nelle etichette. (6) Unità di scena: l'oggetto principale sta in
circa 10 unità. (7) Oltre 20.000 pezzi uguali si disegna nello shader. (8) `create` finisce in meno di 300 ms sul thread principale, oppure cede il passo.

**Palco** (`js/core/quadro/stage.js`): `const stage = createQuadroStage({ ui, tab }); await stage.open(quadro, { state, view, animate }); stage.set(state); stage.close();` Ricorda la camera del tab
e la rimette a posto alla chiusura. **Prova da soli**: `tests/quadro-demo.html?tab=<tab>&id=<id>&state=<json>&view=<vista>&quality=high&shot=1`.

## 5. Dati di una lezione

`js/tabs/<id>/lesson/index.js` e `chapter-<n>.js`: **solo dati**, importabili in Node. I test controllano ogni riferimento.

```js
export const lesson = {
  tab: "transformer",
  title: "Transformer",
  question: "Come fa una rete a scrivere una lettera dopo l'altra?",       // copertina
  promise: "Alla fine saprai seguire una «o» dalla tabella dei token alla previsione.",
  goals: ["…", "…", "…"],
  needs: ["Sapere che cos'è una matrice aiuta, ma la spieghiamo."],
  minutes: 74,
  next: "lab",
  cover: { quadro: "indovina-la-lettera", state: {…}, view: "frase" },      // la scena dietro la copertina
  chapters: [chapter1, chapter2, …],
};
// Nel file si scrive solo ciò che non sta già nella scheda dell'argomento (§11):
//   export const lesson = composeLesson(topic, { cover, chapters: [chapter1, chapter2, …] });

export const chapter4 = {
  id: "4",                           // titolo, domanda e scala arrivano dalla scheda
  takeaway: "Ogni token cerca, tra quelli prima, ciò che gli serve, e ne porta a casa una media pesata.",
  stops: [ … ],
};

const stop = {
  id: "4.1",
  title: "Ogni token fa una domanda",
  minutes: 1.8,
  covers: ["step:head.qkv", "view:neuroni"],          // contenuti di oggi raccontati qui (per la copertura e per i link)
  beats: [ {
    say: "Ogni token produce tre vettori: che cosa cerco {a}, che cosa contengo {b}, che cosa comunico se mi scegli {c}.",
    scene: { step: "head.qkv" },                      // vedi sotto. Assente: la scena resta com'è
    labels: [ { key: "a", at: "head.query", name: "Query", note: "16 × 64" }, … ],
    light: ["head.query"],                            // riflettore; assente o [] = tutto acceso
    truth: "vero", source: "webapp/data/weights.json",
    figure: { value: "3.072", unit: "pesi in una head" },
    widget: "temperature",                            // un comando del quadro aperto, mostrato nel margine
    listen: ["originale"],                            // suoni da offrire in questa battuta (§4, Suono)
    alt: "Tre matrici una dietro l'altra; dalla tessera «r» partono tre fili.",       // obbligatorio
  }, … ],
  analogy: { say: "In biblioteca la query è la tua domanda…", holds: "…", breaks: "…", at: 2 },      // at: battuta in cui compare (predefinita l'ultima)
  takeaway: "La query è una domanda scritta in 16 numeri.",
  predict: Question, predictBefore: 2,                // la previsione viene prima della battuta 2 (predefinita 1)
  check: Question,
  deep: ["step:head.qkv", "analogy:hippocampus", { title: "Perché 16?", text: "…" }],
  explore: { link: "step:head.qkv", mission: "Cambia head: quale guarda la lettera prima?" },
};
```

**Testo** (`say`, `text`, `why`…): `**forte**`, `` `codice` ``, `[[softmax|la softmax]]` apre il glossario, `{a}` richiama l'etichetta a, `{{nParams}}` una variabile del tab. Nient'altro: niente HTML.

**Scena di una battuta**

| Forma | Effetto |
|---|---|
| `{ quadro: "id", state: {…}, view: "nome" }` | un quadro; `state` si somma a `defaults` |
| `{ step: "head.qkv" }` | il passo del Percorso, con la sua camera |
| `{ action: "prompt", at: 12 }` | l'azione dal passo 12 (da 1): si anima e si ferma alla sua fine |
| `{ view: "numeri", state: {…} }` | una vista del tab |
| `{ rep: "network" \| "brain", focus: ["…"] }` | rete neurale o cervello |
| in più, con tutte: `camera: { target: "ancora", direction: [x, y, z], margin: 1.2 }` | inquadratura propria |

**Domande**

```js
{ id: "tr.4.1.verifica", kind: "check",              // "predict" | "check" | "review"
  ask: "Quali lettere possono ricevere un peso maggiore di zero?",
  options: [
    { text: "C, I e A", right: true, why: "…" },
    { text: "Solo C e I", mistake: "dimentica se stesso", why: "…" },
    { text: "C, I, A e O", mistake: "ignora la maschera", why: "…" } ],
  look: { scene: {…}, light: ["…"] },                // dove si vede la risposta
  source: "gpt/attention.py" }
```

**Onestà** (`js/core/lesson/truth.js`): `vero` letto dai file del corso o calcolato dal suo modello · `misura` pubblicata, con fonte · `dichiarato` da chi lo produce · `calcolo` nostro, con il conto ·
`stima` · `dedotto` non confermato · `riprodotto` in un esperimento indipendente · `simulazione` didattica · `schema` forma semplificata.

**Misure** (controllate dai test): 2-6 battute per tappa; 12-45 parole per battuta (ideale 28); al massimo 4 etichette di 4 parole; domanda ≤ 30 parole, senza «non»; tre opzioni di lunghezza simile;
`why` ≤ 45 parole; nessuna frase oltre 30 parole; `alt`, `truth` e `takeaway` sempre presenti.

## 6. Adattatore del tab

`createTab` restituisce `{ tab, activate, deactivate, goto, lesson }`. `lesson` nasce da un aiuto comune: il tab dichiara solo ciò che è diverso.

```js
import { createLessonAdapter } from "../../core/lesson/adapter.js";
const lesson = createLessonAdapter({
  app, ui, tab,
  load: () => import("./lesson/index.js").then((m) => m.lesson),
  quadri: { "indovina-la-lettera": () => import("./quadri/indovina-la-lettera.js") },     // caricati alla prima apertura
  catalog: [{ id: "indovina-la-lettera", title: "…", summary: "…" }],                      // per «Esperimenti» e per la ricerca
  anchor: (id) => tab.registry.get(id) ?? null,       // ancore delle scene di oggi
  vars: () => tab.vars,                               // {{variabili}}
  deep: (ref) => null,                                // riferimenti speciali; null = ci pensa il nucleo
  show: { view: async (scene, { animate }) => {} },   // sostituisce il modo di mostrare un tipo di scena
  rest: () => {},                                     // scena a riposo
});
```

Il nucleo sa già mostrare `step` (`tab.menu.select`), `action` (player), `view` (`instance.goto`), `rep` (`ui.reps.show`), `quadro` (palco) e sa già aprire in «Approfondisci»
`step:` `action:` `view:` `scene:` `term:` `analogy:` `network:` `chart:` `code:` e i testi liberi.

## 7. Motore della lezione

Il ciclo di una battuta. Ogni richiesta ha un numero: l'ultima vince, le altre smettono di toccare la scena.

```
testo e bollino (≤ 100 ms) → la scheda si misura → margini → scena → camera → etichette e riflettore → [animazione finita] traccia
```

```js
// js/core/lesson/engine.js
engine.open(tabId, "4.1@2" | null);   engine.next();   engine.back();   engine.goTo("4.1@2");   engine.replay();   engine.leave();
engine.state;                       // { tab, lesson, frame, index, total, stop, chapter, settled }
engine.on("frame" | "settled" | "leave", fn);
```

`model.js` (puro) srotola una lezione in **fotogrammi**: copertina (`0`), previsione, battute, verifica, fine capitolo (`4@fine`). `schema.js` (puro) la controlla.
`snapshot.js` salva camera, rappresentazione, vista, azione e passo quando si entra o si esce, e li rimette a posto.

## 8. Memoria dello studio

`js/core/lesson/store.js`, sempre protetta da errori di `localStorage`:

| Chiave | Contenuto |
|---|---|
| `gpt-lesson.study` | `{ v: 1, mode, tab, positions: { transformer: "4.1@2" }, voice: false }` |
| `gpt-lesson.study.<tab>` | `{ v: 1, seen: ["4.1"], answers: { "tr.4.1.verifica": { option: 0, right: true, at: 1766620800000 } } }` |
| `gpt-lesson.progress.<tab>` | **di oggi, non si tocca**: i passi già visti |

## 9. Player delle azioni

```js
await player.playStep(id, n, { animate: true });   // avvia l'azione se serve, va al passo n (da 1), lo anima e si ferma alla sua fine
player.pauseAtStepEnd = true;                       // si ferma alla fine di ogni passo
player.on("stepend", (ctx) => {});
```

Prima di usarli nella lezione vanno guardati, perché saltando dritti al passo l'immagine cambia: Transformer `prompt` (ultimo passo) e `training-run`; Immagini `vae` (ultimo); Laboratorio `attention`
(passo 5); le 8 azioni `full-*` non sono mai state provate.

## 10. Regole tecniche

1. La scheda della lezione vive in `#lesson-root`, fratello di `#app`: **mai** dentro `.tab` (con una rappresentazione aperta `reps.css` nasconde tutto ciò che c'è lì).
2. Con una rappresentazione aperta i voli si scartano: prima `reps.show("main")` e `director.noteUserIntent()`, poi il volo. L'indirizzo si aggiorna **prima** di chiedere il volo.
3. Niente tone mapping sulle scene con dati: ACES cambia l'83-95% dei pixel e la legenda non corrisponde più. Nelle scene di oggetti fisici solo la curva «a spalla» (`js/core/quadro/tone.js`); ambiente e ombre calcolate solo lì, bloom mai.
4. Colori solo da `theme.js` e `tokens.css`; `.set("#…")`, mai `.setHex("#…")`.
5. Testo non nostro (file caricati, input dello studente) solo con `textContent`. Mai `innerHTML`.
6. Un `THREE.Color`, `Vector3` o array creato a ogni frame è un difetto.
7. Alcuni test leggono i sorgenti: `installRepresentations` sta dopo i pannelli e prima di «Fonti»; `goto` comincia da `reps.goto`.
8. Chi riscrive un testo di oggi lo dichiara in `EXCEPTIONS` di `tests/contentInventory.mjs` con prima, dopo e perché.

## 11. Scheda dell'argomento

`js/tabs/<id>/topic.js`: ciò che la Mappa, il menu e la copertina mostrano **prima** di caricare la lezione. Pochi KB, solo dati, nessun import.

```js
export const topic = {
  id: "transformer", title: "Transformer", short: "Transformer",     // short: per la barra, al massimo 11 caratteri
  path: "main",                          // "main" il percorso principale | "branch" un ramo che si apre quando si vuole
  question: "…?", promise: "Alla fine saprai …", goals: ["Raccontare …", …], needs: ["…", …],
  next: "lab",                           // argomento successivo, null alla fine
  chapters: [{ id: "1", title: "…", question: "…?", minutes: 6, stops: 4, scale: "text" }, …],
};                                       // scale: text | model | numbers | frontier | machine | silicon
```

`js/core/lesson/compose.js` unisce scheda e capitoli nella forma del §5. `tests/topics.test.mjs` controlla che tappe e minuti della scheda corrispondano alla lezione vera: chi aggiunge o toglie una
tappa aggiorna la scheda nello stesso lavoro.

## 12. Livelli: dal tavolo all'atomo

Nell'argomento Inferenza ogni pezzo fisico è un **livello**: un quadro normale (§4) che dichiara quanto è grande davvero e dove, dentro di lui, abita il livello più piccolo.

```js
export const quadro = {
  id: "sm", title: "Un'officina: lo Streaming Multiprocessor", truth: "schema",
  meters: 2.8e-3,                        // misura vera del lato maggiore, che nella scena vale 10 unità
  everyday: "un granello di sabbia",     // oggetto quotidiano della stessa taglia
  faithful: "Proporzioni dai documenti di NVIDIA; la disposizione interna è nostra.",     // che cosa è fedele e che cosa no
  async create(ctx) {
    return {
      /* … come ogni quadro … */
      portals: { "tensor-core": { at: object3D, size: 0.93 } },     // dove abita il figlio e quanto misura il suo lato, in unità di questa scena
    };
  },
};
```

Il quadro **`ascensore`** compone i livelli: la camera scende verso il portale, il figlio compare dentro il padre alla scala giusta, quando riempie circa metà della finestra il padre si dissolve e le coordinate
ripartono dal figlio (niente numeri minuscoli, niente sfarfallio). Stato: `{ route: "gpu" | "ram" | "cpu", at: "<id del livello>" }`. Righello logaritmico da 1 m a 0,1 nm sempre visibile, con l'oggetto quotidiano.
Perché i passaggi si leggano: il figlio alla sua vista predefinita e il portale del padre hanno la **stessa sagoma e lo stesso orientamento** (visti dall'alto, lato lungo lungo x), e i colori dei pezzi in comune coincidono.

## 13. Guscio

```html
<a class="skip-link" href="#app">Vai al contenuto</a>
<header class="topbar">…</header>
<div id="app"></div>             <!-- una .tab-root per argomento: scena e pannelli di Esplora -->
<div id="lesson-root"></div>     <!-- scheda della lezione (§14) -->
<div id="overlay-root"></div>    <!-- Mappa, Leggi, menu dell'argomento, avvisi -->
```

`js/app.js` tiene l'elenco degli argomenti, la loro creazione e gli indirizzi; tutto il resto del guscio sta in `js/core/shell/`.

```js
app.tabs;                                // [{ id, title, short, topic, keywords, load, search }], nell'ordine della Mappa
app.current;                             // id dell'argomento aperto, null finché si è solo nella Mappa
app.engine;                              // il motore della lezione (§7): uno per tutta l'app
app.open(id); app.goto(id, target); app.whenReady(id); app.openSearch(testo); app.showTerm(id); app.bus;      // come oggi
app.navigate(hash, { replace: false });  // cambia indirizzo senza rifare il percorso
app.overlay.open("map" | "read", { tab, stop });   app.overlay.close();   app.overlay.current;                 // null se non c'è niente sopra
app.switchMode("lesson" | "explore");    // l'altra modalità, nello stesso punto
```

- **Una pagina sopra tutto** (`overlay`) rende `#app` e `#lesson-root` `inert`, ferma le scene e riceve il fuoco; Esc la chiude e il fuoco torna dov'era. L'indirizzo la descrive, quindi «indietro» la chiude.
- **Lo stesso punto.** Lezione → Esplora: resta ciò che si vede (quadro con il suo stato, passo, azione ferma, vista), senza voli, e nella barra compare «↩ Torna a 4.2». Esplora → Lezione: si torna alla battuta lasciata.
  Accanto a un contenuto di Esplora raccontato da una tappa c'è «Spiegato in 4.2» (`model.stopFor(ref)`): è un'altra intenzione, quindi un altro comando.
- **Piani** (in `tokens.css`; nessun altro valore di `z-index` nel codice nuovo): `--z-scene` 0, `--z-panel` 10, `--z-lesson` 20, `--z-menu` 30, `--z-overlay` 40, `--z-toast` 50.

```js
// js/core/shell/map/index.js        la Mappa: elenco degli argomenti in HTML, e il teatro in 3D che lo segue
createMap({ app, root }) → { open(), close() };
// js/core/shell/paths.js (puro)     i percorsi di studio: «completo» è quello predefinito
PATHS;                                                       // [{ id, title, for, steps: [{ tab, chapters: ["1", "4"] }] }]
nextChapter(pathId, { tab, chapter }) → { tab, chapter } | null;      // lo usa anche la fine di un capitolo
pathMinutes(path, topics); pathProgress(path, topics, study);
```

## 14. Scheda della lezione

Tutto il DOM della Lezione vive in `#lesson-root` e lo disegna `js/core/lesson/ui/`, ascoltando il motore. Nessun modulo della scheda parla con la scena: chiede al motore.

```js
// js/core/lesson/ui/index.js
mountLessonUi({ app, engine, root }) → { element, dispose() };          // disegna ogni fotogramma: copertina, previsione, battuta, verifica, fine capitolo
// js/core/lesson/ui/deep.js
createDeepDrawer({ app, engine, root }) → { open(ref?), close(), isOpen };      // «Approfondisci», 480 px a destra (sul telefono foglio intero)
// js/core/lesson/ui/more.js
createMoreMenu({ app, engine }) → { element };                          // «…»: Leggi questa tappa, Ascolta, Copia il link, Rivedi, Tasti
// js/core/lesson/ui/reader.js
createReader({ app, root }) → { open({ tab, stop }), close() };         // la pagina Leggi, dagli stessi dati
// js/core/lesson/ui/widget.js
renderWidget(widget, { value, state, onChange }) → HTMLElement;         // un comando di un quadro: lo usano il margine e Esplora
```

- **Tasti** (`progetto.md` §4.3) attivi se il fuoco non è in un campo. I tasti che muovono la scena (W A S D, Q E, frecce) nella Lezione valgono solo con il fuoco sulla scena: `→` è sempre «avanti» altrove.
- **La prima volta** non c'è un tutorial: due suggerimenti compaiono quando servono (come si gira la scena; che cosa dice il bollino) e spariscono appena si fa quella cosa. Si ricordano in `gpt-lesson.study`.
- **Un annuncio per battuta**: un solo `aria-live="polite"` con testo, poi `alt`. Le animazioni non annunciano niente.
- **Rispondere non è obbligatorio.** «Avanti» funziona anche senza rispondere; dopo la risposta si vedono la spiegazione dell'opzione scelta e quella giusta, e la scena va dove dice `look`.

## 15. Esplora

`createTabLayout` restituisce, oltre a oggi, `ui.dock` e `ui.toolbar`. Le classi e le API di oggi (`sidebar.addPane`, `codePanel.show`, `charts.section`, `installRepresentations`…) restano: cambia dove si vedono.

```js
// js/core/ui/dock.js — colonna destra di 400 px: un pannello per volta, chiusa finché non la si chiede
ui.dock.add({ id: "codice", title: "Codice", icon: "code", element, onShow, onHide });      // → { setHidden(bool), setBadge(testo | null) }
ui.dock.open(id); ui.dock.close(); ui.dock.toggle(id); ui.dock.current; ui.dock.onChange((id) => {});

// js/core/ui/toolbar.js — una riga in basso. Gruppi in quest'ordine: rappresentazioni, livelli, vista, pannelli, navigazione
ui.toolbar.group("vista").add({ id, icon, label, pressed, onClick });      // oppure .add(elemento)
ui.toolbar.onOverflow;                                                     // ciò che non ci sta va in «Altro», dal fondo del gruppo meno usato

// js/core/ui/sidebar.js — indice di 280 px: sezioni una sotto l'altra, una aperta per volta, ognuna con il suo scorrimento
sidebar.addPane({ id, title, hint, icon, place: "index" | "dock" });       // "dock": il pannello nasce nella colonna destra (Fonti, Cervello, Scheda)
```

- Indice, colonna destra e barra dichiarano quanto coprono con `host.setInsets("index" | "dock" | "toolbar", …)`: nessuno misura gli altri.
- **Esperimenti**: `installQuadri({ ui, tab, catalog, quadri, lesson })` (`js/core/quadro/explore.js`) aggiunge la sezione all'indice, apre un quadro nella scena (`go=scene:<id>`) e mette nella colonna destra titolo, riassunto, bollino, comandi,
  viste e «Spiegato in 4.2». Chiudere un quadro riporta alla scena del tab, dov'era.
- **Un argomento fatto solo di quadri**: `createQuadroTab(root, app, { id, topic, lesson, catalog, quadri, home })` (`js/core/quadro/tab.js`) restituisce un tab completo (§6) senza scena classica: la scena di base è il quadro `home`.
- **Tempo di lettura**: in Esplora un passo di un'azione dura almeno quanto serve a leggere la sua didascalia (`readingSeconds`, 150 parole al minuto); chi vuole correre ha «Avanti».
