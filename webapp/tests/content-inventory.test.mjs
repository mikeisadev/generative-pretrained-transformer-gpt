// Nessun contenuto didattico deve andare perso quando si riprogetta l'interfaccia:
//   node --test webapp/tests/content-inventory.test.mjs
// Confronta l'inventario di oggi (contentInventory.mjs: passi, testi frase per frase, formule, azioni, viste,
// pannelli, grafici, fonti, glossario, scorciatoie, link, Rete neurale, Cervello, modelli e run) con la fotografia
// di prima (data/content-baseline.json). Un testo può crescere, spostarsi in un altro file, cambiare impaginazione;
// se sparisce o si accorcia il test dice quale frase e dove stava. Le riformulazioni volute si dichiarano, con il
// motivo, in EXCEPTIONS (contentInventory.mjs). I testi che nascono solo nel browser li controlla
// contentInventory.browser.mjs --verifica.
import assert from "node:assert/strict";
import { test } from "node:test";

import { EXCEPTIONS, collectInventory, compareInventories, countContents, describeProblems, isAnalogy, looseKey, proseLiterals, readBaseline, scanSource, sentenceKey, sentences, signInventory, signature } from "./contentInventory.mjs";

// --- la garanzia, sulla web app vera ---------------------------------------------------------

const { moduli: photo = {}, pagina: page = {} } = readBaseline();
const today = await collectInventory();

test("contenuti: niente è andato perso rispetto alla fotografia", () => {
  const { problems } = compareInventories(photo, today, EXCEPTIONS);
  assert.equal(problems.length, 0, describeProblems(problems));
});

test("contenuti: ogni eccezione serve ancora, dice il perché e porta a un testo che esiste", () => {
  assert.deepEqual(compareInventories(photo, today, EXCEPTIONS).idle, []);
});

test("la fotografia copre tutta la web app: tab, passi, azioni, viste, grafici, glossario, scorciatoie, pagina", () => {
  const counts = countContents(photo);
  const total = (what) => Object.values(counts).reduce((n, c) => n + c[what], 0);
  // le misure della versione di partenza (24 dicembre 2026): una fotografia rifatta su una web app a metà si vede
  for (const [what, least] of Object.entries({ passi: 141, azioni: 52, viste: 146, pannelli: 41, grafici: 83, "analogie col cervello": 59, link: 376 })) assert.ok(total(what) >= least, `${what}: ${total(what)}, erano ${least}`);
  assert.ok(Object.keys(photo.glossario).length >= 47);
  assert.equal(photo.scorciatoie.navigazione.KeyW, "panY +");
  assert.deepEqual(Object.keys(page).sort(), Object.keys(photo.tab).sort(), "la parte `pagina` va rifatta con contentInventory.browser.mjs --aggiorna (un tab nuovo si aggiunge a HANDLES)");
});

// --- lo strumento, su una web app in miniatura -----------------------------------------------

const MINI = {
  tab: {
    rag: {
      titolo: "Database vettoriale",
      passi: {
        chunk: {
          capitolo: "2. Indicizzazione",
          titolo: "Chunking: perché e come",
          testo: ["Un manuale di 300 pagine non si manda intero al modello a ogni domanda.", "Si divide in pezzi di 500 token."],
          analogie: ["È come tagliare un libro in schede."],
          formule: ["n = L / c"],
        },
        ricerca: { capitolo: "4. Ricerca", titolo: "La domanda diventa un vettore", testo: ["La domanda usa lo stesso modello dei chunk."] },
      },
      azioni: { indicizzazione: { titolo: "Dal PDF ai vettori" } },
      viste: { blocchi: { titolo: "Livello Blocchi" } },
      grafici: { "Lunghezza dei chunk": [] },
      cervello: { analogie: { cls: { titolo: "Indice ↔ ippocampo", testo: ["Una memoria veloce e una lenta."] } } },
      schede: { run: { corso: { snapshot: 11 } } },
      fonti: { "pannello Fonti": { "https://example.org/pgvector": ["pgvector, documentazione ufficiale"] } },
    },
  },
  glossario: { softmax: { termine: "Softmax", definizione: ["Trasforma i punteggi in probabilità."] } },
  "testi nel codice": { "tabs/rag/azione.js": ["Il PDF parte dal browser verso /api/documents.", "Ora i pezzi sono # e ognuno ha il suo vettore."] },
};
const PHOTO = signInventory(MINI);
const CHUNK = "rag · passi · chunk";

/** La miniatura dopo una modifica, come se l'avesse fatta una riprogettazione distratta. */
const changed = (edit) => {
  const copy = structuredClone(MINI);
  edit(copy);
  return copy;
};
/** Che cosa manca nella miniatura modificata: ["dove: che cosa è successo", …]. */
const lossesAfter = (edit) => compareInventories(PHOTO, changed(edit), []).problems.map((p) => `${p.where}: ${p.detail}`);

test("un passo, un'azione, una vista, un'analogia, un grafico, una fonte o un termine tolti si vedono", () => {
  const url = "https://example.org/pgvector";
  const losses = lossesAfter(({ tab: { rag }, glossario }) => {
    delete rag.passi.chunk;
    delete rag.azioni.indicizzazione;
    delete rag.viste.blocchi;
    delete rag.cervello.analogie.cls;
    delete rag.grafici["Lunghezza dei chunk"];
    rag.fonti["pannello Fonti"] = { [`${url}/altro`]: rag.fonti["pannello Fonti"][url] }; // stesso titolo, un altro indirizzo
    delete glossario.softmax;
  });
  const lost = [CHUNK, "rag · azioni · indicizzazione", "rag · viste · blocchi", "rag · grafici · Lunghezza dei chunk", "rag · cervello · analogie · cls", `rag · fonti · pannello Fonti · ${url}`, "glossario · softmax"];
  assert.deepEqual(losses.sort(), lost.map((where) => `${where}: voce sparita`).sort());
});

test("una frase tolta, accorciata o con un numero diverso si vede, con le sue prime parole", () => {
  const { problems } = compareInventories(PHOTO, changed(({ tab }) => (tab.rag.passi.chunk.testo = ["Un manuale di 300 pagine non si manda intero.", "Si divide in pezzi di 200 token."])), []);
  assert.deepEqual(problems.map((p) => p.where), [`${CHUNK} · testo`, `${CHUNK} · testo`]);
  assert.match(problems[0].lost, /^Un manuale di 300 pagine/);
  assert.equal(problems[1].lost, "Si divide in pezzi di 500 token.");
  assert.match(describeProblems(problems), /mancano: 2[\s\S]*rag · passi · chunk · testo[\s\S]*EXCEPTIONS/);
});

test("titoli, conteggi, formule e didascalie nel codice contano come i testi", () => {
  const losses = lossesAfter((now) => {
    const { chunk } = now.tab.rag.passi;
    chunk.titolo = "Come si taglia";
    chunk.formule = [];
    now.tab.rag.schede.run.corso.snapshot = 3;
    now["testi nel codice"]["tabs/rag/azione.js"].shift();
  });
  assert.deepEqual(losses.sort(), [`${CHUNK} · formule: persa o riscritta`, `${CHUNK} · titolo: ora è «Come si taglia»`, "rag · schede · run · corso · snapshot: erano 11, ora 3", "testi nel codice · tabs/rag/azione.js: non c'è più in nessun sorgente"].sort());
});

test("una frase spostata in un altro passo si segnala, dicendo dove è finita", () => {
  const losses = lossesAfter(({ tab: { rag } }) => rag.passi.ricerca.testo.push(...rag.passi.chunk.analogie.splice(0)));
  assert.deepEqual(losses, [`${CHUNK} · analogie: spostata in «rag · passi · ricerca · testo»`]);
});

test("aggiungere, allungare, riordinare, cambiare campo o file non è una perdita", () => {
  const losses = lossesAfter((now) => {
    const { passi } = now.tab.rag;
    passi.chunk.titolo = "Lezione: chunking, perché e come";
    passi.chunk.testo = ["Una spiegazione in più.", ...passi.chunk.testo.reverse(), ...passi.chunk.analogie]; // l'analogia entra nel testo
    delete passi.chunk.analogie;
    passi.nuovo = { titolo: "Un passo nuovo" };
    now.tab.nuovo = { titolo: "Un tab nuovo" };
    now["testi nel codice"] = { "tabs/rag/lezione.js": ["Il PDF parte dal browser verso /api/documents.", "Ora i pezzi sono 42 e ognuno ha il suo vettore."] };
  });
  assert.deepEqual(losses, []);
});

test("una riformulazione voluta si spiega in EXCEPTIONS; un'eccezione inutile o senza motivo si segnala", () => {
  const rewritten = changed(({ tab }) => (tab.rag.passi.chunk.testo[0] = "Riscritta con parole più semplici."));
  const check = (exception) => compareInventories(PHOTO, rewritten, [exception]);
  const good = { where: CHUNK, before: "Un manuale di 300 pagine", after: "Riscritta con parole", why: "più semplice da leggere" };
  assert.deepEqual(check(good), { problems: [], idle: [] });
  assert.deepEqual(check({ ...good, after: null }).idle, []);
  assert.match(check({ ...good, why: "" }).idle[0], /manca il perché/);
  assert.match(check({ ...good, after: "Un testo che non c'è" }).idle[0], /non si trova/);
  const elsewhere = check({ ...good, where: "rag · passi · ricerca" });
  assert.equal(elsewhere.problems.length, 1, "un'eccezione vale solo per la sua voce");
  assert.match(elsewhere.idle[0], /non serve più/);
  // le eccezioni sui testi letti nel browser le controlla contentInventory.browser.mjs: qui non contano
  assert.deepEqual(compareInventories(PHOTO, MINI, [{ ...good, where: `pagina · ${CHUNK}` }]), { problems: [], idle: [] });
});

// --- le parti --------------------------------------------------------------------------------

test("sentences: da HTML a frasi; i segnaposto diventano #, le abbreviazioni non dividono", () => {
  assert.deepEqual(sentences("<p>Ogni token ha <b>{{n_embd}}</b>\n   numeri. Poi si somma, es. con la posizione.</p><ul><li>Query: cosa cerco?</li><li>La Key</li></ul>"), ["Ogni token ha # numeri.", "Poi si somma, es. con la posizione.", "Query: cosa cerco?", "La Key"]);
  assert.deepEqual(sentences("1. Dati e tokenizzazione"), ["1. Dati e tokenizzazione"]);
  assert.deepEqual(sentences("a &lt; b &amp;&amp; <code>&lt;documento&gt;</code>"), ["a < b && <documento>"]);
  assert.deepEqual(sentences("Ok"), [], "una parola sola non è una frase");
});

test("chiavi: contano le parole, non maiuscole, punteggiatura ed etichette; looseKey ignora i numeri", () => {
  assert.equal(sentenceKey("<b>Analogia</b>: due «lancette»!"), sentenceKey("Due lancette"));
  assert.notEqual(sentenceKey("16 numeri per head"), sentenceKey("64 numeri per head"));
  assert.equal(looseKey("16 numeri per head"), looseKey("{{head_size}} numeri per head"));
  assert.notEqual(looseKey("512 × 512"), looseKey("64 × 64"), "se ci sono solo numeri, i numeri contano");
  const long = "Un manuale di 300 pagine non si manda intero al modello a ogni domanda: troppi token e più latenza.";
  assert.match(signature(long), /^Un manuale di 300 pagine non si… ·[\w-]{6}$/);
  assert.equal(sentenceKey(signature(long)), sentenceKey(long.toUpperCase()));
  assert.deepEqual(signInventory({ a: ["Frase corta."], n: 3 }), { a: ["Frase corta."], n: 3 });
});

test("scanSource: stringhe, template annidati, commenti ed espressioni regolari", () => {
  const source = scanSource("const a = `uno ${f(`due ${n}`, '}')} tre`; // \"no\"\nconst b = /[\"'/]+/g.test('quattro') ? 6 / 2 : \"ci\\u00f2\"; /* `no` */");
  assert.deepEqual(source.literals.map((l) => l.text), ["uno # tre", "due #", "}", "quattro", "ciò"]);
  assert.equal(source.mask.length, source.text.length);
  assert.ok(!/uno|due|quattro|no/.test(source.mask) && source.mask.includes("6 / 2"));
});

test("proseLiterals: le didascalie sì; selettori, errori interni, codice e formule no", () => {
  const source = scanSource(`x.caption = "Il pacchetto dei dati scorre sul binario.";
    throw new Error("la specifica non è un oggetto valido");
    const s = { "code": "class A con una riga di codice", tex: "y = a + b e poi c", className: "stage-toolbar mllm-toolbar open visible" };`);
  assert.deepEqual(proseLiterals(source), ["Il pacchetto dei dati scorre sul binario."]);
});

test("isAnalogy: riconosce i paragoni concreti, non i confronti tecnici", () => {
  for (const yes of ["Analogia: in biblioteca…", "È come un prisma che separa la luce.", "Pensa a un'autostrada a 4 corsie.", "Come in una scuola di cucina: prima si copiano le ricette."]) assert.ok(isAnalogy(yes), yes);
  for (const no of ["Qui la normalizzazione è prima, come nei GPT moderni.", "Il decoder è un transformer causale, come il GPT."]) assert.ok(!isAnalogy(no), no);
});
