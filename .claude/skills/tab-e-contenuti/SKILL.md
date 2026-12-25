---
name: tab-e-contenuti
description: Contratto dei tab della web app e garanzia che nessun contenuto vada perso. Usala quando si aggiunge un nuovo tab o una cartella in webapp/js/tabs, quando si toccano il registro TABS di app.js, la ricerca, un link diretto che non si apre più o il glossario, e ogni volta che si spostano, accorpano, rinominano o riscrivono passi, azioni, viste, pannelli o testi che esistono già, anche se la richiesta dice solo "riordina", "riprogetta", "sistema questo tab" o "porta i passi nella modalità Lezione". Non spiega come si scrive una tappa (tappa-di-lezione) né come si costruisce la scena (scena-3d-didattica).
---

# Tab e contenuti

Riprogettare un tab è un trasloco: le stanze cambiano, gli oggetti arrivano tutti. L'utente l'ha chiesto per
iscritto ("senza troncare il contenuto presente") e un test lo controlla frase per frase.

## Leggere il contratto a sezioni

`webapp/ARCHITECTURE.md` pesa 250 KB, oltre 60.000 token: letto intero riempie il contesto e toglie spazio al lavoro.

```bash
grep -n '^##' webapp/ARCHITECTURE.md            # l'indice, con i numeri di riga
sed -n '<da>,<a>p' webapp/ARCHITECTURE.md       # solo la sezione che serve
```

Servono quasi sempre: "Contratto di un tab", "Ricerca globale, link diretti e glossario", "Layout condiviso"
(la tabella "Chi sta dove"). Le due modalità hanno il loro contratto, corto: `webapp/docs/contratti.md`, con "Adattatore del tab" per collegarle.
**Chi può toccare che cosa** è nella tabella di `webapp/docs/progetto.md`, "Chi fa che cosa": un cambiamento fuori dalla tua riga si scrive nel resoconto,
non si fa.

## Se riorganizzi contenuti che esistono

Il contenuto non è solo il Percorso: contano le didascalie dei passi animati (circa 11.000 parole che non stanno altrove), le scritte dipinte nella
scena, i suggerimenti `title` (con il tocco non compaiono mai), le schede di Rete e Cervello, il glossario, le fonti.

1. **Fotografia.** `node webapp/tests/contentInventory.mjs --verifica` deve passare prima che tu tocchi qualcosa. Se è
   già rosso fermati e dillo: altrimenti non saprai distinguere le tue perdite da quelle di prima.
2. **La Lezione si aggiunge, non sostituisce.** I passi di oggi restano in Esplora e in Approfondisci con il loro testo; le battute sono testo nuovo, e il
   campo `covers` di ogni tappa dice quali passi, viste e azioni racconta.
3. **Se sposti, sposta le frasi: non riscriverle.** Il test le confronta dentro lo stesso passo, azione o vista; maiuscole,
   punteggiatura, tag HTML e ordine non contano. Se un modulo cambia posto o forma, aggiorna la sua scheda in `TAB_CARDS`: la fotografia resta quella.
4. **Riscontro.** Rilancia `--verifica`. Per ogni perdita: rimetti la frase, oppure dichiarala in `EXCEPTIONS` con
   `where`, `before`, `after` e un `why` che l'utente firmerebbe.
5. **Nella pagina vera.** Un testo può restare nel modulo e non comparire più in nessun pannello:
   `node webapp/tests/contentInventory.browser.mjs <url> --verifica` (3-6 minuti, `--tab=rag` per uno solo).

Finito quando entrambi i comandi passano e `EXCEPTIONS` contiene solo riformulazioni volute.
`--aggiorna --forza` cancella la prova invece di risolvere la perdita: serve solo se l'utente ha chiesto lui di
togliere quel contenuto.

## Gli id sono indirizzi pubblici

Gli id di passi, azioni e viste stanno nei link diretti (`#rag/go=step:hnsw.why`), nella ricerca, nel glossario e nei
progressi salvati nel browser dello studente. Tieni gli id. Se una vista sparisce come schermata, il suo vecchio link
deve aprire il posto nuovo: lo decide `goto` del tab.

## Se aggiungi un tab

Prima di spiegare un concetto cerca chi lo spiega già (`grep` in `content.js` e nel glossario). Attention, embedding, MoE, KV cache e RAG hanno già il loro
passo, a volte due: qui si scrive **che cosa cambia** e si mette un ponte (`#modern-llm/go=step:inf.kv`), non una terza spiegazione.

Ordine che evita di rifare il lavoro: contenuti (`content.js`) → ricerca (`search.js`) → contratto (`index.js`, voce in
`TABS`, foglio di stile) → quadri, provati da soli → lezione → Rete neurale e Cervello → test e documentazione. Ogni punto di contatto,
con il test che si accorge se manca, è in [references/punti-di-contatto.md](references/punti-di-contatto.md): leggilo
prima di creare la cartella e copia la lista nel tuo piano.

## Trappole

- `topic.js`, `search.js`, `content.js`, `lesson/`, `network.js`, `brain.js` sono **soli dati**: Mappa, ricerca e test li caricano anche se il tab non è mai
  stato aperto. Un `import` di three.js lì dentro rallenta l'avvio di tutti e rompe i test in Node.
- Un tab non importa i moduli di un altro (`structure.test.mjs`). Ciò che serve a due tab va in `js/shared/<tema>/`;
  ciò che serve a tutti va in `js/core/`.
- **I test leggono anche il testo degli `index.js`**: i `*-reps.test.mjs` vogliono `installRepresentations` prima del pannello Fonti e un `goto` che comincia
  da `reps.goto`. Chi cambia un `index.js` aggiorna il suo test nello stesso lavoro.
- **Con Rete neurale o Cervello aperti** ogni altro figlio di `.tab` e `.tab-stage` diventa invisibile (`webapp/css/reps.css`). Un elemento che deve restare
  (la scheda della lezione) vive fuori da `.tab`, in `#lesson-root`.
- Un evento mandato a un tab mai aperto va perso: prima `await app.open(id)`, poi `app.bus.dispatchEvent(…)`.
- Un tab senza `search.js` funziona, ma il 404 in console fa fallire `screenshot.mjs`.
- Il testo dello studente o di un file caricato entra nella pagina con `el(...)` o `textContent`. `innerHTML` è solo per i
  nostri testi; se proprio serve mescolarli, `escapeHtml`.
- `deactivate()` deve fermare la scena (`ui.host.stop()`), altrimenti il tab nascosto continua a disegnare.

## Controlli

```bash
node webapp/tests/contentInventory.mjs --verifica
node --test webapp/tests/structure.test.mjs webapp/tests/search.test.mjs webapp/tests/topics.test.mjs
node --test webapp/tests/*.test.mjs             # tutta la suite: circa 30 s, lanciala sempre prima di chiudere
```

Poi una revisione nel browser con la skill `revisione-da-studente`.
