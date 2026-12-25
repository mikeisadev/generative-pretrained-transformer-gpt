# Come si prendono le misure

Indice: [scena](#costo-della-scena) · [perdite](#perdite) · [avvio](#avvio) · [contrasto](#contrasto) · [controllo automatico](#controllo-automatico-di-accessibilità) ·
[confronti](#confronti-onesti)

Server, browser e apertura della pagina: copione della skill `revisione-da-studente`. I frammenti di questa pagina sono stati provati in questo ambiente, tranne quello
di axe-core, che è segnato.

## Costo della scena

```js
const costo = await page.evaluate(() => {
  const host = window.__ragTab.ui.host;                       // l'oggetto del tab; per un livello aperto: ui.reps.stack.host
  const { renderer, scene, camera, updaters } = host;
  const giri = 40, js = [];
  for (let i = 0; i < giri; i++) {
    const t = performance.now();
    for (const aggiorna of updaters) aggiorna(0.016, i * 0.016);
    renderer.render(scene, camera);
    js.push(performance.now() - t);
  }
  js.sort((a, b) => a - b);
  const { render, memory, programs } = renderer.info;         // subito dopo render(): poi si azzera
  return { chiamate: render.calls, triangoli: render.triangles, geometrie: memory.geometries, texture: memory.textures, programmi: programs.length, msJsMediana: js[giri / 2] };
});
```

`msJsMediana` è il tempo di JavaScript (aggiornamenti e preparazione dei comandi), non il tempo della GPU. Fai la misura a riposo e durante l'animazione più
pesante, con la vista che lo studente usa davvero.

## Perdite

Conta, apri e chiudi dieci volte, riconta. Il numero deve tornare identico.

```js
const conta = () => page.evaluate(() => { const m = window.__ragTab.ui.host.renderer.info.memory; return [m.geometries, m.textures, document.querySelectorAll("canvas").length]; });
const prima = await conta();
for (let i = 0; i < 10; i++) {
  await page.evaluate(() => window.__app.goto("rag", { kind: "view", id: "rete" }));   await page.waitForTimeout(700);
  await page.evaluate(() => window.__app.goto("rag", { kind: "view", id: "detail" })); await page.waitForTimeout(500);
}
const dopo = await conta();
```

## Avvio

```js
let richieste = 0, byte = 0;
page.on("response", (r) => { richieste++; byte += Number(r.headers()["content-length"] ?? 0); });
```

Prima di `goto`, con la pagina nuova. Il 24 dicembre 2026 aprire il tab RAG costava 89 richieste e 2,3 MB non compressi. Un tab nuovo non deve aumentare l'avvio
degli altri: i suoi file si caricano solo quando si apre.

## Contrasto

```js
const luce = (hex) => { const v = hex.slice(1).match(/../g).map((h) => parseInt(h, 16) / 255).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; };
const contrasto = (a, b) => { const [x, y] = [luce(a), luce(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
```

Controllo dello strumento: bianco su nero dà 21. Con lo sfondo semitrasparente si calcola il colore composto, non quello dichiarato. Il testo sopra la scena si
misura contro il punto più chiaro che può passargli sotto.

## Controllo automatico di accessibilità

`axe-core` (pacchetto npm, licenza MPL-2.0, letta la 4.14.1: nessuno script di installazione) è codice di terzi: versione fissata, in una cartella di lavoro e **non** nel
repository, eseguito solo dentro la pagina di prova. Frammento scritto leggendo il pacchetto, **non ancora provato**:

```js
await page.addScriptTag({ path: `${cartella}/axe-core/axe.min.js` });
const esito = await page.evaluate(() => axe.run({ runOnly: ["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"] }));
console.log(esito.violations.map((v) => [v.id, v.impact, v.nodes.length]));
```

Si lancia in ogni stato importante (menu aperto, scheda della lezione, ricerca, esito di una domanda), non solo all'apertura. Il canvas per axe è un rettangolo: di
ciò che c'è dentro si occupa [scena-accessibile.md](scena-accessibile.md).

## Confronti onesti

- Stessa pagina, stessa vista, stessa dimensione, stesso momento dell'animazione; almeno cinque prove, si riporta la mediana.
- Sulla macchina girano altri agenti: se due prove uguali differiscono più del 20%, il confronto non vale ancora. Il tempo d'orologio si gonfia; i millisecondi di
  **CPU** dei processi del browser (campi 14 e 15 di `/proc/<pid>/stat`, in centesimi di secondo) reggono molto meglio.
- Una modifica per volta: se ne cambi tre, non saprai quale ha funzionato.
