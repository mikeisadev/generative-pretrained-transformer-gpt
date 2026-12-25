---
name: scena-3d-didattica
description: Progetto e costruzione delle scene 3D della web app (three.js r170), cioè quadri, animazioni e voli di camera che spiegano un meccanismo. Usala quando si deve far vedere, animare, smontare pezzo per pezzo, tagliare o ingrandire qualcosa (scheda madre, GPU, neuroni, matrici, zoom fino al transistor), quando si scrive un file in js/tabs/*/quadri o si toccano moduli che importano three o usano SceneHost, CameraDirector, LODController, ActionPlayer, e quando una scena è confusa, piatta, vuota, fuori scala, solo decorativa o un oggetto non risponde al clic. Non copre i testi (tappa-di-lezione), i pannelli attorno alla scena (sistema-visivo) né l'ottimizzazione a fondo (prestazioni-e-accessibilita).
---

# Scena 3D didattica

Una scena è un'affermazione che si può guardare. Se non sai scrivere l'affermazione, uscirà una decorazione.

Ogni scena nuova è un **quadro**, e si usa sia in Lezione sia in Esplora. L'API è congelata in `webapp/docs/contratti.md`, "Palcoscenico" e
"Quadri": leggile prima di scrivere codice. Qui c'è come si arriva a una scena che spiega.

## 1. La scheda, prima del codice

Compila [references/scheda-scena.md](references/scheda-scena.md) e mettila in testa al modulo del quadro. Le tre domande
che contano di più:

- **Che cosa capisce chi guarda, in una frase?** E quale oggetto porta quel significato?
- **Che cosa cambia e che cosa resta fermo?** Il fermo è il riferimento: senza, il movimento non si legge.
- **Perché in 3D?** Forma, posizione, scala o percorso. Per confrontare valori basta una vista piatta.

## 2. Lo stato prima del disegno

Il calcolo sta in un modulo puro, senza three.js; il quadro lo legge e basta. Così il meccanismo si prova in Node, "indietro" funziona e il
testo non può contraddire l'immagine.

```js
// js/tabs/inference/kvCache.js: puro, con il suo test in Node
export function kvState({ tokens, cache }) { /* → { coppie, daCalcolare, byte } */ }

// js/tabs/inference/quadri/cache-kv.js
set(state, { animate, motion }) {
  const s = kvState(state);            // stesso stato, stessa immagine, in qualunque ordine si arrivi
  /* posizioni, colori e opacità si ricavano solo da s; il movimento passa da motion */
},
describe: (state) => `${kvState(state).coppie} coppie in memoria, ${kvState(state).daCalcolare} da calcolare.`,
```

`set` riceve **tutto** lo stato, non la differenza dal precedente: solo così una lezione può aprirsi alla battuta 3 senza passare dalle altre due.
Lo stesso vale per un'azione del player: `enter()` riporta l'inizio del passo, `update(p)` disegna solo da `p`, `onStop()` rimette la scena a riposo.

## 3. I pezzi che esistono già

| Serve | Usa |
|---|---|
| targhe, tessere, matrici, barre, tubi, frecce, contatori | `ctx.kit` |
| transizioni che si possono completare di colpo | `ctx.motion` |
| etichette con linea di richiamo, attenuare il contesto | `ui.callouts`, `host.spotlight` |
| inquadrare qualcosa | un'ancora con la sua vista; nei tab di oggi `ui.director.focus(oggetto, …)` |
| livelli vicino, medio, lontano dei tab di oggi | `LODController` (`webapp/js/core/lod.js`) |
| matrici con i numeri veri | `NumericMatrix` (`webapp/js/core/matrixNumbers.js`) |
| una rete di neuroni | solo dati: `networkSpec` in `js/tabs/<id>/network.js` |
| colori dei dati, materiali, accento | `ctx.theme` (`weights`, `attention`, `materials`, `accentOf`); le tabelle di 256 colori in `webapp/js/core/visuals.js` |

Un renderer in più, un ciclo `requestAnimationFrame` proprio o una seconda versione di questi pezzi sono quasi sempre il segno che manca una
lettura della sezione giusta di `contratti.md` o di `webapp/ARCHITECTURE.md`.

## 4. Comporre

- **Gli oggetti del corso hanno sempre la stessa forma**: tessera = token, lastra = matrice, barra = probabilità, tubo = percorso dei dati, sfera = neurone
  (`webapp/docs/sistema-visivo.md`, "La scena"). Una forma nuova per una cosa già vista fa ricominciare da capo chi studia.
- **Un protagonista per volta.** È la cosa più luminosa e riempie l'inquadratura; il contesto resta riconoscibile. A riposo la scena è ferma.
- **Si accende con la luce, un contorno o un alone, mai riempiendo il blocco**: oggi, in LLM moderni, il blocco acceso prende il colore del suo
  testo e il contrasto scende a 1,2:1, proprio dove si sta guardando.
- **Le parole stanno fuori dalla scena.** Le scritte dipinte sugli oggetti si rimpiccioliscono con la camera: all'apertura del Transformer la metà è
  sotto i 4 px. Nella scena restano i nomi grandi e i numeri delle matrici viste da vicino.
- **Due-quattro viste con un nome**, più una finale ferma e quasi piatta dove i numeri si leggono.
- **Alla fine resta la traccia**: stato finale, stato di prima in trasparenza, percorso numerato.
- **Smontare**: i pezzi escono lungo l'asse di montaggio, prima i coperchi, il cuore resta al suo posto.
- **Cambiare scala**: un gradino per volta, con una cornice che annuncia il bersaglio e il righello sempre visibile.
  Prima di uno zoom dal server al silicio leggi [references/zoom-ed-esplosi.md](references/zoom-ed-esplosi.md).

## 5. Trappole

- **La versione è la r170, solo nucleo più `OrbitControls`.** `Timer`, `GPUTimer`, `WebGPURenderer`, `EffectComposer` non ci
  sono; molti esempi in rete e molte skill valgono per r180 e oltre. Un modulo in più si copia dallo stesso pacchetto
  0.170.0 in `webapp/vendor/three/addons/`: niente CDN, la web app funziona senza rete.
- **`InstancedMesh`: dopo aver spostato le istanze chiama `computeBoundingSphere()`.** Senza, il clic e il taglio fuori campo usano
  le posizioni vecchie: provato, un'istanza spostata non risponde più al puntatore.
- **Precisione.** A mezzo metro dall'origine un float32 avanza a salti di 60 nm: due transistor a 48 nm coincidono. Ogni scala
  vive in un quadro o in un gruppo suo, con unità sue.
- **Il tone mapping falsa i dati**: con ACES cambia dall'83 al 95% dei pixel accesi e la heatmap non corrisponde più alla legenda. Solo nel palco
  `hardware`, solo `NeutralToneMapping`, e `toneMapped: false` su tutto ciò che porta un valore. Texture di dati con `colorSpace = SRGBColorSpace`.
- **Un metallo senza niente da riflettere è nero.** Ambiente e ombre li mette il palco, ma sulle macchine senza GPU li toglie: prova la scena anche con
  `quality=low`, e dai ai metalli un colore di base che regga da solo.
- **Pezzi ripetuti**: `InstancedMesh` fino a circa 20.000, oltre si disegnano nello shader su un piano (294.912 core: 66 ms di CPU a fotogramma contro 2.494,
  con il rendering software, che è il caso peggiore).
- **Materiali propri per ogni livello LOD**, altrimenti la dissolvenza di uno spegne l'altro; per animare l'opacità usa `setBaseOpacity`.
- **`dt` si ferma a 0,05 s.** Con fotogrammi lenti le animazioni rallentano, i voli no: non legare un testo al tempo trascorso.
- **Un volo chiesto mentre è aperta la Rete neurale o il Cervello viene scartato in silenzio**: prima `ui.reps.show("main")` e
  `ui.director.noteUserIntent()`.
- **Dopo ogni `await` controlla se servi ancora** (`ctx.isStale()` nelle azioni): lo studente può essere già andato avanti.
- **Chi crea distrugge**: ciò che sta sotto `root` lo libera il palco, il resto è tuo (`dispose`). `scene.remove` non basta.
- Negli screenshot di questo ambiente non c'è antialias (rendering software): i bordi seghettati non sono un difetto.

## 6. Finita quando

- [ ] il test in Node dello stato passa, comprese le condizioni al bordo (0, massimo, un solo elemento)
- [ ] `set(state, { animate: false })` in ordine sparso dà sempre la stessa immagine di quando ci si arriva animando
- [ ] hai **aperto e descritto** gli screenshot di inizio, metà, fine, di ogni vista e del telefono, dalla pagina di prova dei quadri (`webapp/tests/quadro-demo.html`)
- [ ] chi non l'ha costruita nomina i pezzi principali senza etichette e dice che cosa è successo
- [ ] con "riduci movimento" la storia si capisce lo stesso, e `describe(state)` la racconta a chi non la vede
- [ ] il bollino di verità è quello giusto e la console è pulita
