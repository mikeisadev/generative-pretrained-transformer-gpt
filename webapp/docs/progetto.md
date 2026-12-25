# Le due modalità di studio: progetto

Questo documento dice **che cosa** costruiamo e **perché**. Le API stanno in [`contratti.md`](contratti.md), l'aspetto in
[`sistema-visivo.md`](sistema-visivo.md), le ricerche con le fonti in [`ricerca/`](ricerca/). `ARCHITECTURE.md` resta il contratto del nucleo.

## 1. Il problema

L'app contiene tantissimo (141 passi, 52 azioni animate, 146 viste, 119 frammenti di codice) ma si presenta come un pannello tecnico:

| Oggi | Misura |
|---|---|
| Comandi visibili all'apertura del Transformer | 54 |
| Finestra lasciata alla scena (1600×900) | 44% |
| Didascalie che cambiano prima che si riescano a leggere | 472 su 504 |
| Corpo mediano delle scritte nella scena | 10,7 px (3,8 all'apertura) |
| Pulsanti «avanti» | nessuno |
| Domande per capire se hai capito | nessuna |

È come un museo bellissimo senza ingresso, senza percorso e con tutte le luci accese insieme.

## 2. L'idea

**Una sola scena, due modi di viverla.** Si passa da uno all'altro con un clic, restando nello stesso punto.

| | **Lezione** (predefinita) | **Esplora** |
|---|---|---|
| Analogia | la visita con la guida | il museo con la mappa in mano |
| Chi comanda | la lezione propone, tu vai avanti quando vuoi | tu |
| Che cosa si vede | la scena a tutta finestra, un'idea per volta | la scena, un indice, un pannello per volta |
| Comandi visibili | al massimo 10, di cui 5 principali | al massimo 30 |
| Contenuti | gli stessi, in ordine | gli stessi, tutti a portata di mano |

Attorno ci sono due aiuti:

- **Mappa**: la pagina d'ingresso. A sinistra l'elenco degli otto argomenti (percorso principale numerato, tre rami), quanto durano, dove sei arrivato, «Comincia» o «Riprendi». Attorno, il teatro anatomico in 3D: sulle gradinate otto
  **reperti**, uno per argomento, al buio; la luce va su quello che stai guardando. «Quanto tempo hai?» sceglie un percorso: Tutto, Essenziale, Costruttore di app, Creativo, Una sera.
- **Leggi**: la stessa lezione come testo, generata dagli stessi dati. Serve a chi non può vedere la scena, a chi vuole ripassare in fretta, a chi stampa.

**Niente va perso.** Tutto ciò che c'è oggi resta raggiungibile in Esplora e in «Approfondisci». Lo garantisce il test
`tests/content-inventory.test.mjs`, che confronta i testi con quelli di partenza.

## 3. Il filo dell'app: la lettera «o»

Il GPT del corso legge `ROMEO:⏎But, soft! what light thr` (32 caratteri) e deve scrivere la lettera dopo. Tutta l'app guarda **quello stesso
istante**, a scale sempre più piccole: testo → modello → numeri → modello industriale → macchina → silicio. I numeri del filo stanno in un solo
modulo, `js/shared/thread.js`, e un test li ricalcola dai pesi veri.

| Fatto | Valore |
|---|---|
| Previsione | e 44,8% · **o 21,4%** · i 12,4% · u 11,5% · a 6,6% |
| Loss dell'esempio | 1,541; dopo un passo di training con lr 0,001: 1,421 |
| Il peso seguito | n. 208.959, riga «o», colonna 63 di `lm_head`: −0,191824, byte 835.836-835.839 del file |
| Il conto seguito | −0,191824 × −4,203120 = 0,806258; in BF16 134 × 196 = 26.264 |
| Moltiplicazioni per scrivere una lettera (con KV cache) | 217.152 |

Ordine consigliato: Transformer 1-8 → Laboratorio → LLM moderni 1-7 → Inferenza → LLM moderni 8-9 → Oltre il transformer. RAG, Immagini e Audio
sono rami che si possono aprire quando si vuole.

## 4. La Lezione

### 4.1 Come è fatta

`argomento → capitoli → tappe → battute`. Una **tappa** ha una sola idea e dura 1,5-3 minuti; una **battuta** è una frase di 12-45 parole (ideale 28) con un solo
cambiamento nella scena.

- «Avanti» è sempre attivo. Una pressione = una battuta, sempre: se un'animazione è in corso si completa e si va avanti.
- Il testo non cambia mai da solo. L'animazione parte, si ferma e lascia una traccia; «Rivedi» la ripete.
- Una cosa accesa per volta: il resto della scena scende al 55% del suo colore (mai sotto il 45%), così si riconosce ancora dove si è.
- Le etichette sono in HTML, a corpo fisso, al massimo 4, con le lettere a, b, c richiamate nel testo.
- Le domande sono **previsioni** (prima del momento chiave) e **verifiche** (su un caso nuovo): tre opzioni, ognuna con la sua spiegazione. Niente punti,
  niente serie, niente tempo. Non bloccano mai «Avanti».
- Ogni analogia dice che cosa regge e **dove si rompe**.
- Ogni battuta porta un bollino di onestà: dato vero, misurato, dichiarato, calcolo nostro, stima, dedotto, simulazione, schema.
- L'avanzamento distingue «vista» da «capita» (verifica giusta).

### 4.2 Che cosa si vede

```
┌────────────────────────────────────────────────────────────────────────────┐ 56 px, trasparente
│ Anatomia dell'AI generativa   ≡ Transformer · 4 di 9 L'attention ▾   Lezione|Esplora  ⌕ │
│                                                                            │
│                      scena 3D a tutta finestra                             │
│                 a Query ────•           •──── d Punteggi                   │
│                                                                            │
│ Query, Key, Value                                                          │
│ Ogni token produce tre vettori: che cosa cerco (a)…          3.072         │
│ ◁  ● ● ○ ○  2 di 4  [Avanti →]  Approfondisci  …             pesi in una head │
└────────────────────────────────────────────────────────────────────────────┘
```

- In basso a sinistra titolo (40-48 px), battuta (20-21 px, 55-70 caratteri per riga), comandi. Dietro il testo una sfumatura, non un riquadro.
- In basso a destra il **margine**: numero chiave, analogia oppure il comando da toccare (un cursore, una scelta). Mai più di due cose.
- «Approfondisci» apre un cassetto a destra (480 px): testo completo di oggi, formula, codice, grafico, «come rete neurale», «nel cervello», fonti.
- Le domande usano la fascia in basso: tre colonne con le opzioni, spiegazione a destra.
- «…» raccoglie: Leggi questa tappa, Ascolta, Copia il link, Rivedi, Tasti.
- **Telefono**: scena sopra, foglio sotto con tre altezze (circa 20%, 40%, 85%). Bersagli da 44 px, `viewport-fit=cover`, margini di sicurezza, `dvh`.

### 4.3 Tasti

`→` o Spazio avanti · `←` indietro · `R` rivedi · `A` approfondisci · `E` esplora da qui · `M` mappa · `1` `2` `3` opzioni · `C` centra · `/` cerca · `?` tasti.

## 5. Esplora

- **Sinistra, 280 px**: indice con una sezione per volta (Percorso, Viste, Esperimenti, Azioni e le sezioni proprie del tab).
- **Destra, 400 px**: un pannello per volta (Codice, Grafici, Scheda, Cervello, Fonti). Chiuso finché lo studente non lo chiede.
- **Basso, una riga**: rappresentazioni (Architettura, Rete neurale, Cervello), livelli di zoom, strumenti (Grafici, Codice, Numeri), navigazione.
- **Sopra**: gli otto argomenti in fila da 1200 px in su, altrimenti nel menu.
- «Esperimenti» elenca i **quadri**, cioè le nuove scene interattive, che così si usano anche fuori dalla lezione.
- Se si arriva dalla Lezione, una striscia dice «Sei uscito a 4.2 · Torna alla lezione».

## 6. Le scale: «sei qui»

Una minimappa di sei livelli (testo, modello, numeri, modello industriale, macchina, silicio) si accende all'inizio e alla fine di ogni capitolo.
Nel tab Inferenza diventa l'**ascensore delle scale**: dal server (0,8 m) alla pinna di un transistor (6 nm), una fermata ogni 1-2 potenze di dieci.

## 7. Soglie da rispettare

| Misura | Prima | Lezione | Esplora |
|---|---|---|---|
| Comandi visibili a 1600×900 | 49 (mediana) | ≤ 10 | ≤ 30 |
| Finestra lasciata alla scena | 44% | ≥ 75% | ≥ 60% |
| Scritte importanti nella scena | mediana 10,7 px | ≥ 13 px | ≥ 11 px oppure nascoste |
| Testo di studio | 14 px | 20-21 px (telefono 17-18) | 15-17 px |
| Bersagli | 115 sotto 24 px | 44 px | ≥ 24 px (telefono 44) |
| Contrasto | fino a 1,2:1 | ≥ 4,5:1 | ≥ 4,5:1 |
| Risposta a un comando | – | ≤ 100 ms | ≤ 100 ms |
| Corpi del testo, raggi, ombre | 18, 21, 22 | 6, 4, 3 | gli stessi |

Altri numeri: voli tra 0,6 e 2,4 s secondo la distanza; 3 s per ogni potenza di dieci nell'ascensore, con sosta; al massimo 4 oggetti in moto; con «riduci
movimento» niente voli, dissolvenza di 200 ms; animazione di una battuta 3-10 s; niente contenuto che lampeggia.

## 8. I due argomenti nuovi

- **Oltre il transformer** (`future`): cinque limiti del Transformer e i dieci tentativi più seri per superarli, con mini-modelli **veri** addestrati da noi, e
  **Jev** visto neurone per neurone. L'architettura interna di Jev non è pubblica: mostriamo le due famiglie possibili, dicendo che cosa è dichiarato,
  misurato, dedotto o riprodotto.
- **Inferenza dalla A alla Z** (`inference`): una macchina vera, Cisco UCS C885A M8 (2 EPYC 9575F, 24 × 128 GB di DDR5, 8 GPU H200), dalla presa di corrente al
  transistor, seguendo una richiesta e poi una sola moltiplicazione. Memoria unificata in un capitolo a parte.

## 9. Chi fa che cosa

Ogni agente modifica **solo** i file della propria riga. Chi ha bisogno di un cambiamento altrove lo scrive nel proprio resoconto.

| Blocco | File |
|---|---|
| A Aspetto | `css/tokens.css`, `css/core.css` e la sua divisione, `vendor/fonts/`, `js/core/{theme,icons,fonts,visuals,diagram}.js`, `tests/theme.test.mjs`, i `<link>` di `index.html` |
| B1 Palcoscenico | `js/core/{sceneHost,director,layout,navigation,navMath,viewport,quality}.js`, `js/core/stage/`, `css/callouts.css`, `tests/{stage,navigation,viewport,quality}*` |
| B2 Quadri | `js/core/quadro/`, `css/quadro.css`, `docs/kit-dei-quadri.md`, `tests/quadro*`, il quadro campione `js/tabs/transformer/quadri/query-key-value.js` |
| C Lezioni, dati e motore | `js/core/mode.js`, `js/core/lesson/*.js`, `js/core/search.js`, `js/core/ui/player.js`, `js/shared/thread.js`, `tests/lesson*` |
| D1 Guscio | `index.html`, `js/app.js`, `js/core/shell/` (tranne `map/` e `paths.js`), `js/core/ui/{palette,share}.js`, `css/{shell,palette}.css`, `tests/shell*` |
| D2 Mappa | `js/core/shell/map/`, `js/core/shell/paths.js`, `css/map.css`, `tests/{map,paths}*` |
| E1 Scheda della lezione | `js/core/lesson/ui/` (tranne i file di E2), `css/lesson.css`, `tests/lesson-ui*` |
| E2 Approfondisci, Leggi, voce | `js/core/lesson/ui/{deep,more,reader,narration,keysHelp}.js`, `css/{deep,read}.css`, `tests/{deep,reader,narration}*` |
| F1 Indice e colonna destra | `js/core/layout.js`, `js/core/ui/{sidebar,menu,dock,codePanel,charts}.js`, `css/{sidebar,dock,code,charts}.css` |
| F2 Barra in basso, player, Esperimenti | `js/core/ui/{toolbar,repSwitch,navPad,player}.js`, `js/core/{lod,representations}.js`, `js/core/quadro/{explore,tab}.js`, `css/{toolbar,nav,player,reps}.css` |
| Un argomento | `js/tabs/<id>/`, `css/tabs/<id>*.css`, `tests/<id>*.test.mjs`, `data/<id>/` |

Ordine: A, B1, B2, C insieme → D, E, F insieme (e intanto i quadri dei tab nuovi, provati nella pagina `tests/quadro-demo.html`) → una prova completa su due capitoli del
Transformer, con revisione → tutti gli argomenti → verifica finale.

## 10. Finito vuol dire

1. I test in Node passano; l'inventario dei contenuti passa.
2. Ogni battuta di ogni lezione è stata aperta nel browser senza errori, con etichette leggibili e soggetto non coperto (`tests/lessonRunner.browser.mjs`).
3. Le soglie del §7 sono misurate, non dichiarate.
4. Ogni numero nuovo ha una fonte o un conto; ciò che non è pubblico è detto.
5. Tutto si usa anche da tastiera, da telefono e con «riduci movimento».
6. Chi cambia un contratto, un percorso o il titolo di una sezione aggiorna nello stesso lavoro la skill che li cita (`.claude/skills/`, controllate da `tests/test_skills.py`).
