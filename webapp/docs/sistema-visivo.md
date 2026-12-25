# Sistema visivo: il teatro anatomico

L'app si chiama «Anatomia dell'AI generativa». L'immagine guida è il **teatro anatomico**: gradinate concentriche al buio, un tavolo al centro, una luce sola su ciò che si sta
studiando. Da qui vengono le tre regole che valgono più delle altre:

1. **Una luce sola.** In ogni schermata una cosa è illuminata, il resto è penombra. Se tutto brilla, non si guarda niente.
2. **La scena è il palco, il testo sta in platea.** Niente riquadri sopra la scena: il testo poggia su una sfumatura.
3. **I colori dicono sempre la stessa cosa**, in ogni argomento.

Le decisioni nascono da tre direzioni disegnate e confrontate con lo stesso soggetto; da «Carta e lavagna» abbiamo preso le lettere che legano testo e scena, le domande e i pannelli
leggibili. Prove e misure in [`ricerca/design-visivo.md`](ricerca/design-visivo.md).

## 1. Colori di superficie

Un solo tema scuro per l'app e per le scene; la «carta» chiara serve solo a **Leggi** (`[data-theme="paper"]`) e alla stampa. Nel CSS si usano sempre i nomi della prima colonna.

| Token | Scuro (OKLCH) | Carta (OKLCH) | Uso |
|---|---|---|---|
| `--surface-0` | 0.165 0.012 48 | 0.925 0.004 255 | pagina e fondo della scena |
| `--surface-1` | 0.205 0.015 48 | 0.968 0.003 255 | pannelli, menu, foglio del telefono |
| `--surface-2` | 0.265 0.020 48 | 0.895 0.006 255 | comandi a riposo, riga sotto il mouse |
| `--surface-well` | 0.140 0.010 48 | 0.945 0.004 255 | codice, grafici, tabelle |
| `--line` | 0.320 0.022 48 | 0.830 0.007 255 | separatori |
| `--line-strong` | 0.545 0.028 50 | 0.570 0.012 255 | bordo dei campi, almeno 3:1 |
| `--text-1` | 0.940 0.014 82 | 0.225 0.018 45 | titoli e testo di studio |
| `--text-2` | 0.835 0.018 75 | 0.375 0.020 45 | testo secondario |
| `--text-3` | 0.765 0.022 70 | 0.465 0.020 45 | note e unità, mai sotto 14 px |
| `--accent` | 0.79 0.115 *h* | 0.45 0.092 *h* | l'argomento: comando principale, fili, lettere |
| `--on-accent` | 0.140 0.010 48 | bianco | testo sull'accento |
| `--accent-wash` | accento al 16% su `--surface-1` | 11% | selezione |
| `--good` `--warn` `--bad` | 0.86 0.17 150 · 0.88 0.16 92 · 0.71 0.17 26 | 0.50 0.14 148 · 0.50 0.104 72 · 0.40 0.155 28 | solo stati, sempre con un'icona o una parola |

Tinta *h* di ogni argomento: `transformer` 22 · `lab` 90 · `rag` 286 · `diffusion` 333 · `audio` 310 · `modern-llm` 357 · `future` 121 · `inference` 152.
L'accento si sceglie con `[data-tab]` su `<html>`: cambia argomento, cambia la luce.

**Un accento non somiglia mai a un dato.** L'accento sta sempre sullo schermo insieme ai pesi e alle attention, mentre due accenti insieme non si vedono quasi mai (solo nella Mappa,
dove ognuno ha il nome accanto). Un filo azzurro sopra i pesi si leggerebbe «negativo», una lettera verde acqua «attention alta». Perciò conta prima di tutto la distanza dai colori dei
dati, e per questo gli argomenti stanno in famiglie: rossi per i modelli di linguaggio, ocra per la bilancia del Laboratorio, viola e rosa per ricerca, immagini e audio, verdi per i due
argomenti nuovi. Vale lo stesso per gli stati: un po' più chiari o più scuri di ogni accento, e diversi tra loro anche per chi non vede il rosso e il verde. Lo controlla
`tests/accents.test.mjs`.

Le vecchie famiglie `--neutral-*` e `--night-*` (superfici e testi scritti prima di questo sistema) hanno preso la tinta calda **con la stessa luminosità**, quindi gli stessi contrasti.
Codice nuovo: solo i token di questa tabella.

## 2. Colori dei dati

| Che cosa | Colore | Regola |
|---|---|---|
| Pesi e valori con segno | blu (negativo) ← fondo → arancio (positivo) | stessa luminosità ai due capi; zero = superficie |
| Attention e probabilità | dal fondo al verde acqua, una tinta sola | più chiaro = di più |
| Categorie e serie | `--series-1…8`, in ordine fisso | mai più di 8, mai un significato nuovo per un colore già usato nella stessa vista |
| Percorso di cui si parla | l'accento dell'argomento | uno per volta |
| Oggetti fisici | `materials` di `theme.js` | scheda, rame, oro, silicio… |

**Nel codice** la struttura la dà il peso del carattere, i commenti sono grigi e il colore resta per la riga di cui si parla: un tema con l'azzurro sui numeri e l'arancio sui nomi
userebbe i colori dei pesi per dire altro.

Legenda e scena leggono la stessa tabella. Il colore non è mai l'unico segnale: c'è sempre una forma, una lettera o un numero. Per `THREE` i colori stanno in `js/core/theme.js` come `"#rrggbb"`;
un test controlla che coincidano con `css/tokens.css`.

## 3. Caratteri

| Ruolo | Carattere | Dove |
|---|---|---|
| `--font-read` | **Piazzolla** (variabile, asse ottico) | titoli e testo di studio |
| `--font-ui` | **Familjen Grotesk** | comandi, etichette, tabelle |
| `--font-code` | **Commit Mono** 400 e 600 | codice, numeri incolonnati, tessere delle lettere; porta anche i simboli che agli altri mancano (→ √ ≠ ∈) |

Tutti con licenza OFL, in `vendor/fonts/` con la licenza accanto. Nessun CDN. I canvas (etichette 3D) aspettano `fontsReady` di `js/core/fonts.js` prima di scrivere.

| Token | px | Uso |
|---|---|---|
| `--type-1` | 14 | note, unità, minuti: sotto non si scende (12 solo per le tacche dei grafici) |
| `--type-code` | 15 | codice |
| `--type-2` | 16 | comandi, tabelle, menu |
| `--type-3` | 20 (telefono 18) | testo di studio |
| `--type-4` | 24 | frase da ricordare, titolo di sezione |
| `--type-5` | 28 | titolo della tappa sul telefono |
| `--type-6` | 44 | titolo della tappa |
| `--type-7` | clamp(48, 6vw, 80) | copertina, Mappa |

Righe da 55-70 caratteri (telefono 38-50), interlinea 1,5-1,58 nel testo di studio, 1,05-1,15 nei titoli. Numeri tabellari dove si confrontano. Virgola decimale e punto delle migliaia: `fmt()` di `core/dom.js`.

## 4. Spazi, raggi, ombra, tempo

- Spazi: `--space-1…8` = 4, 8, 12, 16, 24, 32, 48, 72 px. Raggi: `--radius-s` 3, `--radius-m` 6, `--radius-l` 10, `--radius-round`.
- Una sola ombra, `--shadow-float`, solo per ciò che galleggia davvero (menu, foglio, cassetto).
- La gerarchia la fanno spazio, peso e superficie, **non i bordi**: un bordo intero solo dove si scrive o si trascina. Niente riquadri dentro riquadri, niente strisce colorate a sinistra, niente
  maiuscoletto spaziato, niente vetro sfocato, niente gradienti decorativi.
- Tempi: `--dur-1` 120 ms (risposta), `--dur-2` 240 ms (entra o esce), `--dur-3` 400 ms (cambia la cornice). Curva `--ease` cubic-bezier(0.2, 0, 0, 1); in uscita `--ease-exit`.

## 5. Comandi

| Peso | Aspetto | Quando |
|---|---|---|
| Principale | pieno, colore d'accento, 48 px | uno solo per schermata: il prossimo passo |
| Scelta | `--surface-2` | opzioni alla pari |
| Quieto | solo testo o icona | strumenti |

Fuoco da tastiera sempre visibile: 3 px d'accento, staccato di 2 px. Bersagli: 44 px nella Lezione e sul telefono, mai sotto 24. Icone **Lucide** (ISC) da `js/core/icons.js`, tratto 1,75, sempre con
un'etichetta (visibile o `aria-label`). Uno stato disabilitato spiega perché.

## 6. La scena

**Il palco** (`js/core/quadro/stage-set.js`): fondo `--surface-0`, pavimento con anelli concentrici che svaniscono nel buio, faretto caldo dall'alto a sinistra con ombra morbida, un filo di luce fredda da
destra, nebbia proporzionale alla distanza. Il pavimento ha metà della saturazione del bozzetto, così non diventa marrone fango. Sulle macchine senza GPU: niente ambiente né ombre calcolate, al loro posto
un'ombra di contatto già pronta (il teatro completo costa circa 6 volte tanto).

**Gli oggetti del corso**, sempre uguali in ogni argomento:

| Oggetto | Forma |
|---|---|
| Un token | tessera di legno scuro con il carattere in Commit Mono; `⏎` per l'a capo |
| Una matrice di pesi o di attention | lastra con cornice sottile di ottone; i colori-dato **non** passano dalle luci |
| Un vettore | una riga della stessa lastra |
| Una probabilità | barra verticale, con il numero sopra |
| Il percorso dei dati | tubo del colore d'accento, che si disegna nel verso giusto |
| Un neurone | sfera piccola; la luminosità è l'attivazione, lo spessore del filo è \|peso\| |
| Un pezzo di hardware | materiali veri, proporzioni vere dove si conoscono; altrimenti il bollino «schema» |

**Etichette**: HTML, nome in Familjen 16 px a 600, nota 14 px, lettera in Piazzolla corsivo colore d'accento, linea sottile fino al punto. Al massimo 4 con lettera.

**Camera**: campo visivo 30-35° nei quadri (meno deformazione), leggermente dall'alto; ogni tappa finisce su una vista ferma in cui i numeri si leggono.

**Il riflettore** porta il resto della scena al 55% del suo colore *sullo schermo*, mai sotto il 45%: le cose spente si riconoscono ancora (un peso pieno resta a circa 3,8:1). Lo stesso
38% che in luce lineare andrebbe bene, applicato ai colori dello schermo lascerebbe 2,4:1. Le etichette non si spengono.

**Curva dei toni** solo nelle scene di oggetti fisici e solo quella «a spalla» (`js/core/quadro/tone.js`): fino a 0,8 il colore del tema arriva intatto, sopra si comprime senza cambiare
tinta. `NeutralToneMapping` toglie il 4% di luce che una stanza bianca riflette su un oggetto lucido: al buio il silicio `#1a2029` diventava `#020f1d` e le schede verde acido. I materiali
dei dati hanno `toneMapped: false`.

**Luce sui metalli**: la variante `hardware` del palco usa `stage.workLight`, meno gialla; con la luce del teatro l'alluminio sembrerebbe ottone.

## 7. Prima di dire «fatto»

1. A 1600×900 e a 390×844, in un secondo si capisce che cosa guardare?
2. C'è un solo comando pieno? Il testo si legge anche dove la scena è più chiara?
3. Contrasto misurato ≥ 4,5:1 per il testo e 3:1 per i comandi, sui pixel veri.
4. Togliendo il colore si capisce ancora?
5. Nessun colore, corpo, raggio o ombra fuori da questo documento (`tests/theme.test.mjs`).
