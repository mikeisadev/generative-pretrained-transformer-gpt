---
name: sistema-visivo
description: Token, colori, tipografia, spaziature, componenti, grafici e disposizione dell'interfaccia DOM della web app (guscio, barra, sidebar o cassetto, pannelli, schede, pulsanti, selettori, telefono, modalità Lezione ed Esplora). Usala prima di scrivere o cambiare CSS, markup o un componente in webapp/css e webapp/js/core/ui, quando qualcosa si sovrappone, copre la scena, non si legge, è incoerente o sembra fatto da un'AI, e quando serve un componente nuovo o il formato telefono. Non copre ciò che si disegna dentro la scena 3D (scena-3d-didattica), la misura di prestazioni e accessibilità (prestazioni-e-accessibilita) né i testi didattici (tappa-di-lezione).
---

# Sistema visivo

`webapp/docs/sistema-visivo.md` dice quali colori, caratteri e misure si usano: leggilo prima, è breve. Questa skill dice come applicarlo
senza rompere ciò che c'è. L'idea in una riga: un teatro anatomico, una luce sola, la scena è il palco e il testo sta in platea.

## Dove sta la verità

| Che cosa | Dove |
|---|---|
| Token, caratteri, spazi, comandi, forma degli oggetti in scena | `webapp/docs/sistema-visivo.md` |
| Che cosa si vede in Lezione e in Esplora, soglie misurabili | `webapp/docs/progetto.md`, "Che cosa si vede", "Esplora", "Soglie da rispettare" |
| Spazio libero, etichette, modalità, soglia del telefono | `webapp/docs/contratti.md`, "Modalità e finestra" e "Palcoscenico" |
| Valori | `webapp/css/tokens.css` e `webapp/js/core/theme.js`: stessi nomi, stessi valori, un test li confronta |
| Chi sta dove oggi, sovrapposizioni già risolte | `webapp/ARCHITECTURE.md`, "Layout condiviso" (cerca la riga "Chi sta dove") |
| Componenti che esistono già | [references/componenti.md](references/componenti.md) |

Una decisione che manca si scrive prima nel documento e poi si usa: un valore scelto dentro un foglio di stile non lo ritrova più nessuno.

## Regole

1. **Codice nuovo: solo i nomi del documento** (`--surface-*`, `--text-*`, `--accent`, `--type-*`, `--space-*`, `--radius-*`, `--shadow-float`, `--dur-*`). Le
   famiglie di prima (`--neutral-*`, `--night-*`, `--sky-*`) restano per il codice di prima: la regola che tocchi la converti, le altre no.
   `webapp/tests/theme.test.mjs` rifiuta i colori scritti a mano, e l'elenco delle eccezioni può solo accorciarsi.
2. **Il colore dice una cosa sola**, la stessa in ogni argomento: la tabella qui sotto. Se ti serve una tinta in più, probabilmente ti serve una parola.
3. **Un posto per ogni comando.** Prima di aggiungere un pulsante cerca chi fa già quella cosa: ogni comando consuma un bilancio che ha un tetto (10 in Lezione,
   30 in Esplora). Uno solo è pieno, il prossimo passo. Un pannello non si apre se non ha dati: lo stato vuoto dice che cosa fare per riempirlo.
4. **Elementi nativi**: `button`, `a`, `dialog`, `details`, `input`. Danno gratis tastiera, fuoco e nome accessibile.
5. **Il movimento dell'interfaccia risponde a un gesto** e usa `transform` e `opacity`. La scena è l'unica cosa che racconta.

## Che colore uso?

| Voglio dire | Uso | Errore tipico |
|---|---|---|
| di questo si parla adesso | `--accent`: cambia con l'argomento, non lo scegli tu | un colore nuovo per farsi notare |
| questo valore è grande, piccolo, negativo | `weights` e `attention` di `theme.js` (`--weight-*`, `--attention-*`), senza luci sopra | l'accento, che poi non dice più "guarda qui" |
| questa serie non è quella | `--series-1` … `--series-8`, in ordine, e il nome accanto | la nona tinta |
| giusto, attenzione, sbagliato | `--good`, `--warn`, `--bad`, con una parola | il rosso per un peso negativo |
| è selezionato | `--accent-wash` e un segno: peso, spunta, cornice | solo la tinta |

Le scene di prima prendono ancora i colori da `COLORS` in `webapp/js/core/visuals.js`, e lì l'attention è azzurra nel Transformer e viola in Immagini e video: ciò che si
impara in un argomento inganna nel successivo. Chi riapre una di quelle scene la porta alla tabella.

## Un componente nuovo

1. Cerca in [references/componenti.md](references/componenti.md): un'opzione in più a un componente che esiste vale più di un gemello. Oggi il pulsante
   principale ha sette classi diverse, una per modulo: è così che nascono.
2. Scrivi gli stati prima dello stile: riposo, puntatore, fuoco da tastiera, premuto, attivo, disabilitato (che dice perché), vuoto, errore, testo molto lungo.
3. Codice in `webapp/js/core/ui/<nome>.js`, logica pura a parte (`<nome>Math.js`) con il suo test, stile in `webapp/css/<modulo>.css` con prefisso.
4. Pagina di prova `webapp/tests/<nome>-demo.html` con tutti gli stati affiancati, anche su carta (`data-theme="paper"`) se può comparire in Leggi.
5. Provalo a 1600×900, 1280×800, 1100×800, 390×844, al 200% di zoom e solo da tastiera.

## Trappole

- **`backdrop-filter` sopra la scena** costa 18-30 ms per fotogramma con il rendering software. Pannelli opachi: anche il 94% di opacità lasciava trasparire i
  numeri delle matrici sotto le righe di codice.
- **Il canvas non sa nulla dei pannelli.** Chi copre la scena lo dichiara con `host.setInsets("<chiave>", { … })` e toglie la chiave quando si chiude: altrimenti il
  soggetto finisce sotto la scheda. Lo spazio libero si legge da `ui.freeRect()`, non misurando gli altri pannelli.
- **Testo su sfumatura**: il contrasto cambia con ciò che passa dietro. Si misura sui pixel dello screenshot, nel punto più chiaro della scena, non sui token.
- **Le classi del guscio le legge anche il JavaScript.** Finché tutti i tab non usano `ui.freeRect()`, più di uno calcola lo spazio cercando `.lod-switch`,
  `.charts-panel`, `.caption`: rinominarne una sposta le inquadrature senza dare errori. Prima di toccare un nome, `grep -rn` in `webapp/js`.
- **Un canvas disegnato prima che arrivi il carattere** tiene per sempre quello di riserva. `app.js` aspetta `fontsReady` prima di creare un tab; una pagina di prova o uno
  script lo aspetta da sé. Caratteri e icone stanno in `webapp/vendor/`, con la licenza accanto: un indirizzo esterno rompe l'uso senza rete.
- **`z-index`**: ce ne sono già venti valori tra 1 e 110. Riusa quello del pezzo a cui stai accanto, non inventare il ventunesimo.
- **Altezza sul telefono**: `100dvh` e `env(safe-area-inset-*)`; con `100vh` la barra del browser copre i comandi in basso.
- **Fuoco tagliato**: dentro un contenitore che scorre, `outline-offset` negativo.
- **Testo dello studente** con `el(...)` o `textContent`, mai con `innerHTML`.

## Segni di interfaccia generata, da togliere

Oltre a quelli già vietati dal documento: schede tutte uguali affiancate, titoletto sopra ogni titolo, emoji come icone, numeri 01/02/03 dove non c'è un ordine, testo
grigio su grigio. Prova: se cambiando il nome del corso la schermata andrebbe bene per qualunque prodotto, manca ancora un'idea nostra.

## Controlli

- `node --test webapp/tests/*.test.mjs` (tra gli altri: colori, posto del pad, delle didascalie, del selettore).
- Le cinque domande in fondo a `webapp/docs/sistema-visivo.md`, davanti a screenshot **aperti e guardati** alle quattro dimensioni, anche in scala di grigi.
- Poi la skill `revisione-da-studente`.
