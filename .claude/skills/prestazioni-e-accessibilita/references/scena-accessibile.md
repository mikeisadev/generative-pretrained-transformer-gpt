# Una scena 3D per chi non la vede

Per un lettore di schermo un canvas è un rettangolo muto. La prova che conta: **la lezione si può fare senza vedere la scena.** Il testo porta il ragionamento, la
scena lo mostra.

## I cinque strati

1. **Nome e ruolo del canvas.** `role="img"` e un'etichetta che dice che cosa c'è, non "scena 3D".

   ```js
   const canvas = ui.host.renderer.domElement;
   canvas.setAttribute("role", "img");
   canvas.setAttribute("aria-label", "Quattro blocchi del transformer impilati; dentro ognuno, quattro head con le loro matrici");
   ```

2. **Una riga di stato** che annuncia battuta e inquadratura, una volta per battuta: `aria-live="polite"`, testo breve. Durante l'animazione tace.
3. **Il campo `alt` di ogni battuta** e, per ogni quadro, `describe(state)`, che resta vero anche quando lo studente tocca i comandi: una o due frasi su *ciò che accade*: "Da ogni cubo escono tre frecce verso tre matrici affiancate: query, key e value".
   Non la geometria, il fatto.
4. **Gli oggetti importanti come pulsanti veri**, in un elenco ("Oggetti nella scena"): Invio inquadra l'oggetto e ne legge la scheda. È la stessa lista che serve
   alle etichette e alla ricerca, quindi non costa un secondo elenco da mantenere.
5. **La pagina Leggi**, prodotta dagli stessi dati della lezione: le battute in fila, con `alt` al posto dell'animazione. Si stampa, si cerca, si legge ad alta voce, e
   prova che nessun contenuto vive solo nella scena.

## Tastiera nella scena

- I tasti della navigazione (`W A S D`, `Q E`, `+ −`, `C`) ci sono già, uguali in tutti i tab: una scena nuova non ne inventa altri.
- Ogni cosa che si fa trascinando ha un'alternativa a pressione singola: frecce del pad, viste chiave come pulsanti, cursori nativi.
- Il fuoco resta nella pagina: cliccare la scena non deve farlo sparire.

## Movimento ridotto

- Con `prefersReducedMotion()` nessun volo: dissolvenza breve, l'oggetto si illumina, il righello si aggiorna.
- L'animazione diventa due o tre fotogrammi con lo stesso testo. Si toglie il movimento, non l'informazione.
- L'interruttore sta anche nell'app: chi usa un computer d'altri non può cambiare le impostazioni di sistema.

## Colori

La legenda dei colori ha anche forme e parole: il segno di un peso si legge dal numero o dal simbolo, non solo da arancione e blu. Prova: screenshot in scala di grigi,
la frase della battuta deve restare vera.

## Che cosa non si può dichiarare da qui

Un lettore di schermo vero (NVDA, VoiceOver) in questo ambiente non c'è. Si scrive "struttura verificata, lettore di schermo non provato".
