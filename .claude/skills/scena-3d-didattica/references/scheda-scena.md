# Scheda della scena

Si compila prima di scrivere codice e si tiene in testa al modulo della scena, come commento. Se una riga resta vuota, la
scena non è ancora pensata.

```
Affermazione    Che cosa capisce chi guarda, in una frase.
Protagonista    L'oggetto che la porta. Da che cosa si riconosce (sagoma, posto, parti)?
Cambia / fermo  Che cosa cambia, che cosa resta come riferimento.
Stato           I campi dello stato, il modulo puro che li calcola e il suo test.
Perché 3D       Forma | posizione | scala | percorso.
Viste e ancore  2-4 viste con un nome, quale è la finale ferma, che cosa si può accendere.
Traccia         Che cosa resta a fine animazione.
Riduci movimento  I due o tre fotogrammi che raccontano la stessa storia.
Comandi         Che cosa può toccare lo studente (al massimo due, dichiarati come dati).
Costo previsto  Istanze, texture, chiamate di disegno.
```

## Dall'affermazione al pixel

Una riga per ogni cosa che lo studente può leggere come un fatto.

| Affermazione | Elemento visivo | Fonte del dato | Bollino | Come l'ho controllato |
|---|---|---|---|---|
| Una H200 ha 132 SM accesi su 144, spenti a coppie | 144 tessere, 6 coppie spente | id del fatto nel file dei dati | `dichiarato` il numero, `schema` la posizione: quali siano spenti cambia da pezzo a pezzo | conteggio nel test |
| La banda verso la HBM è la strettoia | tubi con sezione proporzionale | id del fatto | `calcolo` | test sul rapporto delle aree |
| I dati viaggiano come palline | palline luminose | – | `schema` | detto nella battuta |

Gli id dei fatti e il significato delle fonti sono della skill `fatti-e-fonti`.

## Il bollino, oggetto per oggetto

I bollini sono quelli di `webapp/docs/contratti.md`, "Onestà". In una scena quasi sempre ne convivono due: **quanti e quanto** (che viene da una fonte o da un
conto) e **dove e come** (che scegliamo noi). Il bollino della battuta segue ciò di cui parla il testo; l'altro si dice a parole: "il numero è vero, la
posizione l'abbiamo scelta noi", "distanze ridotte 10 volte".

Per i *valori* di una rete esistono già tre stati (attivazioni vere, in parte vere, simulazione didattica) in `webapp/js/core/neuralNet/honesty.js`.

## Rilettura davanti allo screenshot

1. Copri le etichette: si capisce che oggetto è?
2. Guarda solo l'ultimo fotogramma: si capisce che cosa è successo?
3. In scala di grigi: l'evidenziazione si vede ancora?
4. Tutto poggia su qualcosa, niente attraversa niente, i fili arrivano alle porte?
5. Il soggetto sta nella parte libera (`ui.freeRect()`), non sotto il testo della lezione?
6. C'è qualcosa che si muove senza rappresentare nulla? Toglilo.
