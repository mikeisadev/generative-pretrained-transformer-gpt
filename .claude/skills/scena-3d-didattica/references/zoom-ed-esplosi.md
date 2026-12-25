# Zoom tra le scale, esplosi, spaccati

Indice: [livelli](#livelli) · [che cosa deve vedere chi scende](#che-cosa-deve-vedere-chi-scende) · [esplosi](#esplosi) · [spaccati e raggi X](#spaccati-e-raggi-x) ·
[etichette](#etichette-dei-pezzi)

## Livelli

Dal server (0,8 m) alla pinna di un transistor (6 nm) ci sono otto potenze di dieci. Una scena sola in metri non regge: vicino a 0,5 il float32 avanza a salti
di 59,6 nm. Per questo ogni pezzo fisico è un **livello**, cioè un quadro che dichiara la sua misura vera, e il quadro `ascensore` li compone: campi e regole in
`webapp/docs/contratti.md`, "Livelli: dal tavolo all'atomo". Qui c'è ciò che fa riuscire o fallire un passaggio.

- **`meters` è un fatto**, con la sua fonte e il suo id (skill `fatti-e-fonti`), non un numero scelto perché l'inquadratura viene bene. Se è una stima, lo dice `faithful`.
- **Il passaggio si progetta per primo**, prima dei due livelli: si disegna il portale nel padre e la vista predefinita del figlio con la stessa sagoma, lo stesso
  orientamento e gli stessi colori nei pezzi in comune. Se le due immagini affiancate non combaciano, nessuna dissolvenza le salva.
- **Un gradino copre una o due potenze di dieci.** Oltre cento volte più piccolo, dentro il padre il figlio è un puntino e nessuno capisce dove si sta entrando: o si
  aggiunge un livello, o si dice a parole che si salta.
- In memoria ne bastano due: quello di adesso e il prossimo. La camera resta in un intervallo di distanze comodo; è il contenuto che cambia, non `near` e `far`.

## Che cosa deve vedere chi scende

1. **Annuncio.** Una cornice sul pezzo in cui si sta per entrare, con il suo nome.
2. **Avvicinamento.** Il volo dura in proporzione alle potenze di dieci attraversate (`webapp/docs/progetto.md`, "Soglie da rispettare").
3. **Scambio.** Il padre sfuma quando il figlio riempie già circa metà della finestra: il bordo del pezzo coincide con il bordo della scena nuova.
4. **Sosta.** Il testo nuovo arriva adesso, a scena ferma. Il righello dice dove siamo e quanto è grande, con un oggetto di tutti i giorni.

Si procede quando lo chiede lo studente: un tuffo unico va bene come sigla, non come spiegazione. E si deve poter **risalire** per la stessa strada. Con "riduci movimento" il passo
2 non c'è: dissolvenza, cornice e righello aggiornato.

Il righello è insieme mappa, progresso e comando: un clic porta al livello. La lunghezza che mostra coincide con `meters`: è un controllo da test, non da occhio.

## Esplosi

Un esploso si legge se i pezzi escono come li smonterebbe un tecnico.

- Ogni pezzo è un gruppo con `explode: [x, y, z]` e `stage`. Stadio 0 i coperchi, poi viti e dissipatori, poi l'interno; ogni
  stadio parte quando il precedente è a metà.
- Un solo asse principale; i gusci grandi escono di lato, così il cuore resta in vista.
- La posizione è funzione di un solo valore `t` (0 montato, 1 smontato): lo stesso valore serve al cursore, alla lezione e al test.
- La camera si allontana insieme a `t`, finché lo studente non la prende in mano.

## Spaccati e raggi X

- Spaccato: `renderer.localClippingEnabled = true` e un piano di taglio **solo sui gusci**; il contenuto resta intero. I
  materiali tagliati sono `DoubleSide`, altrimenti l'interno del guscio sparisce.
- Raggi X: gusci al 10-15% di opacità con `depthWrite = false`.
- Ogni pezzo ha materiali suoi: con un materiale condiviso si accenderebbero tutti insieme.

## Etichette dei pezzi

- Ancorate a un punto del pezzo che resta visibile dalla vista principale; seguono il pezzo durante l'esploso e spariscono se il
  pezzo è nascosto.
- Ai lati della scena, con una linea di richiamo, mai sopra l'oggetto. Sul telefono: una sola didascalia con il nome del pezzo
  toccato.
- Fino a quattro per volta sono `ui.callouts`. Se servono decine di nomi piccoli dentro la scena, un atlante (`webapp/js/core/neuralNet/labels.js`): uno sprite per etichetta è un
  disegno in più ciascuno.
