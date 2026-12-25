---
name: tappa-di-lezione
description: Scrittura didattica della web app, cioè tappe e battute della Lezione (js/tabs/*/lesson), previsioni, domande e quiz con la spiegazione, analogie con il loro limite, didascalie delle azioni, voci di glossario. Usala quando si scrive o si riscrive un testo che lo studente legge, quando un testo è lungo, denso, un muro di parole, scorre troppo in fretta o "non si capisce", e quando si chiede un esempio, un'analogia migliore, di spiegare meglio o di verificare se si è capito, anche senza nominare la parola lezione. Non copre la verifica dei numeri (fatti-e-fonti) né la costruzione della scena (scena-3d-didattica).
---

# Tappa di lezione

Chi impara tiene a mente circa quattro cose nuove per volta. Una tappa le spende per **una sola idea**: la fa prevedere,
la fa vedere, la fa spiegare.

Il formato dei dati e le misure (battute, parole, etichette, opzioni) sono in `webapp/docs/contratti.md`, "Dati di una lezione"; il
perché in `webapp/docs/progetto.md`, "La Lezione". Leggili prima: qui c'è ciò che un test non può controllare.

## Procedura

1. **L'idea** (`takeaway`). Scrivi in una frase che cosa lo studente saprà dire dopo. Se la frase ha bisogno di una "e", sono due tappe.
2. **L'errore** (`mistake`). Scrivi che cosa crede chi non l'ha ancora capita. Da qui nascono la previsione, le opzioni sbagliate e
   le spiegazioni. Se non trovi un errore credibile, la verifica chiederà memoria: scegli un'altra idea centrale.
3. **La previsione** (`predict`), subito prima del momento chiave: una domanda che si affronta con il buon senso, nessun voto.
4. **Le battute** (`beats`). Una battuta = un cambiamento che si vede. Quattro cose si decidono insieme: che cosa dico (`say`), che cosa
   cambia (`scene`), che cosa si accende (`light`), che cosa succede per chi non vede la scena (`alt`). Il testo chiama l'oggetto con la
   stessa parola della sua etichetta.
5. **La traccia.** Quando l'animazione si ferma restano il prima e il dopo, affiancati: è lì che la previsione si confronta da sola.
6. **Una frase e un'analogia**, con `holds` e `breaks`.
7. **La verifica** (`check`) su un caso nuovo, una spiegazione per ogni opzione.
   Come si scrive bene: [references/domande.md](references/domande.md), da leggere prima di scriverne una.
8. **Niente si perde.** In `covers` i passi, le viste e le azioni di oggi raccontati qui; in `deep` il loro testo intero, con codice, formule
   e fonti; in `explore` lo stesso stato in Esplora, con una missione di una riga.

Titoli, domande guida, numero di tappe e minuti dei capitoli stanno in `js/tabs/<id>/topic.js`, che la Mappa legge senza aprire la lezione: chi aggiunge o toglie una tappa
aggiorna anche la scheda.

Finita quando tutti i punti bloccanti di [references/controlli-tappa.md](references/controlli-tappa.md) sono "sì".

## Voce

- Dai del tu, presente, verbi attivi, una cosa per frase. Prima il fatto concreto, poi il nome tecnico.
- I termini standard restano in inglese (token, embedding, attention). La prima volta si spiegano in dieci parole, poi
  bastano a un clic: `[[softmax|la softmax]]`.
- **Segui il filo dell'app**: la «o» che il GPT del corso deve scrivere (`webapp/docs/progetto.md`, "Il filo dell'app"; i numeri in
  `webapp/js/shared/thread.js`). Ritrovarla a un'altra scala è già metà della spiegazione; un esempio nuovo per ogni tappa riparte da zero ogni volta.
- Ogni numero porta un paragone: "436 MB di pesi per trasformarne 8 KB: 53.000 a 1". Due numeri per battuta bastano.
- Tono da collega paziente. Le parole che danno del lento a chi legge ("semplicemente", "ovviamente", "banale") e i
  complimenti a vuoto si tolgono; niente emoji.
- Il bollino (`truth`) dice la verità della **scena**, non quanto sei sicuro della frase: pesi veri disegnati in posizioni inventate sono
  `vero` con una riga che lo spiega, un meccanismo con numeri di comodo è `simulazione`.

## Esempio: la KV cache

**Oggi**, il passo `inf.kv`: 107 parole e quattro idee in un blocco (perché si ricalcola, che cosa si salva, un'analogia, il costo in memoria
con tre sigle nuove). **In Lezione**, la tappa "Perché il secondo token arriva più in fretta del primo":

```js
beats: [
  { say: "In ogni layer un token lascia due biglietti: una **key** {a} e un **value** {b}. Quelli già scritti non cambiano più: la maschera impedisce loro di vedere il futuro.",
    scene: { quadro: "cache-kv", state: { tokens: 10 } }, light: ["pila"], truth: "schema",
    labels: [{ key: "a", at: "key", name: "Key", note: "che cosa contengo" }, { key: "b", at: "value", name: "Value", note: "che cosa comunico" }],
    alt: "Dieci coppie di tessere in fila, una per ogni token già scritto, tutte ferme." },
  { say: "Senza cache il modello le riscrive tutte a ogni parola. Con la cache scrive solo la coppia nuova e rilegge le altre.",
    scene: { quadro: "cache-kv", state: { tokens: 10, compare: true } }, light: ["confronto"], truth: "schema",
    alt: "Due righe: in quella sopra si accendono dieci caselle, in quella sotto una sola." },
  { say: "Il prezzo è lo spazio: la pila cresce di una coppia per ogni token e resta occupata fino alla fine della risposta.",
    scene: { quadro: "cache-kv", state: { tokens: 32 } }, light: ["pila"], truth: "schema",
    alt: "La pila di tessere sale, una coppia alla volta, da dieci a trentadue." },
],
analogy: { say: "In un'interrogazione non rileggi il libro a ogni domanda: consulti gli appunti.",
  holds: "Il lavoro già fatto non si rifà.",
  breaks: "Gli appunti riassumono; la cache tiene tutti i vettori esatti, e per questo occupa memoria." },
takeaway: "La KV cache scambia memoria con tempo: si calcola solo il token nuovo.",
covers: ["step:inf.kv"], deep: ["step:inf.kv", "code:llama.cache", "chart:kv"],
explore: { link: "scene:cache-kv", mission: "Togli la cache: quante caselle si riaccendono?" },
```

GQA, MQA e MLA non sono sparite: stanno in Approfondisci, dove arriva chi ha già capito perché servono.

## Trappole

- **La scena che parla d'altro.** Se la battuta nomina una cosa che non è inquadrata, manca una vista o la battuta è fuori posto. Oggi succede in 38 dei 138
  momenti controllati, e chi studia crede alla scena, non al testo.
- **Cinque voci insieme.** Pannello, lavagna, didascalia del player, didascalia in basso e codice che raccontano la stessa cosa con parole diverse: ne parla
  una, la battuta. La lavagna mostra i numeri e non li rispiega.
- **Riusare un'azione di oggi senza guardarla.** Saltando dritti al passo n alcune mostrano un'altra immagine: l'elenco è in `contratti.md`, "Player delle azioni".
- **Le didascalie che scorrono in Esplora**: 472 su 504 cambiano prima che si finisca di leggerle a 200 parole al minuto. La durata del passo si calcola dalla
  lunghezza del testo.
- **L'analogia al posto della spiegazione.** Prima il meccanismo, poi l'analogia. Una per tappa.
- **La risposta giusta più lunga delle altre.** È il segno che le sbagliate sono riempitivi.
- **Tagliare per rispettare la lunghezza.** Ciò che non entra nella battuta va in `deep`: lo controlla l'inventario (skill `tab-e-contenuti`).

## Controlli

Rileggi ad alta voce una battuta per volta guardando lo screenshot corrispondente. Poi:

```bash
node webapp/tests/contentInventory.mjs --verifica
node --test webapp/tests/topics.test.mjs webapp/tests/search.test.mjs webapp/tests/content-inventory.test.mjs
```

e il test della lezione: `validateLesson` (`webapp/js/core/lesson/schema.js`) dice dove e che cosa non va, in italiano. Un "consiglio" si può lasciare, il resto no.
