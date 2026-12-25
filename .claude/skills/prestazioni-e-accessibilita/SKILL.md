---
name: prestazioni-e-accessibilita
description: Misura e messa in regola di prestazioni e accessibilità della web app, cioè costo dei fotogrammi, chiamate di disegno, triangoli, texture, memoria, peso e tempo di apertura, più tastiera, fuoco, nomi accessibili, contrasto, bersagli, movimento ridotto e alternativa testuale alla scena 3D. Usala quando qualcosa è lento, va a scatti, blocca la pagina, rallenta dopo un po' o pesa troppo, prima di mettere migliaia di oggetti, effetti di post-produzione, librerie o file grandi, quando si parla di WCAG, lettore di schermo, daltonismo, zoom o uso da sola tastiera, e come controllo misurato di fine lavoro. Non valuta se la spiegazione è chiara (revisione-da-studente).
---

# Prestazioni e accessibilità

Qui si dichiara solo ciò che si è misurato, dicendo dove e come. "Sembra fluido" e "dovrebbe essere accessibile" non sono risultati.

## Che cosa si può misurare in questo ambiente

Non c'è una GPU: Chromium disegna in software. **I fotogrammi al secondo misurati qui non dicono nulla su un computer vero**, quindi non si riportano
come risultato. Valgono invece:

- i conteggi della scena (chiamate di disegno, triangoli, texture, programmi): sono gli stessi ovunque;
- i millisecondi di JavaScript per fotogramma e i compiti lunghi oltre 50 ms;
- i confronti prima e dopo della **stessa** scena, sulla stessa macchina, mediana di più prove;
- il peso dei file e il numero di richieste all'avvio.

Come si prendono queste misure: [references/misurare.md](references/misurare.md).

## Prestazioni: in quest'ordine

1. **Non disegnare ciò che non cambia.** `host.renderMode = "demand"`, con `host.invalidate()` quando qualcosa cambia. Tab nascosto, niente disegno (`host.stop()`
   lo fa già).
2. **Meno chiamate**: oggetti uguali → `InstancedMesh`; linee → un solo `LineSegments`; tante etichette → un atlante; statici con lo stesso materiale →
   geometria unita.
3. **Meno pixel**: densità al massimo 2, effetti a tutto schermo solo se cambiano la comprensione, e solo se `quality` dice che la macchina li regge.
4. **Niente allocazioni nel ciclo**: vettori e matrici riusati, nessuna closure per fotogramma.
5. **Carica dopo**: ogni tab, ogni rappresentazione e ogni dato pesante arriva quando serve (`import()` nel registro).
6. **Libera**: dopo dieci aperture e chiusure di una vista, geometrie, texture e contesti WebGL tornano al numero di partenza.
7. **Conta i contesti WebGL**: Chromium ne regge 8 su Android e 16 altrove, poi spegne il più vecchio senza chiedere. Con otto argomenti, più Rete neurale e Cervello, ci
   si arriva: per questo `SceneHost` ne tiene vivi al massimo 4. Una scena deve quindi saper perdere il contesto e tornare identica (`forceContextLoss`,
   `forceContextRestore`): provalo.
8. **Non bloccare la pagina**: un calcolo oltre 50 ms va a pezzi, in un Worker o già pronto in `webapp/data/`. Il tab Audio, oggi, occupa il thread principale per circa 4 secondi.

Le soglie dell'interfaccia sono in `webapp/docs/progetto.md`, "Soglie da rispettare"; quelle dei quadri (creazione sotto 300 ms, shader oltre 20.000 pezzi) in
`webapp/docs/contratti.md`, "Quadri". Per una scena resta un ordine di
grandezza nostro: fino a circa 300 chiamate e 500 mila triangoli visibili, nessun compito oltre 50 ms durante un'animazione. Oggi il
Transformer all'apertura usa circa 70-100 chiamate e 10-15 mila triangoli: c'è spazio, ma l'effetto "ancora un oggetto" si somma.

## Accessibilità: il pavimento

| Che cosa | Come si controlla |
|---|---|
| Tutto si fa da tastiera, senza trappole | giro completo con Tab, Invio, Spazio, frecce, Esc |
| Il fuoco si vede sempre, mai sotto un pannello | screenshot a ogni Tab |
| Ogni comando ha un nome | `getByRole(…, { name })` lo trova |
| Contrasto 4,5:1 testo, 3:1 comandi e grafica informativa | calcolo, non occhio |
| Bersagli almeno 24×24 px, 44×44 in Lezione e sul telefono | misura dei rettangoli |
| Nulla è detto solo dal colore | screenshot in scala di grigi |
| Nulla vive solo nel canvas o in un `title` | la stessa frase esiste come testo HTML: il canvas non si legge né si ingrandisce, il `title` con il tocco non compare |
| Zoom al 200% e testo ingrandito | niente si taglia, nessuno scorrimento in orizzontale |
| Ciò che si muove da solo oltre 5 s si può fermare | pulsante di pausa visibile |
| "Riduci movimento" | nessun volo; la stessa informazione in due o tre immagini |

**La scena 3D per chi non la vede** richiede più di un'etichetta sul canvas: cinque strati, con il codice, in
[references/scena-accessibile.md](references/scena-accessibile.md). Leggilo quando crei una scena o la modalità Lezione.

## Trappole

- **`renderer.info` si azzera a ogni `render()`**: va letto subito dopo, e con più disegni per fotogramma mostra solo l'ultimo.
- **Un controllo automatico pulito non è conformità**: trova una parte dei problemi. Ordine del fuoco, senso dei nomi e annunci si provano a mano.
- **Accelerare un volo non è ridurre il movimento**: lo stesso percorso in meno tempo è più violento. Con la preferenza attiva si taglia.
- **`aria-live` su un testo che cambia a ogni fotogramma** riempie il lettore di schermo: si annuncia la battuta, non l'animazione.
- **`role="application"` su tutta la pagina** spegne la navigazione normale del lettore di schermo: al massimo sulla sola scena, con le istruzioni.

## Come si riporta

```
Prima → dopo · scena, vista, dimensione · chiamate, triangoli, texture · JS ms/fotogramma (mediana di N) · macchina e tipo di rendering
Accessibilità: criterio · dove · che cosa non va · rimedio
Non misurato: GPU vera, telefono vero, lettore di schermo con una persona
```
