---
name: revisione-da-studente
description: Revisione della web app nel browser vero, con gli occhi di uno studente che non l'ha mai vista, cioè compiti concreti, screenshot aperti e guardati uno per uno, che cosa ha capito e dove si è perso. Usala dopo aver costruito o cambiato una tappa, una scena, un tab, la navigazione o il formato telefono, prima di dire che un lavoro è finito, e quando si chiede di provare, fare un giro completo, vedere com'è venuto, controllare l'esperienza d'uso, se si capisce o da dove si comincia. Non misura fotogrammi, contrasto e nomi accessibili (prestazioni-e-accessibilita) né verifica i numeri (fatti-e-fonti).
---

# Revisione da studente

Chi ha costruito una cosa non può più vederla per la prima volta. La revisione la fa **un agente che non l'ha scritta**, che riceve
i compiti e l'indirizzo, non il codice né le intenzioni.

Un esempio di che cosa sfugge senza guardare: sul passo "Query, Key, Value" a 390 px la console è pulita, tutti i pulsanti hanno un nome, i
test passano. Lo screenshot mostra l'etichetta "non appreso" tagliata a metà e la scena interamente coperta dal cassetto.

## Procedura

1. **Scegli chi sei e che cosa vuoi.** Persone e compiti in [references/compiti.md](references/compiti.md). Un compito dice un risultato ("alla
   fine so dire perché la KV cache occupa memoria"), non un gesto ("clicca su Avanti").
2. **Apri la web app** con il copione di [references/copione-playwright.md](references/copione-playwright.md): server su una porta libera, tre
   dimensioni (1600×900, 1280×800, 390×844 con il tocco), pagina appena caricata. Un punto preciso si apre con il suo indirizzo (`#transformer/go=lesson:4.1@2`,
   gli altri in `webapp/docs/contratti.md`, "Indirizzi"); la prima volta però si parte dall'ingresso, come farebbe lui.
3. **Fai il compito un gesto alla volta.** A ogni gesto: screenshot, aprilo, rispondi alle quattro domande.
   - Si capisce che cosa fare adesso?
   - Il comando giusto si vede, senza cercarlo?
   - Il suo nome promette l'effetto che cerco?
   - Dopo il gesto, vedo che è successo qualcosa?
4. **Alla fine spiega l'idea con parole tue**, guardando solo ciò che hai visto a schermo. Confronta con l'obiettivo della tappa: se
   non coincide, è il difetto più grave di tutti, anche se ogni pulsante funziona.
5. **Prova i bordi**: indietro, ricarica a metà, cambio di tab durante un'animazione, Lezione → Esplora → Lezione, la stessa tappa in Leggi, sola tastiera, "riduci
   movimento", telefono in orizzontale.
6. **Scrivi i rilievi** nel formato sotto, poi si corregge, poi **si rifà lo stesso compito**.

Finita quando i compiti riescono al primo tentativo su computer e telefono e nessun rilievo P0 o P1 è aperto. Le soglie da misurare (comandi visibili, spazio
della scena, corpi del testo) sono in `webapp/docs/progetto.md`, "Soglie da rispettare": superarle non basta, mancarle è un rilievo.

## Formato di un rilievo

```
[P1] lezione · transformer · tappa 4.3 · battuta 2 · 390×844
Volevo: capire quali lettere guarda la A.
Ho visto: la scheda copre la diagonale di cui parla il testo (shots/mask-2-390.png).
Conseguenza: leggo "la diagonale resta accesa" e non vedo nessuna diagonale.
Rimedio: il foglio dichiari la sua altezza con host.setInsets, così la matrice entra nella metà alta libera.
Prova: VISTO
```

- `VISTO` = eseguito e fotografato. `IPOTESI` = ricavato dal codice, da confermare: le ipotesi non possono essere la maggioranza.
- **P0** non si riesce a studiare · **P1** si riesce con un giro largo, oppure si capisce la cosa sbagliata · **P2** attrito, incoerenza · **P3** rifinitura.
- Un rimedio è un intervento che si può fare domani. "Migliorare la chiarezza" non è un rimedio.

## Come guardare uno screenshot

Prima da lontano (che cosa vedo per primo? è la cosa giusta?), poi da vicino (testi tagliati, etichette sovrapposte, soggetto sotto un pannello, linee
che non arrivano), poi confronta testo e immagine: **ogni cosa nominata è inquadrata?** Uno screenshot che non hai aperto non conta come verifica:
nemmeno se lo script è uscito con codice 0.

## Trappole

- **Le animazioni si giudicano in più fotogrammi**: inizio, metà, fine, e due secondi dopo la fine. Un fotogramma bello non dice nulla del movimento.
- **Rendering software**: qui i fotogrammi sono lenti e senza antialias. Lentezza e bordi seghettati non sono rilievi; un'animazione che salta uno
  stato sì.
- **Il primo WebGL della sessione** stampa tre avvisi "GPU stall due to ReadPixels": sono del rendering software, non della web app,
  e la pagina di riscaldamento del copione li esaurisce prima.
- **I caratteri**: qui alcuni sono installati nel sistema, sul computer di chi studia no. Prima di giudicare gli a capo controlla che la pagina usi quelli in
  `webapp/vendor/`: `[...document.fonts].filter((f) => f.status === "loaded").map((f) => f.family)`.
- **Altri agenti lavorano sulla stessa macchina**: porta tua, ferma solo il server e il browser che hai avviato tu.
- Se fotografi una versione mentre qualcuno la modifica, i rilievi non valgono: annota l'ora e il commit, oppure lavora su una copia della cartella
  `webapp/`.

## Che cosa consegni

I compiti provati e il loro esito, i rilievi dal più grave, gli screenshot citati, **che cosa non hai provato** (GPU vera, telefono vero, lettore di
schermo) e la spiegazione dell'idea con parole tue.
