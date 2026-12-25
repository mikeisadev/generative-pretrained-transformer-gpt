/**
 * Transformer, capitolo 1: il gioco della prossima lettera.
 *
 * È anche il capitolo di riferimento per chi scrive le altre lezioni: un'idea per tappa, un cambiamento per battuta,
 * lo stesso esempio dall'inizio alla fine (la «o» di «through», js/shared/thread.js).
 */
export const chapter1 = {
  id: "1",
  takeaway: "Il modello non sa la risposta: dà un voto a ogni lettera possibile e ne estrae una.",
  stops: [
    {
      id: "1.1",
      title: "Gioca tu",
      minutes: 2.1,
      covers: ["chart:prompt.dist"],
      beats: [
        {
          say: "Questa è una frase di «Romeo e Giulietta», tagliata a metà di una parola. Il nostro modello legge questi 32 caratteri {a}, spazi compresi, e deve dire quale viene dopo {b}.",
          scene: { quadro: "indovina-la-lettera", state: { read: 32, bars: false }, view: "frase" },
          light: ["frase", "buco"],
          labels: [
            { key: "a", at: "frase", name: "Quello che ha letto" },
            { key: "b", at: "buco", name: "La lettera dopo" },
          ],
          truth: "vero",
          alt: "La frase «ROMEO: But, soft! what light thr» sospesa in aria, una tessera per carattere. L'ultima casella è vuota e aspetta.",
        },
        {
          say: "Non risponde con una lettera: dà un voto a **tutte e 65** quelle che conosce. Al primo posto c'è la «e», 44,8% {a}. La «o» di «through», quella vera, è seconda {b}.",
          scene: { quadro: "indovina-la-lettera", state: { read: 32, bars: true }, view: "barre" },
          light: ["barra.e", "barra.o"],
          labels: [
            { key: "a", at: "barra.e", name: "«e»", note: "44,8%" },
            { key: "b", at: "barra.o", name: "«o», quella vera", note: "21,4%" },
          ],
          truth: "vero",
          figure: { value: "21,4%", unit: "alla lettera giusta" },
          alt: "Dalla casella vuota si alzano 65 barre. Cinque sono alte: e 44,8%, o 21,4%, i 12,4%, u 11,5%, a 6,6%. Le altre restano quasi a terra.",
        },
        {
          say: "Altrove è quasi certo. Dopo «wha» mette 97,9 punti su cento sulla «t» {a}. Ha un buon motivo: nel testo che ha studiato, dopo «wha» c'è una «t» 597 volte su 597.",
          scene: { quadro: "indovina-la-lettera", state: { read: 21, bars: true }, view: "barre" },
          light: ["barra.t"],
          labels: [{ key: "a", at: "barra.t", name: "«t»", note: "97,9%" }],
          truth: "vero",
          alt: "La frase si accorcia fino a «wha». Resta una sola barra altissima, quella della «t», al 97,9%.",
        },
        {
          say: "E a volte si sbaglia di grosso. Dopo «so» punta sullo spazio {a}: per lui la parola è finita. Alla «f» di «soft» lascia lo 0,3% {b}. Sposta il cursore e cerca gli altri errori.",
          scene: { quadro: "indovina-la-lettera", state: { read: 14, bars: true }, view: "barre" },
          light: ["barra.spazio", "barra.f"],
          labels: [
            { key: "a", at: "barra.spazio", name: "Lo spazio", note: "38,1%" },
            { key: "b", at: "barra.f", name: "«f», quella vera", note: "0,3%" },
          ],
          truth: "vero",
          widget: "posizione",
          alt: "La frase si ferma a «so». La barra più alta è quella dello spazio, 38,1%; la «f», che era giusta, quasi non si vede: 0,3%.",
        },
      ],
      analogy: {
        say: "È come avere cento gettoni e 65 caselle: invece di puntare tutto su una, li distribuisci secondo quanto ci credi.",
        holds: "Puoi coprire più possibilità insieme e dire di quale sei più sicuro.",
        breaks: "Tu decidi dove mettere i gettoni. Lui no: i gettoni escono da un conto, sempre uguale per la stessa frase.",
        at: 2,
      },
      takeaway: "Prevedere vuol dire dividere cento punti tra tutte le lettere possibili, non sparare una risposta sola.",
      predictBefore: 2,
      predict: {
        id: "tr.1.1.previsione",
        kind: "predict",
        ask: "Dopo «what light thr» quale lettera metterà al primo posto il modello?",
        options: [
          {
            text: "La «o», come in «through»",
            mistake: "pensa che il modello sappia la frase a memoria",
            why: "È la lettera scritta da Shakespeare, ma il modello non conserva la frase: gli resta un'idea approssimata di che cosa può seguire «thr». La «o» finisce seconda.",
          },
          {
            text: "La «e», come in «three»",
            right: true,
            why: "È la prima, con il 44,8%; la «o» di «through» arriva seconda, con il 21,4%. Prevedere bene non vuol dire indovinare sempre.",
          },
          {
            text: "Uno spazio, parola finita",
            mistake: "pensa che il modello scelga a caso tra i caratteri comuni",
            why: "Lo spazio è il carattere più comune del libro, ma dopo «thr» prende lo 0,0%: che lì una parola non possa finire, il modello l'ha imparato.",
          },
        ],
      },
      check: {
        id: "tr.1.1.verifica",
        kind: "check",
        ask: "Dopo «wha» il modello dà il 97,9% alla «t». Che cosa vuol dire?",
        options: [
          {
            text: "È quasi certo, ma le altre lettere restano possibili",
            right: true,
            why: "Il 2,1% che resta è diviso tra le altre 64 lettere. Poche volte su cento può uscire una di quelle.",
          },
          {
            text: "Ha trovato la parola «what» in un archivio di parole",
            mistake: "crede che consulti un archivio",
            why: "Dentro non c'è un elenco di parole: c'è un conto che, dopo «wha», dà un voto altissimo alla «t».",
          },
          {
            text: "Ha deciso: la «t» è la risposta e le altre valgono zero",
            mistake: "confonde una probabilità con una decisione",
            why: "97,9 non è 100. Il modello distribuisce i punti; la lettera si estrae dopo, e ogni tanto esce una delle altre.",
          },
        ],
        look: { scene: { quadro: "indovina-la-lettera", state: { read: 21, bars: true }, view: "barre" }, light: ["barre"] },
      },
      deep: [
        {
          title: "Perché proprio la «e»?",
          text: "Nel testo che ha studiato «thr» compare 285 volte. Dopo c'è una «o» nel 47,4% dei casi, una «e» nel 33,0%, una «i» nel 13,0%, una «u» nel 5,3%, una «a» nell'1,4%.\n\nIl modello si avvicina ma non ci arriva: mette davanti la «e» e lascia persino un 3,0% alla «y», che dopo «thr» nel testo non c'è mai. È una rete piccola, allenata pochi minuti: approssima quello che ha letto, non lo conserva.",
        },
        {
          title: "Quante volte ci azzecca?",
          text: "Su questa frase mette la lettera giusta al primo posto 18 volte su 31.\n\nSu 4.014 previsioni prese dal testo mai studiato ci riesce nel 47,5% dei casi. Tirando a caso tra 65 caratteri sarebbe l'1,5%.",
        },
      ],
      explore: { link: "scene:indovina-la-lettera", mission: "Cerca il punto della frase in cui il modello è più sorpreso: quale lettera arriva ultima in classifica?" },
    },
    {
      id: "1.2",
      title: "Un solo libro, un solo compito",
      minutes: 1.7,
      covers: ["step:data.dataset"],
      beats: [
        {
          say: "Tutto quello che sa viene da qui: le opere di Shakespeare in un unico file, **1.115.394 caratteri** {a}. Nessun dizionario, nessuna grammatica, nessuno che gli spieghi l'inglese.",
          scene: { quadro: "un-solo-libro", state: { phase: "read" }, view: "libro" },
          light: ["testo"],
          labels: [{ key: "a", at: "testo", name: "Il file intero" }],
          truth: "vero",
          alt: "Un lunghissimo nastro di testo vero, preso dal file di Shakespeare, scorre e si perde in lontananza.",
        },
        {
          say: "Il compito è uno solo. Si copre la lettera dopo {a}, il modello prova a indovinarla, la si scopre e si misura l'errore. Lo ha fatto **2.560.000 volte**, correggendosi un poco ogni 512.",
          scene: { quadro: "un-solo-libro", state: { phase: "cover" }, view: "finestra" },
          light: ["finestra", "coperta"],
          labels: [{ key: "a", at: "coperta", name: "La lettera coperta" }],
          truth: "vero",
          source: "gpt/config.py: 5.000 passi × 16 sequenze × 32 caratteri",
          alt: "Una finestra di 32 caratteri si ferma su una riga. La lettera subito dopo è coperta da una tessera, che si gira e la mostra. Poi la finestra salta altrove.",
        },
        {
          say: "L'ultimo **10%** del testo {a} resta chiuso in un cassetto: il modello non lo studia mai. È il compito in classe. Se va bene anche lì, ha imparato; se va bene solo sul resto, sta ripetendo a memoria.",
          scene: { quadro: "un-solo-libro", state: { phase: "split" }, view: "libro" },
          light: ["verifica"],
          labels: [{ key: "a", at: "verifica", name: "Mai studiato", note: "111.540 caratteri" }],
          truth: "vero",
          alt: "Il nastro si divide in due: il 90% resta acceso, l'ultimo decimo si stacca e si sposta di lato.",
        },
      ],
      analogy: {
        say: "È come imparare una lingua straniera da un solo autore, coprendo ogni volta con un dito la lettera dopo.",
        holds: "A forza di provare impari che cosa segue che cosa, anche se nessuno ti ha dato le regole.",
        breaks: "Tu, leggendo, capisci anche di che cosa parla la storia. Lui vede soltanto lettere in fila.",
        at: 2,
      },
      takeaway: "Ha letto un solo libro facendo un solo esercizio: indovinare la lettera dopo.",
      check: {
        id: "tr.1.2.verifica",
        kind: "check",
        ask: "L'ultimo 10% del testo resta fuori dal training. A che cosa serve?",
        options: [
          {
            text: "A far durare meno il training",
            mistake: "pensa a un risparmio di tempo",
            why: "Il tempo dipende da quanti esercizi si fanno, e quelli restano gli stessi. Il 10% serve per un controllo onesto.",
          },
          {
            text: "A provarlo su un testo mai visto",
            right: true,
            why: "È il compito in classe: se il modello va bene anche lì, ha imparato qualcosa che vale oltre il testo studiato.",
          },
          {
            text: "A scartare le pagine rovinate",
            mistake: "pensa che sia testo di qualità peggiore",
            why: "È testo buono quanto il resto: proprio per questo il confronto è giusto.",
          },
        ],
        look: { scene: { quadro: "un-solo-libro", state: { phase: "split" }, view: "libro" }, light: ["verifica"] },
      },
      deep: ["step:data.dataset", "code:data.download"],
      explore: { link: "step:data.dataset", mission: "Scrivi nel campo del prompt una battuta che Shakespeare non ha mai scritto: come continua il modello?" },
    },
    {
      id: "1.3",
      title: "Dentro ci sono solo numeri",
      minutes: 2.2,
      covers: ["view:zoom.macro", "view:zoom.blocks", "view:zoom.detail", "view:architettura", "action:lod-zoom@1-4"],
      beats: [
        {
          say: "Apriamo la macchina. Da lontano ha tre parti in fila: l'ingresso, che trasforma le lettere in numeri {a}; il centro, che li elabora {b}; l'uscita, che dà i voti {c}.",
          scene: { view: "zoom.macro" },
          labels: [
            { key: "a", at: "macro.input", name: "Ingresso" },
            { key: "b", at: "macro.transformer", name: "Quattro blocchi" },
            { key: "c", at: "macro.output", name: "Uscita" },
          ],
          truth: "schema",
          alt: "Tre grandi rettangoli uno sopra l'altro, collegati da frecce: ingresso, transformer, uscita.",
        },
        {
          say: "Ci avviciniamo. Al centro ci sono quattro **blocchi** uguali nella forma {a}: cambiano solo i numeri dentro. Ogni pezzo riceve numeri, li trasforma e li passa al successivo.",
          scene: { view: "zoom.blocks" },
          light: ["blocks"],
          labels: [{ key: "a", at: "blocks.1", name: "Un blocco" }],
          truth: "schema",
          alt: "Al posto del rettangolo centrale compaiono quattro blocchi uguali, ciascuno con gli stessi componenti in fila.",
        },
        {
          say: "Più vicino ancora: dentro i pezzi ci sono tabelle. Ogni casella è un **peso**, cioè un numero. Arancione se è positivo, blu se è negativo, scuro se è vicino a zero.",
          scene: { view: "zoom.detail" },
          light: ["lm_head"],
          labels: [{ at: "lm_head", name: "Una tabella di pesi", note: "65 righe × 64 colonne" }],
          truth: "vero",
          source: "webapp/data/weights.json",
          alt: "I rettangoli si aprono e mostrano tabelle di caselle colorate, arancioni e blu, alcune quasi nere.",
        },
        {
          say: "Sono {{total}} in tutto, e sono la sua intera memoria. Frasi non ce ne sono: «what light through» sta nel testo che ha studiato, eppure alla «o» ha dato solo il 21,4%.",
          scene: { view: "zoom.detail", camera: { target: "overview" } },
          truth: "vero",
          figure: { value: "209.729", unit: "numeri, e nient'altro" },
          alt: "La camera arretra: tutta la pila di tabelle colorate, dall'ingresso all'uscita, senza nessuna parola dentro.",
        },
      ],
      analogy: {
        say: "È come un mixer con 209.729 manopole già regolate: entra un suono, ne esce un altro, ma dentro non c'è nessuna canzone.",
        holds: "Quello che esce dipende da ciò che entra e da come sono messe le manopole.",
        breaks: "Le manopole di un mixer le gira qualcuno a orecchio. Queste le ha regolate un calcolo, durante il training.",
      },
      takeaway: "Dentro il modello ci sono solo tabelle di numeri: nessun archivio di frasi, nessuna regola scritta.",
      check: {
        id: "tr.1.3.verifica",
        kind: "check",
        ask: "Dove tiene il modello le frasi che ha studiato?",
        options: [
          {
            text: "In un archivio, che consulta a ogni lettera",
            mistake: "crede che copi da un archivio",
            why: "Se copiasse, dopo «what light thr» darebbe quasi 100% alla «o». Ha dato 21,4%.",
          },
          {
            text: "Da nessuna parte: gli restano solo numeri",
            right: true,
            why: "Studiando ha regolato i suoi 209.729 numeri. Le frasi sono servite a regolarli e poi sono rimaste fuori.",
          },
          {
            text: "Nel vocabolario, insieme alle sue 65 lettere",
            mistake: "confonde il vocabolario con la memoria",
            why: "Il vocabolario è un elenco di 65 caratteri: dice quali lettere esistono, senza una sola frase dentro.",
          },
        ],
      },
      deep: [
        "action:lod-zoom",
        "chart:lod.lod-count",
        {
          title: "Quanto pesa la sua memoria",
          text: "209.729 numeri da quattro byte fanno 838.916 byte. Il libro che ha studiato ne occupa 1.115.394.\n\nLa memoria del modello è quindi più piccola del libro: anche volendo, non potrebbe contenerlo parola per parola così com'è scritto.",
        },
      ],
      explore: { link: "view:zoom.detail", mission: "Usa la rotella per passare dai tre rettangoli alle caselle: a che distanza compaiono i primi numeri?" },
    },
    {
      id: "1.4",
      title: "Il viaggio intero in sei mosse",
      minutes: 2.4,
      covers: ["pane:azioni"],
      beats: [
        {
          say: "Torniamo alla frase. L'ultima lettera letta è la «r» {a}: seguiamola. Un computer fa solo conti, quindi la lettera diventa un numero, il suo posto nell'elenco dei 65 caratteri: **56**.",
          scene: { quadro: "il-viaggio", state: { station: "id" }, view: "ingresso" },
          light: ["pacchetto"],
          labels: [{ key: "a", at: "pacchetto", name: "La «r»", note: "numero 56" }],
          truth: "vero",
          alt: "La tessera «r», l'ultima della frase, si stacca dalla fila e si gira: sul retro c'è scritto 56.",
        },
        {
          say: "Il 56 fa da indice: pesca una riga di **64 numeri** {a}. È la scheda della «r», e da qui in poi viaggia lei. Alla riga si aggiunge il posto che la «r» occupa nella frase.",
          scene: { quadro: "il-viaggio", state: { station: "embedding" }, view: "ingresso" },
          light: ["pacchetto"],
          labels: [{ key: "a", at: "pacchetto", name: "La sua scheda", note: "64 numeri" }],
          truth: "vero",
          alt: "La tessera 56 indica una riga in una tabella: la riga si stacca, 64 caselle arancioni e blu, e prende il posto della lettera.",
        },
        {
          say: "Comincia un blocco. Prima mossa: la «r» **guarda indietro** e raccoglie qualcosa dalle lettere già lette {a}. Entra che sa soltanto di essere una «r», esce che sa anche chi ha prima.",
          scene: { quadro: "il-viaggio", state: { station: "attention", block: 1, head: 1 }, view: "blocco" },
          light: ["pacchetto", "passato"],
          labels: [{ key: "a", at: "passato", name: "Le lettere prima" }],
          truth: "vero",
          alt: "Dalle altre 31 schede partono fili verso quella della «r»: il più luminoso, 99,5%, viene dalla «h» subito prima.",
        },
        {
          say: "Seconda mossa: ci **ragiona da sola**, con un conto che vale solo per lei. Poi il blocco dopo ricomincia. Quattro volte: la scheda resta lunga 64, i numeri cambiano.",
          scene: { quadro: "il-viaggio", state: { station: "ffn", block: 3 }, view: "pila" },
          light: ["pacchetto"],
          truth: "vero",
          alt: "La scheda della «r» sale attraverso quattro blocchi uguali. A ogni blocco le sue 64 caselle cambiano colore.",
        },
        {
          say: "In cima la scheda diventa **65 voti**, uno per lettera, e la [[softmax]] li trasforma nelle percentuali di prima {a}. Se ne estrae una: qui è uscita la «o».",
          scene: { quadro: "il-viaggio", state: { station: "sample", seed: 2 }, view: "uscita" },
          light: ["barre"],
          labels: [{ key: "a", at: "barre", name: "e 44,8% · o 21,4%" }],
          truth: "vero",
          alt: "La scheda si apre in 65 barre. Una pallina gira su una ruota divisa secondo le percentuali e si ferma sulla «o».",
        },
        {
          say: "La «o» va in fondo alla frase e si riparte da capo, con una lettera in più da leggere. Ogni testo che vedi scrivere a un'AI di questo tipo nasce così: un pezzetto alla volta.",
          scene: { quadro: "il-viaggio", state: { station: "append" }, view: "intera" },
          light: ["frase"],
          truth: "vero",
          widget: "ancora",
          alt: "La «o» si aggiunge alla frase, che ora dice «what light thro». Il giro ricomincia dal basso.",
        },
      ],
      analogy: {
        say: "È come una pratica che passa di ufficio in ufficio: ognuno legge la cartellina, aggiunge un foglio e la passa avanti.",
        holds: "La cartellina è sempre la stessa e si arricchisce a ogni passaggio.",
        breaks: "In un ufficio qualcuno legge e capisce. Qui ogni passaggio è fatto solo di somme e moltiplicazioni.",
        at: 4,
      },
      takeaway: "Lettera, numero, scheda di 64 numeri, quattro blocchi, 65 voti, una lettera estratta: poi da capo.",
      check: {
        id: "tr.1.4.verifica",
        kind: "check",
        ask: "In che ordine una lettera attraversa il modello?",
        options: [
          {
            text: "Numero, voti, scheda, blocchi",
            mistake: "mette i voti prima di aver elaborato",
            why: "I voti si danno alla fine: prima la scheda deve raccogliere informazioni nei quattro blocchi.",
          },
          {
            text: "Scheda, blocchi, numero, voti",
            mistake: "scambia il numero della lettera con un risultato",
            why: "Il numero è solo il posto della lettera nell'elenco: serve subito, per pescare la scheda giusta.",
          },
          {
            text: "Numero, scheda, blocchi, voti",
            right: true,
            why: "Il numero pesca la scheda, i blocchi la arricchiscono, l'uscita la trasforma in 65 voti.",
          },
        ],
        look: { scene: { quadro: "il-viaggio", state: { station: "append" }, view: "intera" } },
      },
      deep: [
        "action:prompt",
        {
          title: "Perché qui le mosse sono sei e nell'animazione completa ottantuno?",
          text: "L'azione «Prompt» di Esplora mostra ogni operazione di ogni blocco, e poi ricomincia per i caratteri successivi: 81 momenti. Qui i quattro blocchi, che fanno le stesse due mosse, si attraversano insieme.\n\nI capitoli da 2 a 6 aprono queste stazioni una alla volta.",
        },
      ],
      explore: { link: "action:prompt", mission: "Avvia l'animazione completa e ferma la «r» dentro un blocco: quante operazioni riconosci già?" },
    },
  ],
};
