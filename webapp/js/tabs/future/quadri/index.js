/**
 * I quadri di «Oltre il transformer»: le architetture candidate per i prossimi LLM, e Jev.
 * `catalog` li descrive a Esplora e alla ricerca; `quadri` carica il file di un quadro la prima volta che si apre.
 */
export const catalog = [
  // Cinque abitudini costose, il quaderno infinito
  { id: "cinque-spie", title: "La torre con cinque spie", summary: "Le cinque abitudini che costano al transformer, con i contatori veri.", keywords: ["limiti", "costo"] },
  { id: "calendario", title: "Chi è già cambiato", summary: "I modelli aperti degli ultimi mesi: quanti usano ancora solo attention piena.", keywords: ["2026", "modelli aperti"] },
  { id: "lavagna", title: "La lavagna con la gomma", summary: "Uno stato di misura fissa che si legge, si corregge e si riscrive.", keywords: ["deltanet", "mamba", "linear attention"] },
  { id: "rubrica", title: "Cerca nella rubrica", summary: "Quante coppie ricorda uno stato fisso, e quante un archivio.", keywords: ["memoria", "recall"] },
  { id: "bibliotecario", title: "Il bibliotecario", summary: "Attention sparsa: rileggere solo le lettere che servono.", keywords: ["sparse attention", "indexer"] },
  { id: "torri-ibride", title: "Le torri vere", summary: "Strati lavagna e strati bibliotecario nei modelli di oggi.", keywords: ["ibridi", "qwen", "kimi", "glm"] },
  // Lo stesso tempo per ogni parola
  { id: "torre-ripiegata", title: "La torre che si ripiega", summary: "Gli stessi piani, percorsi più volte.", keywords: ["loop", "looped transformer"] },
  { id: "giri", title: "Quanti giri?", summary: "Un modello vero che ripassa sui suoi blocchi: quando aiuta e quando no.", keywords: ["ricorsione", "profondità"] },
  { id: "sudoku", title: "Brutta e bella copia", summary: "Un modello minuscolo che corregge la sua griglia passo dopo passo.", keywords: ["trm", "tiny recursive model"] },
  { id: "corsie", title: "Le quattro corsie", summary: "La strada residua si divide in corsie, e gli scambi hanno una regola.", keywords: ["hyper-connections", "sinkhorn"] },
  { id: "neuroni-a-tempo", title: "Neuroni che battono insieme", summary: "Sessantaquattro neuroni con una piccola memoria a testa.", keywords: ["ctm", "continuous thought machine"] },
  // Jev
  { id: "una-lettura", title: "Una lettura, tutte le risposte", summary: "Centoundici passaggi per scrivere, uno per decidere.", keywords: ["jev", "system one", "typesafe"] },
  { id: "domande-jev", title: "Quattro tipi di domanda", summary: "Sì o no, una tra tante, un voto, un riquadro.", keywords: ["noul", "choice", "score", "box"] },
  { id: "dentro-jev", title: "Dentro Jev, neurone per neurone", summary: "Due architetture possibili, con un mini-modello vero al posto di quello segreto.", keywords: ["jev", "maschera a blocchi", "encoder"] },
  { id: "premi", title: "Conviene dire la verità", summary: "Un premio che si vince solo dichiarando la probabilità giusta.", keywords: ["rlcd", "brier", "scoring rule"] },
  { id: "calibrazione", title: "Il dado", summary: "Quanto spesso ha ragione chi dice «sono sicuro all'80%».", keywords: ["ece", "affidabilità"] },
  // A matita, tutta la pagina insieme
  { id: "maschere", title: "Il triangolo, la scala, il quadrato", summary: "Chi può guardare chi: la differenza tra scrivere a penna e a matita.", keywords: ["maschera causale", "block diffusion"] },
  { id: "foglio-coperto", title: "Il foglio coperto", summary: "Centoventotto tessere che si scoprono dalle più sicure.", keywords: ["diffusione", "masked diffusion"] },
  { id: "gara-diffusione", title: "La gara in moviola", summary: "Più veloce, ma a quale prezzo: i numeri dei due contendenti.", keywords: ["diffusiongemma", "velocità"] },
  // Tutto a memoria
  { id: "schedario", title: "Lo schedario delle parole", summary: "Una tabella che risponde senza calcolare.", keywords: ["engram", "hash", "n-gram"] },
  { id: "sorpresa", title: "La memoria che si scrive mentre leggi", summary: "Quando qualcosa sorprende, i pesi cambiano sul momento.", keywords: ["titans", "test-time training"] },
  // Il mondo visto dai libri
  { id: "forbice", title: "La forbice che impara", summary: "Il testo si taglia dove il modello resta sorpreso.", keywords: ["byte", "tokenizer", "blt"] },
  { id: "due-torri", title: "Predire il significato", summary: "Un allievo, un maestro lento e un ponte stretto.", keywords: ["jepa"] },
  { id: "nuvola", title: "La nuvola che collassa", summary: "Il modo più facile di avere sempre ragione, e come si impedisce.", keywords: ["collasso", "sigreg"] },
  { id: "due-stanze", title: "Pensare prima di muoversi", summary: "Un piccolo modello del mondo che prova centoventotto futuri.", keywords: ["world model", "pianificazione"] },
  { id: "stenografia", title: "Quattro lettere in una freccia", summary: "Scrivere un pezzo di frase per volta invece di una lettera.", keywords: ["calm", "autoencoder"] },
  // Chi entrerà davvero
  { id: "gara-pari", title: "La gara alla pari", summary: "Stesso calcolo, stessi dati: chi vince davvero.", keywords: ["confronto", "nexttransformer"] },
  { id: "ricetta", title: "La ricetta comune", summary: "Chi ha cambiato quale pezzo, modello per modello.", keywords: ["modelli", "architetture"] },
  { id: "monta", title: "Monta il prossimo LLM", summary: "Scegli un pezzo per ogni organo e guarda che cosa cambia.", keywords: ["costruisci", "progetta"] },
  { id: "scommesse", title: "Scommetti", summary: "La tua previsione su ogni idea, poi la nostra con le prove.", keywords: ["futuro", "previsioni"] },
];

export const quadri = Object.fromEntries(catalog.map(({ id }) => [id, () => import(`./${id}.js`)]));
