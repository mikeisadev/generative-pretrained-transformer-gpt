/** Scheda dell'argomento «Oltre il transformer»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "future",
  title: "Oltre il transformer",
  short: "Oltre",
  path: "main",
  question: "Il transformer rilegge tutto, dedica a ogni parola lo stesso tempo e scrive una parola per volta. Quale di queste abitudini si può togliere?",
  promise: "Alla fine saprai dire, per ogni nuova architettura, quale limite toglie, che cosa costa e se è già nei modelli veri. E avrai visto decidere un modello come Jev, neurone per neurone.",
  goals: [
    "Riconoscere i cinque limiti del transformer e misurarli sul nostro GPT.",
    "Spiegare come decide un modello che non scrive, e che cosa di Jev è pubblico e che cosa no.",
    "Leggere un annuncio distinguendo ciò che è dichiarato da ciò che è misurato.",
    "Scegliere i pezzi del prossimo LLM sapendo che cosa costa ognuno.",
  ],
  needs: [
    "Transformer, capitoli 1-8.",
    "LLM moderni, capitoli 3 e 4: la cache e gli esperti.",
    "Aiuta Inferenza, capitolo 2: spiega perché tutti inseguono la memoria.",
  ],
  next: null,
  chapters: [
    { id: "1", title: "Cinque abitudini costose", question: "Che cosa c'è da migliorare in un transformer?", minutes: 4, stops: 2, scale: "frontier" },
    { id: "2", title: "Il quaderno infinito", question: "Si può ricordare senza rileggere tutto?", minutes: 12, stops: 6, scale: "model" },
    { id: "3", title: "Lo stesso tempo per ogni parola", question: "Si può pensare di più senza diventare più grandi?", minutes: 10, stops: 5, scale: "model" },
    { id: "4", title: "Jev: decidere senza scrivere", question: "E se il modello non dovesse scrivere niente?", minutes: 20, stops: 10, scale: "model" },
    { id: "5", title: "A penna, una parola per volta", question: "E se scrivesse a matita, tutta la pagina insieme?", minutes: 8, stops: 4, scale: "model" },
    { id: "6", title: "Tutto a memoria", question: "Si può sapere senza calcolare, e imparare mentre si legge?", minutes: 8, stops: 4, scale: "model" },
    { id: "7", title: "Il mondo visto dai libri", question: "E se non prevedesse parole?", minutes: 8, stops: 4, scale: "model" },
    { id: "8", title: "Chi entrerà davvero", question: "Come si sceglie tra dieci buone idee?", minutes: 8, stops: 4, scale: "frontier" },
  ],
};
