/** Scheda dell'argomento «LLM moderni»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "modern-llm",
  title: "LLM moderni",
  short: "LLM moderni",
  path: "main",
  question: "Che cosa manca al nostro GPT per diventare un modello di oggi?",
  promise: "Alla fine saprai leggere la scheda di un modello vero e riconoscere, pezzo per pezzo, ciò che hai già visto: quasi niente è nuovo, molto è più grande.",
  goals: [
    "Indicare nel blocco moderno i pezzi cambiati rispetto al nostro e dire perché.",
    "Spiegare la KV cache con un conto: quante colonne si calcolano con e senza.",
    "Distinguere, in un Mixture of Experts, i parametri in casa da quelli al lavoro.",
    "Distinguere ciò che fa il modello da ciò che fa il programma intorno.",
  ],
  needs: ["Transformer, capitoli 1-8: è il metro di paragone di ogni tappa.", "Laboratorio, capitolo 2, per la parte sulla cache.", "Meglio in due sedute: capitoli 1-7, poi 8 e 9."],
  next: "inference",
  chapters: [
    { id: "1", title: "Il nostro GPT, in grande", question: "Che cosa resta uguale quando si passa a miliardi di parametri?", minutes: 7, stops: 5, scale: "frontier" },
    { id: "2", title: "Leggere di più, sapere dove si è", question: "Come si passa da 65 lettere a 128.256 pezzi di parola?", minutes: 6, stops: 4, scale: "frontier" },
    { id: "3", title: "Non rifare i conti: la cache", question: "Perché rileggere tutto per aggiungere una parola?", minutes: 8, stops: 5, scale: "frontier" },
    { id: "4", title: "Tanti esperti, pochi al lavoro", question: "Come si hanno 552 miliardi di parametri e se ne usano 16?", minutes: 5, stops: 3, scale: "frontier" },
    { id: "5", title: "Come si addestra davvero", question: "Che cosa succede dopo aver letto Internet?", minutes: 5, stops: 3, scale: "frontier" },
    { id: "6", title: "Far pensare, far agire", question: "Come si passa da «continua la frase» a «risolvi il problema»?", minutes: 7, stops: 4, scale: "frontier" },
    { id: "7", title: "Oltre le parole", question: "E le immagini, gli oggetti, le intenzioni?", minutes: 6, stops: 4, scale: "frontier" },
    { id: "8", title: "Un modello vero, dall'ingresso alla cache", question: "Che cosa si trova aprendo un modello di quest'anno con i pesi pubblici?", minutes: 13, stops: 8, scale: "frontier" },
    { id: "9", title: "Dentro un piano, e fino ai pesi", question: "Come si arriva da quel disegno a un file da 510 GB?", minutes: 14, stops: 8, scale: "frontier" },
  ],
};
