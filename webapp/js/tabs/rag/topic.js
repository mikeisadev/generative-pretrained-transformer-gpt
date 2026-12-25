/** Scheda dell'argomento «Database vettoriale (RAG)»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "rag",
  title: "Database vettoriale (RAG)",
  short: "RAG",
  path: "branch",
  question: "Come fa un chatbot a rispondere sui documenti della tua azienda, che non ha mai letto?",
  promise: "Alla fine saprai raccontare tutta la catena, dal PDF al pezzo giusto e dal pezzo giusto alla risposta con la fonte, e trovare l'anello che si è rotto.",
  goals: [
    "Separare ciò che si fa una volta per documento da ciò che si fa a ogni domanda.",
    "Spiegare che cosa misura la similarità del coseno e calcolarla su due vettori.",
    "Raccontare la ricerca HNSW come un viaggio e dire che cosa si perde in cambio della velocità.",
    "Riconoscere un ordine nascosto in un documento e dire perché una difesa sola non basta.",
  ],
  needs: ["Transformer, capitoli 1, 2 e 6: token, vettori, una parola alla volta.", "Java e Spring non servono: il codice del corso è in «Approfondisci»."],
  next: "modern-llm",
  chapters: [
    { id: "1", title: "Cercare per significato", question: "Perché la ricerca per parole non basta?", minutes: 6, stops: 4, scale: "text" },
    { id: "2", title: "Preparare i documenti", question: "Che cosa succede a un PDF prima di diventare cercabile?", minutes: 6, stops: 4, scale: "text" },
    { id: "3", title: "Dal testo a un punto nello spazio", question: "Come si misura quanto due testi si somigliano?", minutes: 8, stops: 5, scale: "numbers" },
    { id: "4", title: "Trovare in fretta: l'indice", question: "Se ho un milione di pezzi, li controllo tutti?", minutes: 9, stops: 5, scale: "numbers" },
    { id: "5", title: "Scegliere e scrivere il prompt", question: "Quali pezzi diamo al modello, e come glieli presentiamo?", minutes: 6, stops: 4, scale: "text" },
    { id: "6", title: "La risposta", question: "Che cosa fa il modello con quei pezzi?", minutes: 5, stops: 3, scale: "frontier" },
    { id: "7", title: "Quando un documento mente", question: "E se dentro un PDF ci fosse un ordine per il chatbot?", minutes: 7, stops: 4, scale: "text" },
  ],
};
