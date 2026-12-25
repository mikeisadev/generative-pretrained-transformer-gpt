/** Scheda dell'argomento «Laboratorio pesi»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "lab",
  title: "Laboratorio pesi",
  short: "Pesi",
  path: "main",
  question: "Se apro il modello e leggo i suoi numeri, che cosa vedo? E se ne cambio qualcuno, migliora?",
  promise: "Alla fine saprai rifare a mano i conti del modello, capire come si corregge un peso e confrontare due modelli senza barare.",
  goals: [
    "Trovare una tabella dal suo nome PyTorch e dire che cosa sono righe e colonne.",
    "Calcolare a mano un numero di x · Wᵀ.",
    "Prevedere da che parte si sposta un peso guardando il suo gradiente.",
    "Fare un esperimento intero: modificare, riaddestrare, esportare, confrontare.",
  ],
  needs: ["Transformer, capitoli 1-6; il capitolo 7 per la parte sul training.", "Python di base. Il terminale serve solo nel capitolo 7."],
  next: "modern-llm",
  chapters: [
    { id: "1", title: "Il modello smontato come il codice", question: "Se apro il file dei pesi, che cosa trovo?", minutes: 8, stops: 5, scale: "numbers" },
    { id: "2", title: "Il mattone di tutto: x · Wᵀ", question: "Che conto fa, davvero, una rete neurale?", minutes: 6, stops: 4, scale: "numbers" },
    { id: "3", title: "L'attention con i numeri veri", question: "Posso rifare a mano un punteggio di attention?", minutes: 11, stops: 7, scale: "numbers" },
    { id: "4", title: "Normalizzare, accendere, prevedere", question: "Che cosa succede tra l'attention e la lettera?", minutes: 9, stops: 6, scale: "numbers" },
    { id: "5", title: "Come si corregge un peso", question: "Come fa a sapere quale numero spostare, e da che parte?", minutes: 12, stops: 7, scale: "numbers" },
    { id: "6", title: "Confrontare due modelli", question: "Come si dice, onestamente, quale dei due è meglio?", minutes: 10, stops: 6, scale: "numbers" },
    { id: "7", title: "Il tuo esperimento", question: "Se cambio una riga del modello, migliora?", minutes: 11, stops: 7, scale: "numbers" },
  ],
};
