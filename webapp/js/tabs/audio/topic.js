/** Scheda dell'argomento «Audio e musica»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "audio",
  title: "Audio e musica",
  short: "Audio",
  path: "branch",
  question: "Come si trasforma una melodia in token, e i token in una melodia che non esisteva?",
  promise: "Alla fine saprai leggere uno spettrogramma, ridurre un secondo di musica a pochi numeri interi e spiegare come se ne scrive di nuova.",
  goals: [
    "Calcolare quanti numeri servono per un pezzo di suono.",
    "Leggere uno spettrogramma: una nota, le sue armoniche, un silenzio.",
    "Spiegare come un codec riduce il suono correggendo, ogni volta, quello che manca.",
    "Confrontare Whisper e il nostro GPT: chi ascolta e chi scrive.",
  ],
  needs: ["Transformer, capitoli 2, 4 e 6.", "Immagini e video, capitolo 3, solo per la tappa 6.3.", "Un paio di cuffie: qui si ascolta."],
  next: "modern-llm",
  chapters: [
    { id: "1", title: "Il suono è una fila di numeri", question: "Che cosa entra nel computer quando premi play?", minutes: 5, stops: 3, scale: "numbers" },
    { id: "2", title: "Vedere le note", question: "Come si trasforma un'onda in qualcosa che si può leggere?", minutes: 6, stops: 4, scale: "numbers" },
    { id: "3", title: "Fare del suono dei token", question: "Come si riduce un secondo di musica a pochi numeri interi?", minutes: 8, stops: 5, scale: "model" },
    { id: "4", title: "Scrivere musica nuova", question: "Se il suono è una fila di numeri, posso continuarla?", minutes: 7, stops: 4, scale: "frontier" },
    { id: "5", title: "Dal suono alle parole", question: "E se facessi il contrario: ascoltare e scrivere?", minutes: 5, stops: 3, scale: "frontier" },
    { id: "6", title: "Altre strade", question: "Si può generare suono senza andare avanti un pezzo alla volta?", minutes: 10, stops: 6, scale: "frontier" },
  ],
};
