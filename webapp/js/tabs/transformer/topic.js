/** Scheda dell'argomento «Transformer»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "transformer",
  title: "Transformer",
  short: "Transformer",
  path: "main",
  question: "Dopo «ROMEO: But, soft! what light thr…» quale lettera viene? E come fa a deciderlo un mucchio di numeri?",
  promise: "Alla fine saprai seguire una lettera dal testo alla previsione, stazione per stazione, e dire chi ha scelto i numeri che la decidono.",
  goals: [
    "Raccontare in ordine le sette stazioni che una lettera attraversa e che cosa diventa in ognuna.",
    "Spiegare query, key e value con parole tue e calcolare a mano una media pesata.",
    "Dire a che cosa servono posizioni, attention, feed-forward e residuo prevedendo che cosa peggiora se li togli.",
    "Distinguere il training, in cui i pesi cambiano, dall'uso del modello, in cui restano fermi.",
  ],
  needs: [
    "Python di base: liste, funzioni, cicli.",
    "Somme, moltiplicazioni e percentuali.",
    "Non servono algebra lineare, derivate o machine learning.",
  ],
  next: "lab",
  chapters: [
    { id: "1", title: "Il gioco della prossima lettera", question: "Come si indovina la lettera che viene dopo?", minutes: 6, stops: 4, scale: "text" },
    { id: "2", title: "Dalle lettere ai numeri", question: "Un computer fa solo conti: come gli do una lettera?", minutes: 7, stops: 5, scale: "model" },
    { id: "3", title: "Perché guardarsi indietro", question: "Basta l'ultima lettera per indovinare la prossima?", minutes: 6, stops: 4, scale: "model" },
    { id: "4", title: "L'attention, una head alla volta", question: "Come sceglie ogni lettera chi ascoltare?", minutes: 10, stops: 6, scale: "model" },
    { id: "5", title: "Il resto del blocco", question: "Dopo aver ascoltato gli altri, che cosa fa una lettera?", minutes: 9, stops: 6, scale: "model" },
    { id: "6", title: "Dal vettore alla lettera", question: "Come si torna da 64 numeri a una lettera?", minutes: 8, stops: 5, scale: "model" },
    { id: "7", title: "Come ha imparato", question: "Chi ha scelto questi 209.729 numeri?", minutes: 10, stops: 6, scale: "numbers" },
    { id: "8", title: "I numeri del modello", question: "Dove sta quello che ha imparato?", minutes: 9, stops: 5, scale: "numbers" },
    { id: "9", title: "Che cosa legge un assistente vero", question: "Il nostro GPT completa Shakespeare. Che cosa cambia quando risponde a te?", minutes: 9, stops: 6, scale: "frontier" },
  ],
};
