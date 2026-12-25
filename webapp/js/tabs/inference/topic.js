/** Scheda dell'argomento «Inferenza dalla A alla Z»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "inference",
  title: "Inferenza dalla A alla Z",
  short: "Inferenza",
  path: "main",
  question: "La stessa lettera «o»: che cosa succede, fisicamente, dentro la macchina?",
  promise: "Alla fine saprai raccontare il viaggio di una parola dalla presa di corrente al transistor, e perché quasi tutto il tempo se ne va a spostare numeri, non a calcolarli.",
  goals: [
    "Dire che cosa fanno CPU, RAM, GPU e alimentatori mentre un modello risponde.",
    "Spiegare perché la prima parola si fa aspettare e le altre corrono.",
    "Scendere dalla scheda al transistor dicendo che cosa si incontra a ogni scala.",
    "Rifare una moltiplicazione con le porte di un chip, bit per bit.",
  ],
  needs: [
    "Transformer, capitolo 6, per sapere da dove arriva la «o».",
    "LLM moderni, capitolo 3 (la cache), per i capitoli 3 e 5.",
    "Nessuna elettronica: i circuiti partono da un interruttore.",
  ],
  next: "future",
  chapters: [
    { id: "1", title: "La macchina", question: "Che cosa c'è dentro un server che risponde?", minutes: 11, stops: 6, scale: "machine" },
    { id: "2", title: "Le strade dei dati", question: "Da dove passano i numeri, e quanto in fretta?", minutes: 7, stops: 4, scale: "machine" },
    { id: "3", title: "Arriva una domanda", question: "Che cosa succede nei primi millesimi di secondo?", minutes: 10, stops: 6, scale: "machine" },
    { id: "4", title: "Dentro la GPU", question: "Che cosa c'è sotto il coperchio?", minutes: 11, stops: 6, scale: "silicon" },
    { id: "5", title: "Leggere e scrivere", question: "Perché la prima parola si fa aspettare e le altre corrono?", minutes: 11, stops: 6, scale: "machine" },
    { id: "6", title: "Una sola moltiplicazione", question: "Come fa un pezzo di sabbia a moltiplicare?", minutes: 14, stops: 8, scale: "silicon" },
    { id: "7", title: "Dentro la RAM", question: "Dove abita, fisicamente, un numero?", minutes: 12, stops: 7, scale: "silicon" },
    { id: "8", title: "Dentro la CPU", question: "Perché non basta la CPU? E perché non basta la GPU?", minutes: 7, stops: 4, scale: "silicon" },
    { id: "9", title: "Una memoria sola?", question: "Che cosa cambia se CPU e GPU usano la stessa memoria?", minutes: 10, stops: 6, scale: "machine" },
    { id: "10", title: "Il viaggio intero", question: "Sai rimontare tutto, dalla presa al transistor e ritorno?", minutes: 6, stops: 3, scale: "machine" },
  ],
};
