/** Scheda dell'argomento «Immagini e video»: campi e regole in docs/contratti.md §11. Solo dati. */
export const topic = {
  id: "diffusion",
  title: "Immagini e video",
  short: "Immagini",
  path: "branch",
  question: "Come fa un'immagine a nascere dal rumore di un televisore senza segnale?",
  promise: "Alla fine saprai dire perché si impara a togliere il rumore aggiungendolo, e che cosa fa la tua frase a ogni passo.",
  goals: [
    "Dire quanta immagine e quanto rumore ci sono a un dato passo leggendo due pesi.",
    "Dire che cosa indovina la rete durante il training e qual è la risposta giusta.",
    "Mettere in ordine le stazioni di Stable Diffusion e dire in quali entra il testo.",
    "Spiegare perché un video non si genera un fotogramma alla volta.",
  ],
  needs: ["Transformer, capitolo 4 (attention) e capitolo 7 (loss e gradiente).", "Nessuna formula: le due che ci sono arrivano dopo averle viste muoversi."],
  next: "audio",
  chapters: [
    { id: "1", title: "Rovinare un'immagine", question: "Come si insegna a togliere il rumore a chi non l'ha mai visto?", minutes: 6, stops: 4, scale: "numbers" },
    { id: "2", title: "Imparare a togliere il rumore", question: "Che cosa deve indovinare la rete, esattamente?", minutes: 6, stops: 4, scale: "model" },
    { id: "3", title: "Dal rumore all'immagine", question: "Perché da un disordine casuale esce proprio quello che ho chiesto?", minutes: 8, stops: 5, scale: "model" },
    { id: "4", title: "La macchina intera: Stable Diffusion", question: "Che pezzi servono tra la frase e l'immagine?", minutes: 6, stops: 4, scale: "frontier" },
    { id: "5", title: "Dentro il denoiser: la U-Net", question: "Come fa una rete a guardare da lontano e da vicino insieme?", minutes: 6, stops: 4, scale: "frontier" },
    { id: "6", title: "Il transformer entra nelle immagini", question: "Si può buttare via la U-Net e usare quello che conosci già?", minutes: 5, stops: 3, scale: "frontier" },
    { id: "7", title: "Il video", question: "Come si tiene fermo un faro per sedici fotogrammi?", minutes: 10, stops: 6, scale: "frontier" },
  ],
};
