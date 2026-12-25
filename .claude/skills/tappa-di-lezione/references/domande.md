# Scrivere una buona domanda

Indice: [com'è fatta](#comè-fatta) · [esempio completo](#esempio-completo) · [altri esempi](#altri-esempi) ·
[coppie che si confondono](#coppie-che-si-confondono)

## Com'è fatta

1. Punta all'idea della tappa, non a una cifra o a una parola del testo.
2. Si capisce senza leggere le opzioni: è una domanda completa, senza negazioni, al massimo 30 parole.
3. La **previsione** si affronta con il buon senso; la **verifica** porta un caso nuovo.
4. Tre opzioni, una giusta, della stessa forma e lunghezza.
5. Ogni opzione sbagliata è un errore che uno studente farebbe davvero (`mistake` lo nomina). Se si scarta senza pensare, riscrivila.
6. Ogni opzione ha la sua spiegazione (`why`): perché sembrava giusta → che cosa succede → la risposta corretta, che è l'ultima cosa che si legge.
7. `look` porta nel punto della scena dove la risposta si vede.

Dire solo "giusto" o "sbagliato" non insegna quasi nulla; spiegare il perché sì. È la parte che vale il tempo di scrittura.

## Esempio completo

La previsione della tappa sulla KV cache, nel formato di `webapp/docs/contratti.md`:

```js
{
  id: "llm.3.2.previsione", kind: "predict",
  ask: "Il modello ha scritto dieci parole. Per scrivere l'undicesima, quante ne deve far passare nella rete?",
  options: [
    { text: "Tutte e dieci", mistake: "crede che i conti di prima si buttino",
      why: "Senza cache succede proprio questo, e ogni parola costa più della precedente. Ma i conti delle parole già passate danno sempre lo stesso risultato: basta conservarli. Nella rete passa solo l'ultima." },
    { text: "Solo l'ultima", right: true,
      why: "Le prime nove hanno già lasciato i loro biglietti, che restano uguali. Si calcola la coppia della parola appena scritta e si rileggono le altre." },
    { text: "Nessuna", mistake: "crede che basti rileggere",
      why: "Rileggere basta per le prime nove. La decima è appena stata scritta: nessuno ha ancora calcolato la sua coppia. Nella rete passa solo l'ultima." },
  ],
  look: { scene: { quadro: "cache-kv", state: { tokens: 10, compare: true } }, light: ["confronto"] },
}
```

L'`id` finisce con la tappa e il tipo (`3.2.previsione`, `3.2.verifica`): è la chiave delle risposte salvate nel browser, quindi se la tappa cambia numero cambia anche lui.

Misure e campi obbligatori li controlla il test delle lezioni. Quello che non può controllare: che le due sbagliate siano **errori veri**, e che la
risposta alla previsione compaia davvero in una battuta della stessa tappa.

## Altri esempi

**Previsione (inferenza).** "Una H200 può fare 989 mila miliardi di operazioni al secondo. Con un solo utente, mentre scrive la
risposta, quanta di questa potenza usa?" Quasi tutta · Circa la metà · **Meno dell'1%**. Spiegazione della giusta: "Lo 0,49%.
Per ogni token rilegge 15 GB di pesi: ci vogliono almeno 3,1 ms, mentre i conti da soli durano circa 0,015 ms."
(Llama 3.1 8B in BF16, conto nostro: nel tab i numeri si leggono dai fatti, con la skill `fatti-e-fonti`.)

**Verifica (MoE).** "Due modelli hanno lo stesso numero di pesi. Il secondo è un MoE e per ogni token usa 2 esperti su 8. Che
cosa cambia mentre genera?" **Fa meno calcoli per ogni token** · Occupa meno memoria sulla GPU · Legge meno parole alla volta.
La seconda è l'errore più comune: il prossimo token può scegliere altri esperti, quindi i pesi restano caricati tutti.

**Da rifare.** "Qual è la funzione della softmax? A) normalizza i punteggi in modo che siano positivi e sommino a 1; B) è un
ottimizzatore; C) tutte le precedenti." Chiede una definizione, la giusta è la più lunga, B si scarta da sola, C non ha senso.

## Coppie che si confondono

Utili per la verifica e per il ripasso, dopo che ciascun concetto ha avuto la sua tappa: prefill e decode; banda e latenza;
HBM, DDR5 e SRAM; parametri totali e attivi; peso e attivazione; embedding del token ed embedding del RAG; temperatura e
top-p; loss e accuratezza; dichiarato e dedotto.
