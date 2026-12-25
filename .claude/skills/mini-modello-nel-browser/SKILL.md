---
name: mini-modello-nel-browser
description: Percorso per portare nel browser un modello piccolo ma vero, cioè addestrarlo in Python con PyTorch, esportare pesi e metadati, rifare il calcolo in JavaScript e provare che i numeri coincidono. Usala quando una lezione o una scena deve mostrare pesi, attivazioni o previsioni calcolate davvero (attention, MoE, state space come Mamba, diffusione di testo, memoria, teste tipizzate alla Jev), quando si toccano webapp/js/engine, gpt/export.py o webapp/data, quando i numeri nel browser non coincidono con PyTorch, e quando viene la tentazione di inventare valori "plausibili". Non serve per i fatti su modelli e hardware altrui (fatti-e-fonti).
---

# Mini-modello nel browser

Un numero vero, anche piccolo, insegna più di uno verosimile: lo studente può toccarlo, cambiarlo e vedere che cosa succede.

## 1. Serve davvero?

Scrivi che cosa vedrà lo studente che una simulazione non può dare: di solito un comportamento che *emerge* (un esperto che si
specializza, un errore che si corregge al secondo giro, una calibrazione che migliora). Se non c'è, fai uno schema con il suo
bollino (`schema`, `simulazione`): costa un decimo.

## 2. Taglia

| | Riferimento |
|---|---|
| il nostro GPT | 209.729 parametri, 839 KB in float32, 419 KB in float16 |
| bersaglio per un mini-modello | fino a circa 250.000 parametri e 500 KB di file |
| training | minuti su CPU, ripetibile con un comando |
| calcolo nel browser | sotto un fotogramma, oppure a pezzi o in un Worker senza bloccare la scena |
| quanto basta poco | nei prototipi di dicembre 2026: 1.645 parametri per una memoria che impara mentre legge, 58.321 per un risolutore ricorsivo di sudoku 6×6, 207.745 per la diffusione di testo |

Per restare piccoli si riduce il compito prima della rete: sudoku 4×4, sequenze sintetiche, vocabolario a caratteri.

## 3. Procedura

Il formato dei file, il training ripetibile e la riga di comando **esistono già** in `gpt/frontier/`: qui si scrive solo l'idea nuova.

1. **Codice Python** in `gpt/frontier/<idea>.py`, un'idea per modulo: è materiale didattico, non un prototipo. Riusa i pezzi di `gpt/`.
2. **Test Python** di forma, maschera e perdita iniziale prima di addestrare.
3. **Descrivilo con `MiniModel`** (`gpt/frontier/command.py`): `train`, `measure`, `export`. Seme, passi, secondi e versione li registra lui.
4. **`measure` risponde alla domanda dello studente**, con un termine di paragone onesto (stesso numero di pesi, stesso tempo): la pagina mostra quei numeri, nessuno li ricopia.
5. **Calcolo in JavaScript**, modulo puro senza DOM e senza three.js, che restituisce anche le attivazioni intermedie che la scena disegna.
6. **Prova di parità** con i casi che Python ha registrato, attivazione per attivazione: [references/formato-e-parita.md](references/formato-e-parita.md). Finché non passa, i
   numeri non vanno in scena.
7. **In scena** come quadro, bollino `vero` (solo dopo il punto 6) e la scala dichiarata: "questo modello ha N parametri, quello del paper M".

Finito quando la prova di parità passa sui pesi versionati e un comando solo rigenera tutto da zero.

## 4. Il risultato si racconta com'è

Dì sempre **con quale metro**: il nostro modello a giri vince a parità di parametri (1,919 contro 1,940) e perde a parità di calcolo (contro 1,804). Sono veri tutti e due.

Se il mini-modello non batte il termine di paragone, lo studente deve saperlo: "con N parametri il vantaggio non si vede; nel paper compare
da M in su". Un risultato negativo misurato bene è una tappa ottima, un grafico aggiustato no.

## 5. Trappole

- **Epsilon e varianti**: LayerNorm usa 1e-5, GELU esiste esatta e approssimata, la varianza può essere corretta o no. Sono la causa più frequente
  di differenze intorno al millesimo.
- **Due formati, due modi di contare**: in `weights.json` (il GPT del corso) `offset` è in numero di valori, nei mini-modelli è in byte. Scambiarli dà numeri credibili e
  sbagliati: i file si leggono solo con `loadBundle` o con il lettore del motore, mai a mano.
- **`-Infinity`** non esiste in JSON: l'esportazione lo rifiuta, `JSON.stringify` lo trasforma in `null`. Si registra la maschera, non il punteggio mascherato.
- **float16** basta per disegnare, non sempre per calcolare: la parità si prova con lo stesso tipo che userà il browser.
- **Il compito è così piccolo che il modello l'ha visto tutto.** I sudoku 6×6 completi essenzialmente diversi sono 49, le sequenze di 8 bit 256: per parlare di
  generalizzazione si tengono da parte intere classi, non campioni. Altrimenti si dice "mostra il calcolo, non la generalizzazione".
- **Togliere la maschera causale toglie anche l'ordine**: con le posizioni assolute del nostro GPT la diffusione di testo dopo 1.000 passi
  conosceva solo la frequenza delle lettere; con RoPE imparava già dopo 250.
- **Interi oltre 2⁵³** (hash, seme): in JavaScript perdono cifre. `BigInt`, o moltiplicatori più piccoli.
- **Semi**: CPU, CUDA e MPS danno pesi diversi. Si versiona il risultato, non si promette di ritrovarlo identico altrove.
- **Thread**: su una macchina carica `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, o un test da un secondo ne impiega settanta.
- **File binari in git**: `.gitattributes` accanto ai dati, o la conversione degli a capo li rovina.

## 6. Controlli

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_frontier_bundle.py tests/test_js_engine.py -q
node --test webapp/tests/future-bundle.test.mjs webapp/tests/engine.test.mjs
```

più i due test del tuo modello: `tests/test_frontier_<idea>.py` e `webapp/tests/future-<idea>.test.mjs`. Poi apri il manifesto e rileggi `provenance`: comando, seme e passi devono
essere quelli del training vero, anche quando i pesi arrivano da `--weights`.
