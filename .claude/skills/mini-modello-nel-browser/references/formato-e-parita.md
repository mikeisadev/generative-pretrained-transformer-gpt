# Formato dei pesi e prova di parità

Indice: [dal modulo Python ai file](#dal-modulo-python-ai-file) · [lettura nel browser](#lettura-nel-browser) · [prova di parità](#prova-di-parità) ·
[misurare senza ingannarsi](#misurare-senza-ingannarsi)

## Dal modulo Python ai file

Il contratto è nei commenti di `gpt/frontier/bundle.py` (che cosa c'è nei file) e di `gpt/frontier/command.py` (come si arriva lì): leggili prima di scrivere il modulo.

```python
# gpt/frontier/<idea>.py, in fondo
MINI = MiniModel(id="<id>", title="…", default_steps=…, train=train, measure=measure, export=export)

if __name__ == "__main__":
    run(MINI)
```

| Comando | Che cosa fa |
|---|---|
| `python -m gpt.frontier.<idea>` | addestra, misura, scrive `<id>.json` e `<id>.bin` in `webapp/data/future/` e i casi di riferimento in `webapp/tests/data/future/` |
| `… --steps 20 --out <cartella di prova> --reference <cartella di prova>` | giro breve per controllare che tutto fili, senza toccare i file versionati |
| `… --save pesi.pt`, poi `… --weights pesi.pt` | rifà misura ed esportazione senza riaddestrare |

`export` restituisce tensori, configurazione e `reference`: gli ingressi e **tutte le attivazioni che la scena disegna**, non solo l'uscita. Valori non finiti e numeri che non
entrano nel tipo scelto vengono rifiutati: `-Infinity` nei punteggi mascherati si registra come maschera, non come numero.

## Lettura nel browser

`loadBundle(id)` di `webapp/js/tabs/future/model/bundle.js` controlla il manifesto e restituisce `{ config, results, provenance, tensors, shapes }`. In Node si passano due
caricatori che leggono dal disco. `results` è la fonte dei numeri mostrati.

## Prova di parità

Il riferimento lo scrive Python una volta; il test in Node rifà gli stessi conti e confronta, senza bisogno di PyTorch:

```js
// webapp/tests/future-<idea>.test.mjs
const bundle = await loadBundle("<id>", { base, loadJson, loadBuffer });          // legge i file versionati
for (const { input, activations } of reference.cases) {
  const got = forward(bundle, input);
  for (const [name, expected] of Object.entries(activations)) assertClose(got[name], expected, name);      // in ordine di calcolo
}
```

- **Tolleranza**: nel GPT del corso le differenze vere stanno tra 3e-7 e 2e-5. Una soglia di 1e-4 lascia passare gli arrotondamenti; 1e-3 è già un errore. Il riferimento ha
  7 cifre significative: per valori grandi la tolleranza è relativa.
- **Casi che trovano gli errori veri**: un solo elemento, lunghezza massima, input ripetuto, input fuori misura, valori mascherati.
- **Se fallisce**, la prima attivazione che diverge in ordine di calcolo indica il punto. Circa 1e-3: quasi sempre un epsilon o una variante di GELU. Differenze grandi: una
  matrice trasposta, un offset letto con l'unità sbagliata.

Il GPT del corso usa lo schema più vecchio, in cui è pytest a lanciare Node: `tests/test_js_engine.py` con `webapp/tests/engine_fixture.mjs`.

## Misurare senza ingannarsi

- Stesso numero di parametri e stesso tempo di calcolo per il termine di paragone.
- Dati di prova mai visti in training, e quanti sono.
- Tre semi se la differenza è piccola: si mostra l'intervallo, non il migliore.
- Comando, seme e passi restano in `provenance`, accanto ai pesi: è la fonte del numero mostrato.
