# Formato comune dei fatti

Un modulo di soli dati per argomento (`webapp/js/tabs/<id>/data/<tema>.js`), così ricerca, scena, testo e test leggono la stessa cosa. Chiavi in inglese
come nel resto del codice, testi in italiano. Non inventare altre chiavi.

```js
export const SOURCES = {
  NVDEV: {
    title: "NVIDIA, DeviceInfo/output/h200.txt: proprietà CUDA lette da una H200 vera",
    url: "https://github.com/NVIDIA/trt-samples-for-hackathon-cn/blob/master/cookbook/90-Misc/DeviceInfo/output/h200.txt",
    kind: "primaria",      // primaria | codice | misura | secondaria | calcolo
    read: "letta",         // letta | solo dal riassunto della ricerca
  },
  CALC: { title: "Conti nostri", url: "", kind: "calcolo", read: "letta" },
};

export const FACTS = [
  {
    id: "G03",
    text: "64 warp da 32 = 2.048 thread",
    value: 2048, unit: "thread",
    truth: "misura",                 // i bollini di webapp/docs/contratti.md, "Onestà"
    sources: ["NVDEV"],
  },
  {
    id: "M03",
    text: "1.228,8 GB/s (614,4 per CPU)",
    value: 1228.8, unit: "GB/s",
    truth: "calcolo", formula: "24 moduli × 6.400 MT/s × 8 byte", inputs: ["M01", "M02"],
    sources: ["CALC"],
    confidence: "media",             // solo se non è alta
    date: "2026-12-25",              // solo per ciò che invecchia: prezzi, modelli più recenti, prodotti in vendita
    note: "Teorica: la banda misurata è circa l'80%.",     // discrepanze, limiti, che cosa non è pubblico
  },
];
```

## Regole del formato

- `value` è un numero quando il dato è un numero (o un elenco di numeri), `unit` sta a parte, `text` è la frase già in italiano da mostrare.
- Un intervallo è un elenco di due numeri più una `note` che lo dice, non la stringa "280-480".
- **Una voce di `SOURCES`, una fonte.** Tre testate riunite in una voce sola nascondono la domanda che conta: concordano perché hanno misurato, o perché si
  sono copiate?
- L'id non cambia più dopo il primo uso: lo citano testi, scene e test.
- `truth` è ciò che vede lo studente e si sceglie con la tabella della skill; non si ricava da `kind`: una misura letta sulla scheda di chi vende resta `dichiarato`.

## Test da tenere accanto al modulo

```js
const ids = new Set(FACTS.map((f) => f.id));
const onlySummary = (f) => f.sources.length === 1 && SOURCES[f.sources[0]].read !== "letta";
const problems = FACTS.flatMap((f) => [
  !(f.truth in TRUTH) && "bollino sconosciuto",                    // TRUTH: webapp/js/core/lesson/truth.js
  !(f.sources?.length && f.sources.every((id) => id in SOURCES)) && "fonte mancante",
  f.truth === "calcolo" && !(f.formula && f.inputs?.every((id) => ids.has(id))) && "conto non ricostruibile",
  !f.confidence && f.sources?.every((id) => id in SOURCES) && onlySummary(f) && "certezza alta con un solo riassunto",
].filter(Boolean).map((why) => `${f.id}: ${why}`));
assert.deepEqual(problems, []);
assert.equal(ids.size, FACTS.length, "id ripetuti");
```

## Da una ricerca al formato

Le ricerche del progetto (`webapp/docs/ricerca/`) hanno chiavi italiane: `testo` → `text`, `valore` → `value`, `unita` → `unit`, `fonti` → `sources`, `nota` → `note`, `certezza` → `confidence`,
`come_letta` → `read`; le maiuscole di Jev (DICHIARATO, MISURATO, DEDOTTO, RIPRODOTTO, CALCOLO NOSTRO) diventano `truth`. La conversione la fa uno script usa e getta, non si ricopia a mano: il test qui
sopra dice che cosa manca.
