/**
 * Vocabolario della rete neurale orizzontale: ruoli delle sezioni, schemi dei collegamenti e colori.
 * Modulo di soli dati (niente three.js né DOM): lo usano la validazione, la scena, la legenda e i test.
 *
 * Colori dei ruoli: quelli già in uso nel tab Transformer (KIND_COLORS di views/archLevels.js) per i
 * ruoli in comune, così la stessa rete ha gli stessi colori nella disposizione "A righe" e in quella
 * orizzontale; i ruoli nuovi sono stati scelti con il validatore della skill dataviz in modo che le
 * sezioni vicine nel flusso (es. conv → codebook → conv → uscita) restino distinguibili. Il colore
 * non è mai l'unico segnale: ogni sezione ha la sua etichetta, la scheda e il passaggio del mouse.
 */
import { hue } from "../theme.js";

/** Ruolo didattico di una sezione: etichetta per la legenda, colore e una frase di spiegazione. */
export const ROLES = Object.freeze({
  input: { label: "Ingresso", color: hue.neutral300, text: "I dati che entrano: token, pixel del latente, campioni audio." },
  embedding: { label: "Embedding", color: hue.amber500, text: "Una tabella di pesi: ogni token prende la sua riga (un vettore)." },
  norm: { label: "Normalizzazione", color: hue.violet400, text: "LayerNorm, RMSNorm, GroupNorm: riporta i numeri su una scala comune, posizione per posizione." },
  attention: { label: "Attention", color: hue.sky400, text: "Ogni posizione raccoglie informazioni dalle altre posizioni: gli archi in profondità." },
  mlp: { label: "Feed-forward (MLP)", color: hue.emerald400, text: "Strati densi applicati a ogni posizione separatamente: dove sta gran parte dei pesi." },
  router: { label: "Router (MoE)", color: hue.red400, text: "Un punteggio per esperto e per token: sceglie i top-k esperti di ogni token." },
  experts: { label: "Esperti (MoE)", color: hue.lime400, text: "Tante MLP in parallelo: ogni token ne usa solo poche (quelle accese)." },
  conv: { label: "Convoluzione", color: hue.orange400, text: "Ogni posizione guarda solo i vicini nella griglia o nel tempo, con gli stessi pesi ovunque." },
  latent: { label: "Latente / vettore", color: hue.blue300, text: "Una rappresentazione compressa: il vettore che riassume l'ingresso." },
  codebook: { label: "Codebook (quantizzazione)", color: hue.yellow300, text: "Un dizionario di vettori: ogni posizione viene sostituita dalla voce più vicina." },
  add: { label: "Somma (residuo)", color: hue.neutral400, text: "x + f(x): l'uscita del blocco si somma al suo ingresso, numero per numero. Nessun peso." },
  output: { label: "Uscita", color: hue.pink400, text: "Il risultato: logits e probabilità, rumore previsto, campioni ricostruiti." },
  data: { label: "Dati / operazione", color: hue.neutral500, text: "Operazioni senza pesi (concatenazione, softmax, similarità) o dati esterni." },
});
export const ROLE_IDS = Object.freeze(Object.keys(ROLES));

/**
 * Schemi dei collegamenti. `depth`: true se il meccanismo lavora ATTRAVERSO la profondità (tra token,
 * tra posizioni della griglia, tra frame): sono quelli che si scoprono girando la camera.
 */
export const PATTERNS = Object.freeze({
  dense: { label: "Collegamenti densi", depth: false, text: "Ogni neurone verso quelli della sezione dopo, alla stessa posizione (un nn.Linear applicato a ogni token). Ne disegniamo un campione." },
  identity: { label: "Uno a uno", depth: false, text: "Il neurone i va nel neurone i, alla stessa posizione: normalizzazioni, attivazioni, copie." },
  lookup: { label: "Lookup", depth: false, text: "Per ogni posizione l'unico neurone acceso dell'ingresso (il token) sceglie la sua riga: tutto il vettore della posizione." },
  attention: { label: "Attention", depth: true, text: "Archi tra le posizioni della profondità, un colore per head; causale = solo verso il passato. Spessore e luce = peso." },
  route: { label: "Instradamento MoE", depth: true, text: "Ogni token accende i suoi top-k esperti (più quelli condivisi): gli altri esperti restano spenti per quel token." },
  residual: { label: "Connessione residua", depth: false, text: "Archi sopra le sezioni: l'ingresso salta il blocco e si somma alla sua uscita (peso fisso 1)." },
  conv: { label: "Convoluzione", depth: true, text: "Ogni posizione riceve dai vicini nella griglia (o nel tempo) della sezione prima: un piccolo ventaglio locale." },
  pool: { label: "Pooling", depth: true, text: "Tutte le posizioni confluiscono in una: la profondità si schiaccia (es. media dei token)." },
  broadcast: { label: "Broadcast", depth: true, text: "Un vettore senza profondità raggiunge tutte le posizioni (es. il passo t in ogni pixel)." },
  down: { label: "Downsampling", depth: true, text: "La griglia si rimpicciolisce: ogni posizione riassume un blocco di posizioni (es. 2 × 2)." },
  up: { label: "Upsampling", depth: true, text: "La griglia si ingrandisce: ogni posizione si copia in un blocco di posizioni." },
  explicit: { label: "Pesi veri", depth: false, text: "Coppie di neuroni con il loro peso vero: arancione positivo, blu negativo, più luce = peso più grande." },
});
export const PATTERN_IDS = Object.freeze(Object.keys(PATTERNS));

/** Colori delle head di attention: i primi quattro come nel tab Transformer (neuronScene.js). */
export const HEAD_COLORS = Object.freeze([hue.purple400, hue.emerald400, hue.pink400, hue.yellow400, hue.sky400, hue.orange400, hue.lime400, hue.red400]);

/**
 * Attivazioni: mappa divergente come le heatmap dei pesi del Transformer (core/visuals.js): blu
 * negativo, grigio a zero, arancione positivo (due tinte e un grigio al centro, regola dataviz).
 * Colori sRGB: gli shader della rete lavorano nello spazio dello schermo, come le texture delle heatmap.
 */
export const ACTIVATION = Object.freeze({
  positive: hue.orange400,
  negative: hue.blue500,
  zero: "#5b6577", // un neurone a zero resta visibile sullo sfondo scuro
  pending: "#1e2532", // non ancora raggiunto dall'onda, o fuori dalla fetta scelta
  probability: hue.cyan300, // uscite che sono probabilità (azzurro)
  onehot: hue.neutral100, // ingresso one-hot acceso (quasi bianco)
  off: "#141922", // esperto spento per quel token
  glow: "#fff4d6", // il fronte dell'onda
});

/** Come leggere i valori di una sezione (colore e simulazione). */
export const ACTIVATION_KINDS = Object.freeze(["signed", "positive", "probs", "onehot"]);

/** Colori dei collegamenti che non sono pesi appresi. */
export const LINK_COLORS = Object.freeze({
  structural: hue.neutral500, // uno a uno, pooling, broadcast, down/up: copie e medie, non pesi
  residual: hue.cyan300, // come il flusso del binario nella vista Architettura
  route: hue.lime400, // come gli esperti
  lookup: hue.amber500, // come l'embedding
});

/** Colori degli assi (gizmo 3D e chip della scheda): x flusso, y neuroni, z profondità. */
export const AXIS_COLORS = Object.freeze({ x: hue.neutral200, y: hue.neutral400, z: hue.cyan300 });

/**
 * Le sezioni collegate a una sezione, una voce per sezione: "Embedding (lookup dei token; lookup delle
 * posizioni)" invece di ripetere la sezione per ogni collegamento. Sezioni diverse con lo stesso nome e
 * gli stessi collegamenti (i livelli della U-Net, i layer di un blocco) diventano una voce sola con il
 * numero davanti: "8 × Self- e cross-attention (…)" e non otto voci uguali.
 * @param {object[]} links collegamenti della specifica normalizzata
 * @param {(link: object) => {label: string}} other la sezione dall'altra parte del collegamento
 * @returns {string[]}
 */
export function linkSummary(links, other) {
  const bySection = new Map();
  for (const l of links) {
    const s = other(l);
    if (!bySection.has(s)) bySection.set(s, []);
    const what = l.label || PATTERNS[l.pattern]?.label.toLowerCase() || l.pattern;
    if (!bySection.get(s).includes(what)) bySection.get(s).push(what);
  }
  const counts = new Map();
  for (const [s, what] of bySection) {
    const text = `${s.label} (${what.join("; ")})`;
    counts.set(text, (counts.get(text) ?? 0) + 1);
  }
  return [...counts].map(([text, n]) => (n > 1 ? `${n} × ${text}` : text));
}

