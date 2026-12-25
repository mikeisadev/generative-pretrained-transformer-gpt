/**
 * Livelli astratti del LOD:
 *   "Blocchi"    → un rettangolo per fase (Upload … Risposta) nella stessa posizione della sua
 *                  stazione, con titolo e descrizione di cosa fa;
 *   "Panoramica" → tre blocchi grandi: Indicizzazione → Database vettoriale → Recupero + Generazione.
 *
 * Il testo di makeBlock ha un'altezza fissa in unità di scena: costruiamo blocchi piccoli e li
 * ingrandiamo con `scale` (S) così titolo e descrizione restano leggibili da lontano.
 */
import * as THREE from "three";
import { makeArrow } from "../../core/diagram.js";
import { label } from "../../core/visuals.js";
import { ROW_BOTTOM, ROW_TOP, STATIONS, bigBlock } from "./scene3d.js";
import { hue } from "../../core/theme.js";

const PHASES = {
  upload: { subtitle: "React → Spring Boot", text: "Il PDF arriva al DocumentController di Spring Boot, che lo salva con un nome UUID.", color: hue.green400 },
  extract: { subtitle: "lettore PDF", text: "PagePdfDocumentReader: un Document per pagina, con testo e metadati.", color: hue.green400 },
  clean: { subtitle: "pre-processing", text: "Toglie intestazioni e a capo del PDF; segnala testi sospetti di prompt injection.", color: hue.orange400 },
  chunk: { subtitle: "TokenTextSplitter", text: "Divide il testo in pezzi di pochi token, tagliando a fine frase.", color: hue.sky400 },
  embed: { subtitle: "EmbeddingModel", text: "Ogni chunk diventa un vettore di numeri che ne riassume il significato.", color: hue.purple400 },
  table: { subtitle: "vectorStore.add()", text: "Ogni chunk è una riga: id, content, metadata, embedding.", color: hue.sky400 },
  hnsw: { subtitle: "grafo a livelli", text: "Collega ogni vettore ai vicini: la ricerca salta tra pochi nodi invece di leggerli tutti.", color: hue.sky400 },
  search: { subtitle: "similaritySearch", text: "La domanda diventa un vettore; si prendono i topK chunk sopra la soglia.", color: hue.yellow300 },
  prompt: { subtitle: "system + doc + domanda", text: "I chunk recuperati entrano nel prompt come dati, con fonte e pagina.", color: hue.purple400 },
  llm: { subtitle: "ChatClient", text: "Il modello legge il prompt e genera la risposta un token alla volta.", color: hue.purple400 },
  answer: { subtitle: "SSE → React", text: "I token arrivano al frontend in streaming, insieme alle fonti.", color: hue.neutral200 },
};

function scaledBlock(spec, { x, y, w, h, S }) {
  const b = bigBlock(spec, { w, h, S });
  b.position.set(x, y, 0);
  return b;
}

/** Freccia tra due punti (array [x, y]) appena davanti ai blocchi. */
function arrow(group, a, b, { color = hue.cyan300, radius = 0.4, head = 2.4 } = {}) {
  group.add(makeArrow(new THREE.Vector3(a[0], a[1], 0.4), new THREE.Vector3(b[0], b[1], 0.4), { color, radius, headLength: head }));
}

export function buildBlocks() {
  const group = new THREE.Group();
  const S = 9;
  const H = 27; // con 24 le descrizioni più lunghe (Pulizia, LLM) perdevano l'ultima riga
  const ids = Object.keys(STATIONS);
  const boxes = {};
  for (const id of ids) {
    const s = STATIONS[id];
    const w = Math.min(Math.max(s.w - 2, 29), 44);
    boxes[id] = { x: s.x, y: s.y, w };
    group.add(scaledBlock({ title: `${s.n}. ${s.title}`, ...PHASES[id] }, { x: s.x, y: s.y, w, h: H, S }));
  }
  // frecce del flusso: riga in alto verso destra, poi giù, poi riga in basso verso sinistra
  for (let i = 0; i < 6; i++) {
    const a = boxes[ids[i]];
    const b = boxes[ids[i + 1]];
    arrow(group, [a.x + a.w / 2 + 0.3, ROW_TOP], [b.x - b.w / 2 - 0.3, ROW_TOP]);
  }
  arrow(group, [STATIONS.hnsw.x, ROW_TOP - H / 2 - 0.3], [STATIONS.search.x, ROW_BOTTOM + H / 2 + 0.3], { color: hue.yellow300 });
  for (let i = 7; i < 10; i++) {
    const a = boxes[ids[i]];
    const b = boxes[ids[i + 1]];
    arrow(group, [a.x - a.w / 2 - 0.3, ROW_BOTTOM], [b.x + b.w / 2 + 0.3, ROW_BOTTOM], { color: hue.yellow300 });
  }
  const top = label("Indicizzazione: una volta per ogni documento caricato", { size: 4.5, color: hue.sky200 });
  top.position.set(-40, ROW_TOP + H / 2 + 5.5, 0);
  const bottom = label("Ricerca e generazione: a ogni domanda", { size: 4.5, color: hue.yellow200 });
  bottom.position.set(40, ROW_BOTTOM - H / 2 - 5.5, 0);
  group.add(top, bottom);
  return { group };
}

export function buildMacro() {
  const group = new THREE.Group();
  const S = 26;
  const y0 = (ROW_TOP + ROW_BOTTOM) / 2;
  const W = 116;
  const Hm = 64;
  group.add(
    scaledBlock(
      { title: "Indicizzazione", subtitle: "PDF → chunk → vettori", text: "Si fa una volta per documento: estrazione, pulizia, chunking, embedding.", color: hue.green400 },
      { x: -150, y: y0, w: W, h: Hm, S },
    ),
    scaledBlock(
      { title: "Database vettoriale", subtitle: "PostgreSQL + pgvector", text: "Tabella vector_store e indice HNSW: trova i vettori vicini in fretta.", color: hue.sky400 },
      { x: 0, y: y0, w: W, h: Hm, S },
    ),
    scaledBlock(
      { title: "Recupero + risposta", subtitle: "ricerca → prompt → LLM", text: "A ogni domanda: i chunk più simili entrano nel prompt e l'LLM risponde.", color: hue.yellow300 },
      { x: 150, y: y0, w: W, h: Hm, S },
    ),
  );
  arrow(group, [-91, y0], [-59, y0], { radius: 2, head: 9 });
  arrow(group, [59, y0], [91, y0], { color: hue.yellow300, radius: 2, head: 9 });
  const t = label("RAG: Retrieval Augmented Generation", { size: 12, color: hue.sky100 });
  t.position.set(0, y0 + Hm / 2 + 14, 0);
  group.add(t);
  return { group };
}
