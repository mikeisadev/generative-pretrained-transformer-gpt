/**
 * Colori del tab "LLM moderni". Modulo di soli dati (niente three.js): lo usano sia la scena
 * (shapes.js, regions.js) sia l'indice della ricerca globale (search.js), che viene caricato anche
 * quando il tab non è mai stato aperto.
 */
import { hue } from "../../core/theme.js";
export const PALETTE = {
  ours: hue.amber500, // il nostro GPT (come i pesi "appresi" del tab Transformer)
  modern: hue.sky400,
  moe: hue.violet400,
  ok: hue.green400,
  bad: hue.red400,
  warn: hue.yellow400,
  text: hue.neutral200,
  muted: hue.neutral400,
  data: hue.pink400,
  tool: hue.emerald400,
};
