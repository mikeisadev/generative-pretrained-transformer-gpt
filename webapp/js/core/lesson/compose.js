/**
 * Dalla scheda dell'argomento e dai capitoli alla lezione completa (forma in docs/contratti.md §5).
 *
 *   // js/tabs/<id>/lesson/index.js
 *   export const lesson = composeLesson(topic, { cover, chapters: [chapter1, chapter2] });
 *
 * Titoli, domande e durata dei capitoli stanno solo nella scheda (js/tabs/<id>/topic.js), che pesa pochi KB: la
 * Mappa e il menu la leggono senza caricare la lezione, e non esistono due copie che possono divergere.
 */

/**
 * @param {object} topic scheda dell'argomento
 * @param {{ cover: object, chapters: { id: string, takeaway: string, stops: object[] }[] }} content
 * @returns {object} la lezione, pronta per il motore
 */
export function composeLesson(topic, { cover, chapters }) {
  const expected = topic.chapters.map((c) => c.id).join(", ");
  const found = chapters.map((c) => c.id).join(", ");
  if (found !== expected) throw new Error(`${topic.id}: la scheda ha i capitoli ${expected}, la lezione ha ${found}`);

  const { id: tab, title, question, promise, goals, needs, next } = topic;
  return {
    tab,
    title,
    question,
    promise,
    goals,
    needs,
    next,
    minutes: Math.round(chapters.reduce((total, chapter) => total + chapterMinutes(chapter), 0)),
    cover,
    chapters: chapters.map((chapter, i) => {
      const { title: heading, question: guide, scale } = topic.chapters[i];
      return { title: heading, question: guide, scale, ...chapter };
    }),
  };
}

/** Minuti di un capitolo: la somma delle sue tappe. */
export function chapterMinutes(chapter) {
  return chapter.stops.reduce((total, stop) => total + stop.minutes, 0);
}
