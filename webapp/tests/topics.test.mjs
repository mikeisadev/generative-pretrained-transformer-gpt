// Schede degli argomenti (js/tabs/<id>/topic.js): complete, coerenti tra loro e con le lezioni.
import assert from "node:assert/strict";
import { existsSync, readdirSync } from "node:fs";
import test from "node:test";

import { chapterMinutes, composeLesson } from "../js/core/lesson/compose.js";

const TABS_DIR = new URL("../js/tabs/", import.meta.url);
const SCALES = ["text", "model", "numbers", "frontier", "machine", "silicon"];

const ids = readdirSync(TABS_DIR, { withFileTypes: true })
  .filter((entry) => entry.isDirectory())
  .map((entry) => entry.name);
const topics = await Promise.all(ids.map(async (id) => (await import(new URL(`${id}/topic.js`, TABS_DIR))).topic));

const isQuestion = (text) => typeof text === "string" && text.endsWith("?");
const isSentence = (text) => typeof text === "string" && /[.?]$/.test(text);

test("ogni argomento ha la sua scheda, completa", () => {
  for (const [i, topic] of topics.entries()) {
    assert.equal(topic.id, ids[i]);
    assert.ok(topic.title, `${topic.id}: manca il titolo`);
    assert.ok(topic.short.length <= 11, `${topic.id}: «${topic.short}» non sta nella barra`);
    assert.ok(["main", "branch"].includes(topic.path), `${topic.id}: percorso ${topic.path}`);
    assert.ok(isQuestion(topic.question), `${topic.id}: la domanda guida non è una domanda`);
    assert.ok(isSentence(topic.promise), `${topic.id}: la promessa non è una frase`);
    assert.ok(topic.goals.length >= 3 && topic.goals.every(isSentence), `${topic.id}: obiettivi`);
    assert.ok(topic.needs.length >= 1 && topic.needs.every(isSentence), `${topic.id}: che cosa serve sapere prima`);
  }
});

test("i capitoli sono numerati da 1 e hanno titolo, domanda, durata e scala", () => {
  for (const { id, chapters } of topics) {
    assert.deepEqual(chapters.map((c) => c.id), chapters.map((_, i) => String(i + 1)), id);
    for (const chapter of chapters) {
      const where = `${id}, capitolo ${chapter.id}`;
      assert.ok(chapter.title, `${where}: titolo`);
      assert.ok(isQuestion(chapter.question), `${where}: domanda`);
      assert.ok(Number.isInteger(chapter.minutes) && chapter.minutes > 0, `${where}: minuti`);
      assert.ok(Number.isInteger(chapter.stops) && chapter.stops > 0, `${where}: numero di tappe`);
      assert.ok(SCALES.includes(chapter.scale), `${where}: scala ${chapter.scale}`);
    }
  }
});

test("seguendo «argomento successivo» si arriva sempre alla fine, senza girare in tondo", () => {
  const byId = new Map(topics.map((topic) => [topic.id, topic]));
  for (const start of topics) {
    const visited = new Set();
    for (let topic = start; topic; topic = byId.get(topic.next)) {
      assert.ok(!visited.has(topic.id), `giro chiuso partendo da ${start.id}`);
      visited.add(topic.id);
      if (topic.next !== null) assert.ok(byId.has(topic.next), `${topic.id}: argomento successivo sconosciuto ${topic.next}`);
    }
  }
});

test("la scheda dice il vero sulla lezione: stesse tappe, stessi minuti", async () => {
  for (const topic of topics) {
    const file = new URL(`${topic.id}/lesson/index.js`, TABS_DIR);
    if (!existsSync(file)) continue;
    const { lesson } = await import(file);
    for (const [i, chapter] of lesson.chapters.entries()) {
      const { stops, minutes } = topic.chapters[i];
      const where = `${topic.id}, capitolo ${chapter.id}`;
      assert.equal(stops, chapter.stops.length, `${where}: tappe`);
      assert.ok(Math.abs(minutes - chapterMinutes(chapter)) <= 1, `${where}: ${minutes} minuti nella scheda, ${chapterMinutes(chapter)} nella lezione`);
    }
  }
});

test("composeLesson unisce scheda e capitoli e si accorge se non corrispondono", () => {
  const topic = {
    id: "prova",
    title: "Prova",
    short: "Prova",
    question: "?",
    promise: ".",
    goals: [],
    needs: [],
    next: null,
    chapters: [{ id: "1", title: "Uno", question: "Che cosa?", minutes: 4, stops: 2, scale: "text" }],
  };
  const chapter = { id: "1", takeaway: "Resta questo.", stops: [{ minutes: 1.5 }, { minutes: 2 }] };
  const lesson = composeLesson(topic, { cover: { quadro: "x" }, chapters: [chapter] });

  assert.equal(lesson.tab, "prova");
  assert.equal(lesson.minutes, 4); // 3,5 arrotondato
  assert.deepEqual(lesson.chapters[0], { title: "Uno", question: "Che cosa?", scale: "text", ...chapter });
  assert.throws(() => composeLesson(topic, { cover: {}, chapters: [] }), /la scheda ha i capitoli 1, la lezione ha/);
});
