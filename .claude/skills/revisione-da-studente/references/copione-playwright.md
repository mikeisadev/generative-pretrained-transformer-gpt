# Copione Playwright

Provato in questo ambiente: Chromium e Playwright sono già installati, `NODE_PATH` è già impostato (altrimenti `NODE_PATH=$(npm root -g)`). Lo script e gli
screenshot stanno in una cartella di lavoro, non nel repository.

Per un giro completo di tutti i tab c'è già `webapp/tests/screenshot.mjs`; questo copione serve a seguire **un compito**.

```js
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");

const [, , webapp, porta = "9147"] = process.argv;          // node studente.mjs <cartella webapp> <porta libera>
const url = `http://127.0.0.1:${porta}/`;
const server = spawn("python3", ["-m", "http.server", porta, "--bind", "127.0.0.1", "--directory", webapp], { stdio: "ignore" });
const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });

async function apri(hash, opzioni) {
  const context = await browser.newContext(opzioni);
  // Chromium stampa "GPU stall due to ReadPixels" tre volte e poi smette: quattro letture qui li esauriscono prima della pagina vera
  const calda = await context.newPage();
  await calda.setContent("<canvas id=c></canvas><script>const g=c.getContext('webgl2');for(let i=0;i<4;i++){g.clear(16384);g.readPixels(0,0,1,1,6408,5121,new Uint8Array(4))}</script>");
  await calda.waitForTimeout(300);
  await calda.close();
  const page = await context.newPage();
  page.on("console", (m) => /error|warning/.test(m.type()) && console.log("CONSOLE", m.text()));
  page.on("pageerror", (e) => console.log("ERRORE", e.message));
  await page.goto(url + hash);
  await page.waitForFunction(() => window.__app?.whenReady);
  await page.evaluate((id) => window.__app.whenReady(id), hash.slice(1).split("/")[0]);
  await page.waitForTimeout(3500);                           // volo iniziale della camera
  return page;
}

try {
  for (let i = 0; i < 50; i++) { try { if ((await fetch(url)).ok) break; } catch { await new Promise((r) => setTimeout(r, 100)); } }
  const page = await apri("#transformer", { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
  await page.screenshot({ path: "shots/01-apertura.png" });
  // un gesto, uno screenshot: cerca i comandi per ruolo e nome, come farebbe una persona
  await page.getByRole("button", { name: "Avanti" }).tap();
  await page.screenshot({ path: "shots/02-avanti.png" });
} finally {
  await browser.close();
  server.kill();                                             // solo ciò che hai avviato tu
}
```

## Varianti utili

| Serve | Come |
|---|---|
| computer | `{ viewport: { width: 1600, height: 900 } }`, poi `1280×800` |
| riduci movimento | `reducedMotion: "reduce"` nel contesto |
| un'animazione | screenshot a 0, 50 e 100% e due secondi dopo la fine |
| sola tastiera | `page.keyboard.press("Tab")` e, a ogni passo, il nome di `document.activeElement` |
| andare dritto a un punto | l'indirizzo (`#transformer/go=lesson:4.1@2`, `#rag/go=step:hnsw.why`): per il docente, non per chi scopre |
| lo stato interno | `window.__gptApp`, `__labTab`, `__ragTab`, `__diffusionTab`, `__audioTab`, `__modernLlmTab` |

Se un comando si trova solo con un selettore CSS e non con `getByRole` e il suo nome, è già un rilievo: nemmeno un lettore di schermo lo troverà.

## Contare i comandi visibili: un metro solo

Il 24 dicembre 2026 tre agenti hanno contato i comandi della stessa schermata e hanno trovato 47, 52 e 54: ognuno a modo suo. Per le soglie del progetto si usa questo, che scarta
anche ciò che è coperto da un pannello:

```js
const conto = await page.evaluate(() => {
  const inVista = (e) => {
    const r = e.getBoundingClientRect();
    if (!e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) || r.width < 2 || r.height < 2) return false;
    if (r.right <= 0 || r.bottom <= 0 || r.left >= innerWidth || r.top >= innerHeight) return false;
    const x = (Math.max(r.left, 0) + Math.min(r.right, innerWidth)) / 2, y = (Math.max(r.top, 0) + Math.min(r.bottom, innerHeight)) / 2;
    const sopra = document.elementFromPoint(x, y);
    return Boolean(sopra) && (e.contains(sopra) || sopra.contains(e));
  };
  const comandi = [...document.querySelectorAll("button, a[href], input, select, textarea, summary, [role=button], [role=tab], [role=radio]")].filter(inVista);
  const lato = (e) => { const r = e.getBoundingClientRect(); return Math.min(r.width, r.height); };
  return { comandi: comandi.length, sotto24: comandi.filter((e) => lato(e) < 24).length, sotto44: comandi.filter((e) => lato(e) < 44).length };
});
```

Punto di partenza, 25 dicembre 2026, all'apertura (1600×900 · 390×844): Transformer 54 · 17, Laboratorio 54 · 13, RAG 43 · 13, Immagini 39 · 13, Audio 45 · 14, LLM moderni 48 · 16.
