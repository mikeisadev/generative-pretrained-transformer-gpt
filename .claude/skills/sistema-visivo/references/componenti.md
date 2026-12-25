# Componenti che esistono già

Da leggere prima di scriverne uno nuovo. Il contratto completo di ognuno è in `webapp/ARCHITECTURE.md` (cerca il nome con `grep -n`).

| Serve | Componente | File |
|---|---|---|
| schede laterali con pannelli | `Sidebar` (`addPane`, `select`, `movePane`, `setPaneHidden`) | `webapp/js/core/ui/sidebar.js` |
| elenco dei passi, con progressi e "Copia link" | `Menu` (`select`, `reveal`, `move`) | `webapp/js/core/ui/menu.js` |
| formule | `mathBox(items, vars)` con KaTeX locale | `webapp/js/core/ui/menu.js` |
| azione passo per passo con barra di controllo | `ActionPlayer` | `webapp/js/core/ui/player.js` |
| finestra del codice | `CodePanel` | `webapp/js/core/ui/codePanel.js` |
| grafici: linee, barre, istogrammi, mappe di calore, punti | `ChartsPanel` (`section`, `chart`, `setData`) | `webapp/js/core/ui/charts.js` |
| istogramma accanto a un tensore | `Histogram` | `webapp/js/core/ui/histogram.js` |
| tabella di un tensore, anche enorme | `TensorTable`, `renderTensorStats` | `webapp/js/core/ui/tensorTable.js` |
| selettore Architettura, Rete neurale, Cervello | `RepSwitch` tramite `installRepresentations` | `webapp/js/core/representations.js` |
| ricerca, schede dei termini | `SearchPalette`, `app.openSearch`, `app.showTerm` | `webapp/js/core/ui/palette.js` |
| avviso breve, copia link | `showToast`, `copyLink` | `webapp/js/core/ui/share.js` |
| pad, aiuto, schermo intero, foto della scena | `NavPad` tramite `createTabLayout` | `webapp/js/core/ui/navPad.js` |
| selettore dello zoom semantico | `LODController` | `webapp/js/core/lod.js` |

## In arrivo con le due modalità

Le API sono congelate in `webapp/docs/contratti.md`: si possono usare prima che il file esista, non si riscrivono altrove.

| Serve | Pezzo |
|---|---|
| etichette con lettera e linea di richiamo | `ui.callouts` |
| attenuare tutto tranne l'oggetto di cui si parla | `host.spotlight` |
| dichiarare quanto copre un pannello, leggere lo spazio che resta | `host.setInsets`, `ui.freeRect` |
| cursore, scelta, testo, interruttore dentro un quadro | `widgets`: dati, disegnati dalla scheda della lezione o da Esplora |
| soglia del telefono, movimento ridotto | `viewport.narrow`, `viewport.reducedMotion` |
| icone, attesa dei caratteri | `icons.js` e `fonts.js` in `webapp/js/core/` |

## Mattoni

- `el(tag, attributi, ...figli)` crea elementi senza passare da stringhe: il testo resta testo.
- `fmt(n, cifre)` scrive i numeri all'italiana.
- `prefersReducedMotion()` va chiesto prima di ogni movimento avviato da codice.

## Regole di posizione già decise

Le posizioni di pad, didascalie e selettore sono funzioni pure con i loro test (`padPlacement`, `captionPlacement` in `webapp/js/core/navMath.js`,
`placeSwitch` in `webapp/js/core/ui/repSwitch.js`). Se un comando nuovo occupa spazio nella scena, passalo a queste funzioni come ostacolo invece
di spostarlo a mano in un foglio di stile.
