"""Mini-modelli delle architetture candidate per i prossimi LLM.

Ogni modulo contiene UNA idea, addestrabile su CPU in pochi secondi o minuti, scritta per essere letta: gli
stessi numeri girano poi nel browser (tab «Oltre il transformer» della web app). Sono miniature: mostrano il
meccanismo, non le prestazioni dei modelli grandi.

Per addestrare ed esportare un mini-modello::

    python -m gpt.frontier.titans --out webapp/data/future

``bundle``   il formato dei file esportati (manifesto JSON + tensori binari)
``command``  ciò che ogni mini-modello ha in comune: training, misura, esportazione, riga di comando
"""
