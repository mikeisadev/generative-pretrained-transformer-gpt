/**
 * I quadri di «Inferenza dalla A alla Z»: il server, il viaggio di una richiesta, la GPU, il silicio, la RAM, la CPU.
 * `catalog` li descrive a Esplora e alla ricerca; `quadri` carica il file di un quadro la prima volta che si apre.
 * Quelli con `meters` nel loro file sono anche livelli dell'ascensore (docs/contratti.md §12).
 */
export const catalog = [
  // La macchina
  { id: "server", title: "Il server, chiuso e aperto", summary: "Centoventi chili di macchina: tre piani, dodici ventole, otto GPU.", keywords: ["chassis", "rack", "ventole"] },
  { id: "scheda-madre", title: "Il piano della regia", summary: "Due processori e ventiquattro moduli di RAM: tre terabyte.", keywords: ["motherboard", "socket", "dimm"] },
  { id: "vassoio-gpu", title: "Il piano delle presse", summary: "Otto GPU e quattro interruttori NVSwitch sulla stessa scheda.", keywords: ["hgx", "nvlink", "nvswitch"] },
  { id: "corrente", title: "Dalla presa al chip", summary: "Da 230 volt a meno di uno: dove cambiano, e dove vanno i watt.", keywords: ["alimentatore", "power supply", "psu", "volt", "watt"] },
  { id: "strade", title: "Tubi larghi, tubi stretti", summary: "PCIe, NVLink e HBM con la larghezza e la velocità misurate.", keywords: ["banda", "bandwidth", "pcie"] },
  { id: "trasloco", title: "Il trasloco dei pesi", summary: "Sedici gigabyte dal disco alla memoria della GPU, una volta sola.", keywords: ["caricamento", "disco", "nvme"] },
  { id: "tanta-ram", title: "A che cosa serve tanta RAM", summary: "Lo scaffale, il parcheggio, la casa: tre usi per tre terabyte.", keywords: ["memoria", "kv cache", "engram"] },
  // Il viaggio di una richiesta
  { id: "richiesta", title: "Una domanda entra, una risposta esce", summary: "Dalla rete ai token e ritorno, con i byte di ogni passaggio.", keywords: ["http", "tokenizer", "dma"] },
  { id: "cucina", title: "Il capo cucina", summary: "A ogni giro si riempie un vassoio di token: chi entra, chi aspetta.", keywords: ["batching", "scheduler", "vllm"] },
  { id: "campanello", title: "Il campanello", summary: "Tre scritture minuscole, e la GPU sa che c'è lavoro.", keywords: ["doorbell", "driver", "coda"] },
  { id: "linea-del-tempo", title: "Diciannove fermate", summary: "Tutta la richiesta su una scala sola, dai nanosecondi ai secondi.", keywords: ["latenza", "tempi"] },
  { id: "prefill-decode", title: "Leggere e scrivere", summary: "La domanda passa tutta insieme; la risposta, una parola per volta.", keywords: ["prefill", "decode"] },
  { id: "moltiplicatori", title: "270.336 moltiplicatori", summary: "Quanti lavorano davvero, con uno, dieci o duecento utenti.", keywords: ["utilizzo", "batch", "tensor core"] },
  { id: "energia", title: "Spostare costa più che calcolare", summary: "I joule per leggere i pesi accanto a quelli per moltiplicarli.", keywords: ["joule", "consumo"] },
  // Dentro la GPU
  { id: "modulo-gpu", title: "Sotto il dissipatore", summary: "Il modulo che si avvita sulla scheda: chip, memoria, regolatori.", keywords: ["sxm5", "h200"] },
  { id: "package-gpu", title: "Un chip e sei torri di memoria", summary: "Il pavimento di silicio che unisce calcolo e HBM.", keywords: ["cowos", "interposer", "hbm"] },
  { id: "die-gpu", title: "Il chip, con i pezzi spenti", summary: "Centoquarantaquattro officine disegnate, centotrentadue accese.", keywords: ["gh100", "resa", "yield"] },
  { id: "gpc", title: "Un quartiere di officine", summary: "Nove coppie di SM attorno alla loro strada.", keywords: ["gpc", "tpc"] },
  { id: "sm", title: "Un'officina: lo Streaming Multiprocessor", summary: "Quattro quarti, quattro presse, squadre da trentadue.", keywords: ["sm", "warp", "cuda core"] },
  { id: "tensor-core", title: "La pressa: il Tensor Core", summary: "Cinquecentododici moltiplicazioni a ogni colpo di clock.", keywords: ["matrice", "bf16"] },
  { id: "imbuto", title: "L'imbuto delle memorie", summary: "Registri, L1, L2, HBM: più vicino, più piccolo, più veloce.", keywords: ["cache", "latenza"] },
  // Una sola moltiplicazione
  { id: "viaggio-del-peso", title: "Il viaggio del peso n. 208.959", summary: "Quattro byte, dal file fino al moltiplicatore.", keywords: ["indirizzo", "pagina"] },
  { id: "sedici-interruttori", title: "Un numero in sedici interruttori", summary: "Segno, esponente, mantissa: accendi un bit e il numero cambia.", keywords: ["bf16", "bfloat16", "bit"] },
  { id: "mac", title: "Moltiplica e accumula", summary: "Un circuito completo, corretto bit per bit.", keywords: ["mac", "fma"] },
  { id: "moltiplicatore", title: "In colonna, con zero e uno", summary: "Sessantaquattro porte e un albero di sommatori.", keywords: ["and", "albero di wallace"] },
  { id: "sommatore", title: "Contare le mani alzate", summary: "Tre ingressi, due uscite, ventiquattro transistor.", keywords: ["full adder", "somma"] },
  { id: "rubinetti", title: "Due rubinetti", summary: "Uno verso l'alto, uno verso il basso: così nasce una porta logica.", keywords: ["cmos", "nand", "inverter"] },
  { id: "transistor", title: "Il rubinetto di silicio", summary: "Una tensione apre la pinna: circa 450 elettroni.", keywords: ["finfet", "gate", "nanosheet"] },
  { id: "cristallo", title: "L'ultima fermata: il cristallo", summary: "Undici cellette di silicio in larghezza, atomo per atomo.", keywords: ["silicio", "atomi", "reticolo"] },
  // Dentro la RAM
  { id: "modulo-ram", title: "Un modulo di RAM", summary: "Quaranta chip su una bacchetta lunga tredici centimetri.", keywords: ["dimm", "ddr5"] },
  { id: "die-ram", title: "Dentro un chip di RAM", summary: "Trentadue banchi: trentaquattro miliardi di celle.", keywords: ["dram", "banco"] },
  { id: "banco", title: "Un banco", summary: "Righe, colonne e gli amplificatori che le leggono.", keywords: ["bank", "row buffer"] },
  { id: "mat", title: "Una tessera del banco", summary: "Mille righe per mille colonne di celle.", keywords: ["mat", "sense amplifier"] },
  { id: "pezza", title: "Poche celle da vicino", summary: "La scacchiera inclinata dei condensatori.", keywords: ["wordline", "bitline"] },
  { id: "cella", title: "Un bicchiere e un rubinetto", summary: "Un bit è ventiduemila elettroni in un condensatore altissimo.", keywords: ["condensatore", "1t1c"] },
  { id: "lettura-ram", title: "Leggere svuota", summary: "La carica versata, l'amplificatore che decide, la riga che si riscrive.", keywords: ["sense", "activate"] },
  { id: "rinfresco", title: "Il cameriere instancabile", summary: "Ogni cella perde: va riempita più di trenta volte al secondo.", keywords: ["refresh"] },
  { id: "palazzo-hbm", title: "Il palazzo della HBM", summary: "Otto piani di memoria e migliaia di ascensori di rame.", keywords: ["hbm3e", "tsv"] },
  // Dentro la CPU
  { id: "package-cpu", title: "Nove pezzi di silicio", summary: "Otto blocchi di core attorno a uno che smista.", keywords: ["epyc", "chiplet"] },
  { id: "ccd", title: "Otto core e la loro dispensa", summary: "Un blocco da otto core con la cache in comune.", keywords: ["ccd", "l3"] },
  { id: "core", title: "La cucina di un core", summary: "Tante istruzioni in lavorazione, servite in ordine.", keywords: ["zen 5", "pipeline"] },
  { id: "cpu-contro-sm", title: "Una CPU contro un'officina", summary: "Sessantaquattro core e un solo SM: stesso ritmo, mestieri diversi.", keywords: ["confronto", "avx"] },
  // Una memoria sola?
  { id: "memorie", title: "Due dispense o una sola", summary: "Memoria separata, coerente, unificata: che cosa cambia davvero.", keywords: ["unified memory", "memoria unificata"] },
  { id: "gara-memorie", title: "La gara", summary: "Chi parla per primo e chi finisce prima, con lo stesso modello.", keywords: ["mac", "confronto"] },
  { id: "guasto", title: "Il cameriere magico", summary: "Manca una pagina: quasi tutto il tempo se ne va ad aspettare.", keywords: ["page fault", "uvm"] },
  { id: "caldi-freddi", title: "Esperti caldi, esperti freddi", summary: "Quanti esperti si possono tenere lontano senza rallentare.", keywords: ["moe", "offload"] },
  // Dal tavolo all'atomo
  { id: "ascensore", title: "Dal tavolo all'atomo", summary: "Uno zoom solo, da ottanta centimetri a un quarto di miliardesimo di metro.", keywords: ["zoom", "scala", "potenze di dieci"] },
];

export const quadri = Object.fromEntries(catalog.map(({ id }) => [id, () => import(`./${id}.js`)]));
