# Unità e conti

## Unità che fanno sbagliare

| Coppia | Attenzione |
|---|---|
| GB e GiB | 1 GB = 10⁹ byte, 1 GiB = 2³⁰ = 1,074 × 10⁹. La RAM **e la memoria delle GPU** si contano in GiB anche quando l'etichetta dice GB (una H200 vera espone 150.110.011.392 byte, non 141 miliardi); la banda usa 10⁹. Scrivi quale usi e resta su quella |
| b e B | bit e byte. 32 Gb di un die di DRAM sono 4 GB |
| B di miliardi | "8B parametri" non sono 8 byte: in italiano scrivi "8 miliardi di parametri" |
| GB/s | per direzione o somma delle due? NVLink e PCIe si dichiarano spesso sommati |
| MT/s e MHz | la DDR trasferisce due volte per ciclo: 6400 MT/s sono 3200 MHz |
| FLOP e FLOP/s | la quantità di lavoro e la velocità. Un'operazione fusa moltiplica-e-accumula conta 2 FLOP |
| ns, clock | un clock dura 1/frequenza: a 1,98 GHz sono 0,505 ns. Scrivi quale frequenza hai usato |
| nome del nodo ("4 nm") | è un nome commerciale: le distanze vere sono decine di nanometri |

## Come si scrive un conto

```
Quanto dura rileggere i pesi una volta?
  byte dei pesi        = parametri × byte per parametro
  tempo                = byte dei pesi / banda della memoria
  dati d'ingresso      = modello.parametri, modello.dtype, gpu.hbm.banda   (id dei fatti)
  risultato            = … ms, arrotondato a 3 cifre
  che cosa ignora      = letture ripetute, cache, contesa: è un minimo, non una misura
```

- Un conto dichiara sempre **che cosa ignora**: dice allo studente se il numero è un minimo, un massimo o una media.
- Si arrotonda alla fine. Le cifre significative sono al massimo quelle dell'ingresso meno preciso.
- Se un valore ufficiale esiste, confrontalo con il conto: se non torna entro qualche punto percentuale, la formula o il dato sono sbagliati, e
  capire quale è più utile che scegliere il numero più bello.

## Errori già fatti

Trovati da una verifica indipendente sui nostri stessi dati, dicembre 2026.

| Causa | Esempio | Come si evita |
|---|---|---|
| Un'ipotesi applicata a tutto | "il modello è a 4 bit": lo sono solo gli esperti, e i byte letti per token passano da 55 a 137 GB | un formato per ogni gruppo di pesi, dal file di configurazione |
| Chip intero scambiato per il prodotto | 160 SM invece dei 148 della B300 in vendita | due fatti distinti: progetto e prodotto |
| Due esperimenti nello stesso conto | energia di un articolo e tempo di un altro: 576 W che nessuno ha misurato | tutti i dati d'ingresso dalla stessa prova, oppure il conto non si fa |
| Cifra tonda scambiata per esatta | 6.144 fili a 6,25 Gb/s: sono 6.016 a 6,4, e la banda torna lo stesso | un conto che torna non prova gli ingressi: cerca il valore letto dal dispositivo |
| Versione minima al posto di quella vera | 29 token col template essenziale, 49 con quello che usa il server | prendi il file che gira davvero |
| Semplificazione che diventa falsa | "lo stesso transistor" per CPU e GPU: stessa famiglia, varianti diverse | scrivi la parola in più |

La fonte che ha risolto più casi non è una pagina di prodotto, è **ciò che il dispositivo o il programma dichiara di sé**: proprietà CUDA, `lscpu`, il codice con i valori
predefiniti.

## Numeri in italiano

- Virgola per i decimali e punto per le migliaia: nel codice lo fa `fmt` di `webapp/js/core/dom.js`.
- Spazio non separabile tra numero e unità, simbolo × per le moltiplicazioni, trattino breve per gli intervalli.
- Oltre il milione servono parole o un paragone: "36,5 miliardi di celle, più di quattro per ogni persona sulla Terra" si ricorda, 36.500.000.000 no.
