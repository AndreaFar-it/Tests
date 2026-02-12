# Analisi Problemi del Codice - Seq2Seq Translator

## 🔴 PROBLEMI CRITICI

### 1. **TEACHER FORCING al 100% (causa principale di overfitting)**
**File: `architecture.py`, linea 22**
```python
input = trg[:, i]  # ← SEMPRE usa il target reale!
```

**Problema:** Il modello durante il training vede sempre la parola corretta del target, quindi impara a dipendere da questo invece di imparare a generare autonomamente. Quando poi fai inferenza, usa le sue predizioni e crolla.

**Soluzione:** Implementa teacher forcing probabilistico
```python
def forward(self, src, trg, teacher_forcing_ratio=0.5):
    # ... codice esistente ...
    
    for i in range(1, trg_len):
        output, hidden = self.decoder(input, hidden)
        outputs[:, i] = output
        
        # Usa teacher forcing con probabilità teacher_forcing_ratio
        teacher_force = random.random() < teacher_forcing_ratio
        top1 = output.argmax(1)
        input = trg[:, i] if teacher_force else top1
    
    return outputs
```

### 2. **Mancanza di Dropout (overfitting garantito)**
**File: `encoder.py` e `decoder.py`**

Il tuo modello non ha NESSUN dropout. Con 512 dimensioni e 2 layer, stai garantendo l'overfitting.

**Soluzione per Encoder:**
```python
class Encoder(nn.Module):
    def __init__(self, emb_dim: int, hidden_size: int, num_layers: int, voc_len: int, dropout: float = 0.3):
        super().__init__()
        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(voc_len, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        _, hidden = self.gru(embedded)
        return hidden
```

**Soluzione per Decoder:**
```python
class Decoder(nn.Module):
    def __init__(self, emb_dim: int, hidden_size: int, num_layers: int, voc_len: int, dropout: float = 0.3):
        super().__init__()
        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.voc_len = voc_len
        self.embedding = nn.Embedding(voc_len, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_size, voc_len)

    def forward(self, x, hidden):
        x = x.unsqueeze(1)
        embedded = self.dropout(self.embedding(x))
        out, hidden = self.gru(embedded, hidden)
        out = self.dropout(out)
        pred = self.fc_out(out.squeeze(1))
        return pred, hidden
```

### 3. **Validation Set Mancante**
**File: `data.py`**

Hai solo train/test split (90/10), ma nessun validation set! Come fai a sapere quando stoppare il training?

**Soluzione:**
```python
train_threshold = 0.8
val_threshold = 0.9

train_index = round(len(eng_sentences) * train_threshold)
val_index = round(len(eng_sentences) * val_threshold)

train_eng = eng_sentences[:train_index]
train_it = it_sentences[:train_index]

val_eng = eng_sentences[train_index:val_index]
val_it = it_sentences[train_index:val_index]

test_eng = eng_sentences[val_index:]
test_it = it_sentences[val_index:]

# Salva anche validation set
with open("../data/val_en_ids.pkl", "wb") as f:
    pickle.dump(encode_data(tokenizer_en, val_eng), f)

with open("../data/val_it_ids.pkl", "wb") as f:
    pickle.dump(encode_data(tokenizer_it, val_it), f)
```

### 4. **Early Stopping Mancante**
**File: `training.py`**

Stai facendo 30 epoche senza controllo! Il modello probabilmente va in overfitting dopo 5-10 epoche.

**Soluzione:** Aggiungi early stopping basato su validation loss

### 5. **Learning Rate Troppo Piccolo**
**File: `training.py`, linea 20**
```python
"learning_rate": 0.0001  # ← Troppo piccolo per iniziare
```

**Problema:** Con 0.0001 il modello impara molto lentamente. Parti con 0.001 e poi riduci.

**Soluzione:** Usa learning rate scheduler
```python
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
```

### 6. **Gradient Clipping Incompleto**
**File: `training.py`, linea 111**

Hai gradient clipping, ma non lo stampi/monitori. Non sai se i gradienti esplodono.

## ⚠️ PROBLEMI MODERATI

### 7. **Caricamento Pesi Prima del Training**
**File: `training.py`, linee 94-95**
```python
state_dict = torch.load(f"../weights/{parameters}.pt")
model.load_state_dict(state_dict)
```

**Problema:** Carichi i pesi e poi chiami `training(model)`. Se il file non esiste, crasha. Se esiste, stai continuando un training già fatto.

**Soluzione:**
```python
import os

weight_path = f"../weights/{parameters}.pt"
if os.path.exists(weight_path):
    print(f"Caricamento pesi da {weight_path}")
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
else:
    print("Nessun peso trovato, inizializzazione random")
```

### 8. **Mancanza di Logging e Metriche**
**File: `training.py`**

Non calcoli mai BLEU score o altre metriche sul validation set. Stampi solo la loss.

### 9. **Inefficienza in Translation**
**File: `translation.py`, linee 35-38**

Carichi i tokenizer dentro la funzione `translate()` ogni volta! Caricali una volta sola.

**Soluzione:**
```python
# Fuori dalla funzione, dopo aver caricato il modello
with open("../data/tokenizer_en.pkl", "rb") as f:
    tokenizer_en = pickle.load(f)

with open("../data/tokenizer_it.pkl", "rb") as f:
    tokenizer_it = pickle.load(f)

def translate(sentence):
    # Usa i tokenizer già caricati globalmente
    x = tokenizer_en.encode(sentence.lower()).ids
    # ... resto del codice ...
```

### 10. **Max Length Hardcoded**
**File: `translation.py`, linea 50**
```python
for i in range(20):  # ← Hardcoded!
```

Dovresti usare un parametro configurabile, tipo `max_length=50`.

## 🟡 PROBLEMI MINORI

### 11. **Padding Token Inconsistente**
**File: `training.py`, linea 89**

Usi `vocab_en["<PAD>"]` come ignore_index, ma assumi che sia 0. Meglio essere espliciti:
```python
pad_idx = vocab_en["<PAD>"]
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
```

### 12. **Device Handling in Translation**
**File: `translation.py`**

Non controlli se il device è lo stesso usato per il training. Se hai trainato su GPU e poi usi CPU, devi fare:
```python
state_dict = torch.load(f"../weights/{parameters}.pt", map_location=device)
```

## 📋 PRIORITÀ DI FIXING

### URGENTE (fanno overfitting):
1. ✅ Aggiungi dropout (0.3-0.5)
2. ✅ Implementa teacher forcing probabilistico (0.5)
3. ✅ Crea validation set
4. ✅ Implementa early stopping

### IMPORTANTE (migliorano il training):
5. ✅ Aumenta learning rate iniziale + scheduler
6. ✅ Monitora gradienti
7. ✅ Calcola metriche (BLEU)

### NICE TO HAVE:
8. ✅ Fix caricamento pesi
9. ✅ Ottimizza translation
10. ✅ Parametrizza max_length

## 🔧 SUGGERIMENTI AGGIUNTIVI

### Batch Size
128 potrebbe essere troppo grande se hai poca memoria GPU. Prova 64 o 32.

### Epoche
30 epoche sono troppe. Con early stopping probabilmente ti fermerai a 10-15.

### Vocabolario
16000 token per italiano/inglese è ragionevole, ma potresti ridurre a 10000-12000 per velocizzare.

### Architettura
Considera di usare LSTM invece di GRU, spesso performa meglio per translation.
