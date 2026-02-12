import torch
from encoder import Encoder
from decoder import Decoder
from architecture import EncoderDecoder
import json
import pickle

hyperparams = {}
with open("../parameters/hyperparameters.json", "r") as f:
    hyperparams = json.load(f)

parameters = str(hyperparams["emb_dim"]) + "_" + str(hyperparams["hidden_size"]) + "_" + str(hyperparams["num_layers"]) + "_" + str(hyperparams["batch_size"]) + "_" + str(hyperparams["learning_rate"])

with open("../data/train_en_ids.pkl", "rb") as f:
    train_en_ids = pickle.load(f)

with open("../data/train_it_ids.pkl", "rb") as f:
    train_it_ids = pickle.load(f)

with open("../data/tokenizer_en.json", "r") as f:
    vocab_en = json.load(f)["model"]["vocab"]

with open("../data/tokenizer_it.json", "r") as f:
    vocab_it = json.load(f)["model"]["vocab"]

len_vocab_en = len(vocab_en)
len_vocab_it = len(vocab_it)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Usa dropout=0 per inference (o carica dal checkpoint)
dropout = hyperparams.get("dropout", 0.3)
encoder = Encoder(hyperparams["emb_dim"], hyperparams["hidden_size"], hyperparams["num_layers"], len_vocab_en, dropout)
decoder = Decoder(hyperparams["emb_dim"], hyperparams["hidden_size"], hyperparams["num_layers"], len_vocab_it, dropout)
model = EncoderDecoder(encoder, decoder, device).to(device)

# Carica i pesi (gestisci entrambi i formati)
weight_path = f"../weights/{parameters}_best.pt"  # Usa il best model
try:
    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Modello caricato da {weight_path} (epoca {checkpoint['epoch']}, val loss: {checkpoint['val_loss']:.4f})")
    else:
        model.load_state_dict(checkpoint)
        print(f"Modello caricato da {weight_path}")
except FileNotFoundError:
    # Fallback al modello normale
    weight_path = f"../weights/{parameters}.pt"
    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print(f"Modello caricato da {weight_path}")

model.eval()

# Carica i tokenizer UNA VOLTA SOLA (non dentro la funzione!)
with open("../data/tokenizer_en.pkl", "rb") as f:
    tokenizer_en = pickle.load(f)

with open("../data/tokenizer_it.pkl", "rb") as f:
    tokenizer_it = pickle.load(f)

def translate(sentence, max_length=50, beam_size=1):
    """
    Traduce una frase dall'inglese all'italiano.
    
    Args:
        sentence: frase in inglese da tradurre
        max_length: lunghezza massima della traduzione
        beam_size: se > 1, usa beam search invece di greedy
    
    Returns:
        tuple: (sentence originale, traduzione)
    """
    x = tokenizer_en.encode(sentence.lower()).ids
    x.append(vocab_en["<EOS>"])

    x = torch.tensor(x, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        hidden = encoder(x)

    # Inizia con <SOS> (token id = 1)
    src = [vocab_it["<SOS>"]]
    eos_token = vocab_it["<EOS>"]

    for i in range(max_length):
        x = torch.tensor(src[-1], dtype=torch.long).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output, hidden = decoder(x, hidden)
        
        pred = output.argmax(1).item()
        src.append(pred)

        # Fermati se generi <EOS>
        if pred == eos_token:
            break
    
    result = tokenizer_it.decode(src)

    return sentence, result


def translate_batch(sentences, max_length=50):
    """Traduce un batch di frasi (più efficiente)"""
    translations = []
    for sentence in sentences:
        _, translation = translate(sentence, max_length)
        translations.append(translation)
    return translations


# Esempio di utilizzo
if __name__ == "__main__":
    test_sentences = [
        "Hello, how are you?",
        "I love learning new languages.",
        "The weather is beautiful today.",
        "What time is it?",
        "Thank you very much."
    ]
    
    print("="*60)
    print("TRADUZIONI DI TEST")
    print("="*60)
    
    for sentence in test_sentences:
        original, translation = translate(sentence)
        print(f"EN: {original}")
        print(f"IT: {translation}")
        print("-"*60)
