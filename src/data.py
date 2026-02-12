import pickle
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

VOCAB_SIZE = 16000
SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]

eng_sentences = []
it_sentences = []

with open("../data/ita-eng.txt", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.lower().strip().split("\t")
        if len(parts) >= 2:
            eng_sentences.append(parts[0])
            it_sentences.append(parts[1])


# Split: 80% train, 10% validation, 10% test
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

# Salva validation e test set
with open("../data/valset_pairs.pkl", "wb") as f:
    pickle.dump(list(zip(val_eng, val_it)), f)

with open("../data/testset_pairs.pkl", "wb") as f:
    pickle.dump(list(zip(test_eng, test_it)), f)

def train_bpe(sentences, filename):
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS
    )

    tokenizer.train_from_iterator(sentences, trainer)

    tokenizer.save(f"../data/{filename}.json")
    return tokenizer

tokenizer_en = train_bpe(train_eng, "tokenizer_en")
tokenizer_it = train_bpe(train_it, "tokenizer_it")

with open("../data/tokenizer_en.pkl", "wb") as f:
    pickle.dump(tokenizer_en, f)

with open("../data/tokenizer_it.pkl", "wb") as f:
    pickle.dump(tokenizer_it, f)

def encode_data(tokenizer, sentences):
    encoded_batch = []
    for sentence in sentences:
        ids = tokenizer.encode(sentence).ids
        encoded_batch.append(ids)
    return encoded_batch


train_en_ids = encode_data(tokenizer_en, train_eng)
train_it_ids = encode_data(tokenizer_it, train_it)

val_en_ids = encode_data(tokenizer_en, val_eng)
val_it_ids = encode_data(tokenizer_it, val_it)

# Salva train set
with open("../data/train_en_ids.pkl", "wb") as f:
    pickle.dump(train_en_ids, f)

with open("../data/train_it_ids.pkl", "wb") as f:
    pickle.dump(train_it_ids, f)

# Salva validation set
with open("../data/val_en_ids.pkl", "wb") as f:
    pickle.dump(val_en_ids, f)

with open("../data/val_it_ids.pkl", "wb") as f:
    pickle.dump(val_it_ids, f)

print(f"Train set: {len(train_en_ids)} pairs")
print(f"Validation set: {len(val_en_ids)} pairs")
print(f"Test set: {len(test_eng)} pairs")
