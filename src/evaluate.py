import torch
import pickle
import json
from translation import translate
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from tqdm import tqdm

# Carica il test set
with open("../data/testset_pairs.pkl", "rb") as f:
    test_pairs = pickle.load(f)

def evaluate_model(num_samples=None):
    """
    Valuta il modello sul test set usando BLEU score
    
    Args:
        num_samples: numero di esempi da valutare (None = tutti)
    """
    if num_samples is not None:
        test_pairs_subset = test_pairs[:num_samples]
    else:
        test_pairs_subset = test_pairs
    
    references = []
    hypotheses = []
    
    print(f"Valutazione su {len(test_pairs_subset)} esempi...")
    print("="*60)
    
    smoothing = SmoothingFunction().method1
    individual_bleus = []
    
    for i, (eng, ita_ref) in enumerate(tqdm(test_pairs_subset)):
        try:
            _, ita_pred = translate(eng, max_length=50)
            
            # Rimuovi token speciali dalla predizione
            ita_pred_clean = ita_pred.replace("<SOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()
            
            # Tokenizza per BLEU
            ref_tokens = ita_ref.split()
            pred_tokens = ita_pred_clean.split()
            
            # BLEU score per questa frase (smoothed per frasi corte)
            bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothing)
            individual_bleus.append(bleu)
            
            # Aggiungi alle liste per corpus BLEU
            references.append([ref_tokens])
            hypotheses.append(pred_tokens)
            
            # Stampa alcuni esempi
            if i < 10 or (i + 1) % 100 == 0:
                print(f"\nEsempio {i+1}:")
                print(f"  EN:        {eng}")
                print(f"  IT (ref):  {ita_ref}")
                print(f"  IT (pred): {ita_pred_clean}")
                print(f"  BLEU:      {bleu:.4f}")
                print("-"*60)
                
        except Exception as e:
            print(f"Errore nell'esempio {i+1}: {e}")
            continue
    
    # Calcola BLEU scores
    avg_sentence_bleu = sum(individual_bleus) / len(individual_bleus)
    corpus_bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothing)
    
    print("\n" + "="*60)
    print("RISULTATI FINALI")
    print("="*60)
    print(f"Numero esempi valutati: {len(individual_bleus)}")
    print(f"Average Sentence BLEU:  {avg_sentence_bleu:.4f}")
    print(f"Corpus BLEU:            {corpus_bleu_score:.4f}")
    print("="*60)
    
    # Salva i risultati
    results = {
        'num_samples': len(individual_bleus),
        'avg_sentence_bleu': avg_sentence_bleu,
        'corpus_bleu': corpus_bleu_score,
        'individual_bleus': individual_bleus
    }
    
    with open("../results/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nRisultati salvati in ../results/evaluation_results.json")
    
    return results


def show_worst_best_translations(num_examples=5):
    """Mostra le migliori e peggiori traduzioni"""
    print("Calcolando BLEU scores per tutti gli esempi...")
    
    smoothing = SmoothingFunction().method1
    scores = []
    
    for eng, ita_ref in tqdm(test_pairs):
        try:
            _, ita_pred = translate(eng, max_length=50)
            ita_pred_clean = ita_pred.replace("<SOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()
            
            ref_tokens = ita_ref.split()
            pred_tokens = ita_pred_clean.split()
            
            bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothing)
            scores.append((bleu, eng, ita_ref, ita_pred_clean))
        except:
            continue
    
    # Ordina per BLEU score
    scores.sort(key=lambda x: x[0])
    
    print("\n" + "="*60)
    print(f"TOP {num_examples} PEGGIORI TRADUZIONI")
    print("="*60)
    for bleu, eng, ref, pred in scores[:num_examples]:
        print(f"BLEU: {bleu:.4f}")
        print(f"  EN:        {eng}")
        print(f"  IT (ref):  {ref}")
        print(f"  IT (pred): {pred}")
        print("-"*60)
    
    print("\n" + "="*60)
    print(f"TOP {num_examples} MIGLIORI TRADUZIONI")
    print("="*60)
    for bleu, eng, ref, pred in scores[-num_examples:]:
        print(f"BLEU: {bleu:.4f}")
        print(f"  EN:        {eng}")
        print(f"  IT (ref):  {ref}")
        print(f"  IT (pred): {pred}")
        print("-"*60)


if __name__ == "__main__":
    # Valuta su tutto il test set
    evaluate_model(num_samples=None)
    
    # Mostra migliori e peggiori
    print("\n")
    show_worst_best_translations(num_examples=10)
