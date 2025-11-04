
from datasets import load_dataset
from sklearn_crfsuite import CRF
from eval_utils import print_report, sample_errors


def word2features(sent_tokens, i):
    """Return a dict of features for token i in a sentence."""
    w = sent_tokens[i]
    feats = {
        "bias": 1.0,
        "lower": w.lower(),
        "is_upper": w.isupper(),
        "is_title": w.istitle(),
        "is_digit": w.isdigit(),
        "pref2": w[:2],
        "pref3": w[:3],
        "suf2":  w[-2:],
        "suf3":  w[-3:],
    }
    if i == 0:
        feats["BOS"] = True
    else:
        w_prev = sent_tokens[i-1]
        feats.update({
            "-1.lower": w_prev.lower(),
            "-1.is_title": w_prev.istitle(),
        })
    if i == len(sent_tokens) - 1:
        feats["EOS"] = True
    else:
        w_next = sent_tokens[i+1]
        feats.update({
            "+1.lower": w_next.lower(),
            "+1.is_title": w_next.istitle(),
        })
    return feats

def sent2features(tokens):
    return [word2features(tokens, i) for i in range(len(tokens))]



def load_conll():
    ds = load_dataset("conll2003")
    labels = ds["train"].features["ner_tags"].feature.names
    def to_tag_strings(tag_id_seqs):
        return [[labels[i] for i in seq] for seq in tag_id_seqs]
    return ds, labels, to_tag_strings



def main():
    ds, labels, to_tags = load_conll()

    X_tr = [sent2features(toks) for toks in ds["train"]["tokens"]]
    y_tr = to_tags(ds["train"]["ner_tags"])

    X_va = [sent2features(toks) for toks in ds["validation"]["tokens"]]
    y_va = to_tags(ds["validation"]["ner_tags"])

    X_te = [sent2features(toks) for toks in ds["test"]["tokens"]]
    y_te = to_tags(ds["test"]["ner_tags"])

    # Tried slightly stronger regularization (L2)
    # Expect slightly lower train F1 but better generalization on test set
    crf = CRF(
        algorithm="lbfgs",
        c1=0.1,          #L1
        c2=0.3,          #L2
        max_iterations=100,
        all_possible_transitions=True
    )

    crf.fit(X_tr, y_tr, X_dev=X_va, y_dev=y_va)

    y_pred = crf.predict(X_te)
    print_report(y_te, y_pred)

    examples = sample_errors(ds["test"]["tokens"], y_te, y_pred, limit=6)
    for ex in examples:
        print("\nSentence:", " ".join(ex["tokens"]))
        for tok, gold, pred in ex["diffs"]:
            print(f"  {tok:15s} gold={gold:8s} pred={pred:8s}")

if __name__ == "__main__":
    main()
