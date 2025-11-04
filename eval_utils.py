from seqeval.metrics import classification_report, precision_score, recall_score, f1_score

def print_report(y_true, y_pred):
    """Pretty-print entity-level results."""
    print(classification_report(y_true, y_pred, digits=4))
    print("Overall")
    print("  Precision:", round(precision_score(y_true, y_pred), 4))
    print("  Recall   :", round(recall_score(y_true, y_pred), 4))
    print("  F1       :", round(f1_score(y_true, y_pred), 4))

def sample_errors(tokens_list, gold_tags, pred_tags, limit=8):
    """Return a few mistakes for the report."""
    out = []
    for toks, g, p in zip(tokens_list, gold_tags, pred_tags):
        if g != p:
            diffs = [(t, gg, pp) for t, gg, pp in zip(toks, g, p) if gg != pp]
            if diffs:
                out.append({"tokens": toks, "diffs": diffs})
        if len(out) >= limit:
            break
    return out
