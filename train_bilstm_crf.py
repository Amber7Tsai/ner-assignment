
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from seqeval.metrics import f1_score
from eval_utils import print_report, sample_errors

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)


class WordVocab:
    def __init__(self, sentences, min_freq=1, unk="[UNK]", pad="[PAD]"):
        from collections import Counter
        cnt = Counter()
        for s in sentences:
            cnt.update([t.lower() for t in s])
        self.pad, self.unk = pad, unk
        # keep order stable-ish by sorting
        kept = [w for w, c in cnt.items() if c >= min_freq]
        kept.sort()
        self.itos = [pad, unk] + kept
        self.stoi = {w:i for i,w in enumerate(self.itos)}
    def ids(self, toks):
        return [self.stoi.get(t.lower(), self.stoi[self.unk]) for t in toks]
    def __len__(self): return len(self.itos)

class TagVocab:
    def __init__(self, labels):
        self.itos = labels
        self.stoi = {t:i for i,t in enumerate(labels)}
    def ids(self, tags):
        return [self.stoi[t] for t in tags]
    def to_tags(self, id_seqs):
        return [[self.itos[i] for i in seq] for seq in id_seqs]
    def __len__(self): return len(self.itos)


class SeqDataset(Dataset):
    def __init__(self, tokens_list, tags_list, word_vocab, tag_vocab, max_len=128):
        self.items = []
        for toks, tags in zip(tokens_list, tags_list):
            toks = toks[:max_len]
            tags = tags[:max_len]
            self.items.append((word_vocab.ids(toks), tag_vocab.ids(tags), toks))
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def pad_batch(batch, pad_idx=0, pad_tag=0):
    xs, ys, toks = zip(*batch)
    m = max(len(x) for x in xs)
    X = [x + [pad_idx]*(m-len(x)) for x in xs]
    Y = [y + [pad_tag]*(m-len(y)) for y in ys]
    L = [len(x) for x in xs]
    return torch.tensor(X), torch.tensor(Y), torch.tensor(L), toks


class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag_size, emb_dim=100, hid=256, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm  = nn.LSTM(emb_dim, hid//2, num_layers=1, bidirectional=True, batch_first=True)
        self.proj  = nn.Linear(hid, tag_size)
        # CRF transition scores: T[y_prev, y_curr]
        self.transitions = nn.Parameter(torch.randn(tag_size, tag_size))

    def _logsumexp(self, x, dim=-1):
        m, _ = torch.max(x, dim=dim, keepdim=True)
        return (m + torch.log(torch.sum(torch.exp(x - m), dim=dim, keepdim=True))).squeeze(dim)

    def forward(self, X, lengths):
        # mask: 1 for real token, 0 for pad
        mask = (torch.arange(X.size(1), device=X.device)[None, :] < lengths[:, None]).float()
        emb = self.embed(X)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        feats = self.proj(out)   # [B, T, C]
        return feats, mask

    def neg_log_likelihood(self, feats, tags, mask):
        # score real path
        B, T, C = feats.shape
        score = torch.zeros(B, device=feats.device)
        for t in range(T):
            emit = feats[:, t, :].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)
            trans = torch.zeros(B, device=feats.device) if t == 0 else self.transitions[tags[:, t-1], tags[:, t]]
            score += (emit + trans) * mask[:, t]
        # partition
        alpha = feats[:, 0, :]  # [B, C]
        for t in range(1, T):
            # broadcast to [B, C(prev), C(curr)]
            scores_t = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + feats[:, t, :].unsqueeze(1)
            alpha = torch.where(mask[:, t].unsqueeze(1).bool(), self._logsumexp(scores_t, dim=1), alpha)
        logZ = self._logsumexp(alpha, dim=1)
        return -(score - logZ).mean()

    def decode(self, feats, mask):
        # Viterbi
        B, T, C = feats.shape
        backp = []
        v = feats[:, 0, :]          # [B, C]
        for t in range(1, T):
            scores_t = v.unsqueeze(2) + self.transitions.unsqueeze(0) + feats[:, t, :].unsqueeze(1)  # [B, C, C]
            best_val, best_idx = scores_t.max(dim=1)   # over prev tags
            v = torch.where(mask[:, t].unsqueeze(1).bool(), best_val, v)
            backp.append(best_idx)
        paths = []
        for b in range(B):
            last = int(torch.argmax(v[b]))
            path = [last]
            for t in reversed(range(T-1)):
                last = int(backp[t][b, last])
                path.append(last)
            path.reverse()
            L = int(mask[b].sum().item())
            paths.append(path[:L])
        return paths


def main():
    # Load CoNLL and build tag strings
    ds = load_dataset("conll2003")
    label_names = ds["train"].features["ner_tags"].feature.names

    # Convert tag ids to strings (BIO tags)
    tr_tokens = ds["train"]["tokens"]
    tr_tags   = [[label_names[i] for i in seq] for seq in ds["train"]["ner_tags"]]
    va_tokens = ds["validation"]["tokens"]
    va_tags   = [[label_names[i] for i in seq] for seq in ds["validation"]["ner_tags"]]
    te_tokens = ds["test"]["tokens"]
    te_tags   = [[label_names[i] for i in seq] for seq in ds["test"]["ner_tags"]]

    word_vocab = WordVocab(tr_tokens)
    tag_vocab  = TagVocab(label_names)

    max_len = 128  
    train_ds = SeqDataset(tr_tokens, tr_tags, word_vocab, tag_vocab, max_len=max_len)
    val_ds   = SeqDataset(va_tokens, va_tags, word_vocab, tag_vocab, max_len=max_len)
    test_ds  = SeqDataset(te_tokens, te_tags, word_vocab, tag_vocab, max_len=max_len)

    def mk_loader(d, bs, shuffle):
        return DataLoader(d, batch_size=bs, shuffle=shuffle,
                          collate_fn=lambda b: pad_batch(b, pad_idx=0, pad_tag=tag_vocab.stoi["O"]))

    train_ld = mk_loader(train_ds, bs=32, shuffle=True)
    val_ld   = mk_loader(val_ds,   bs=64, shuffle=False)
    test_ld  = mk_loader(test_ds,  bs=64, shuffle=False)

    model = BiLSTM_CRF(vocab_size=len(word_vocab), tag_size=len(tag_vocab), emb_dim=100, hid=256, pad_idx=0).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val = -math.inf
    epochs = 10  

    for ep in range(1, epochs+1):
        model.train()
        total = 0.0
        for X, Y, L, _ in train_ld:
            X, Y, L = X.to(DEVICE), Y.to(DEVICE), L.to(DEVICE)
            feats, mask = model(X, L)
            loss = model.neg_log_likelihood(feats, Y, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()


        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X, Y, L, toks in val_ld:
                X, Y, L = X.to(DEVICE), Y.to(DEVICE), L.to(DEVICE)
                feats, mask = model(X, L)
                paths = model.decode(feats, mask)
                gold = [seq[:int(l)] for seq, l in zip(Y.tolist(), L.tolist())]
                y_true += [[label_names[i] for i in g] for g in gold]
                y_pred += [[label_names[i] for i in p] for p in paths]
        val_f1 = f1_score(y_true, y_pred)
        print(f"Epoch {ep:02d} | train_loss={total/len(train_ld):.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_val:
            best_val = val_f1
            torch.save(model.state_dict(), "best_bilstm_crf.pt")

    # Test
    model.load_state_dict(torch.load("best_bilstm_crf.pt", map_location=DEVICE))
    model.eval()
    y_true, y_pred, toks_all = [], [], []
    with torch.no_grad():
        for X, Y, L, toks in test_ld:
            X, Y, L = X.to(DEVICE), Y.to(DEVICE), L.to(DEVICE)
            feats, mask = model(X, L)
            paths = model.decode(feats, mask)
            gold = [seq[:int(l)] for seq, l in zip(Y.tolist(), L.tolist())]
            y_true += [[label_names[i] for i in g] for g in gold]
            y_pred += [[label_names[i] for i in p] for p in paths]
            toks_all += [t[:int(l)] for t, l in zip(toks, L.tolist())]

    print_report(y_true, y_pred)
    for ex in sample_errors(toks_all, y_true, y_pred, limit=6):
        print("\nSentence:", " ".join(ex["tokens"]))
        for tok, g, p in ex["diffs"]:
            print(f"  {tok:15s} gold={g:8s} pred={p:8s}")

if __name__ == "__main__":
    main()
