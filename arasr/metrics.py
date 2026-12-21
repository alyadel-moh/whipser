"""WER / CER with substitution-deletion-insertion breakdown (same style as Table 5 of the QASR paper)."""


def edit_ops(ref, hyp):
    """Return (substitutions, deletions, insertions) for two token lists via Levenshtein backtrace."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + cost, d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, s, dele, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            s += 0 if ref[i - 1] == hyp[j - 1] else 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, dele, ins


def _score(refs, hyps, tokenize):
    S = D = I = N = 0
    for r, h in zip(refs, hyps):
        rt, ht = tokenize(r), tokenize(h)
        s, d, i = edit_ops(rt, ht)
        S, D, I, N = S + s, D + d, I + i, N + len(rt)
    N = max(N, 1)
    return {"err": 100.0 * (S + D + I) / N, "sub": 100.0 * S / N, "del": 100.0 * D / N, "ins": 100.0 * I / N, "n": N}


def wer(refs, hyps):
    return _score(refs, hyps, lambda t: t.split())


def cer(refs, hyps):
    return _score(refs, hyps, lambda t: list(t.replace(" ", "")))


def utt_wer(ref, hyp):
    return wer([ref], [hyp])["err"]
