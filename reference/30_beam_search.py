import math


def beam_search(step_fn, bos, eos, width, max_len, alpha=0.0):
    live = [([bos], 0.0)]
    finished = []
    for _ in range(max_len):
        logits = step_fn([prefix for prefix, _ in live])
        children = []
        for (prefix, score), row in zip(live, logits):
            for token, logp in enumerate(row):
                if math.isfinite(logp):
                    children.append((prefix + [token], score + float(logp)))
        children.sort(key=lambda child: (-child[1], child[0]))
        live = []
        for prefix, score in children[:width]:
            if prefix[-1] == eos:
                finished.append((prefix, score))
            else:
                live.append((prefix, score))
        if not live:
            break
    ranked = [(prefix[1:], score / (len(prefix) - 1)**alpha) for prefix, score in finished + live]
    return min(ranked, key=lambda child: (-child[1], child[0]))
