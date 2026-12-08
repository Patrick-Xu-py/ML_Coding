# 30 · Beam search over token log probabilities
<!-- lib: numpy | minutes: 25 | level: 3 -->

Implement `beam_search(step_fn, bos, eos, width, max_len, alpha=0.0)`. Begin with the prefix [bos] at score 0. The callback accepts a list of live prefixes (including bos) and returns an array of next-token log probabilities, one row per prefix. A value of negative infinity makes that transition unavailable. Assume positive width and max_len, alpha ≥ 0, and at least one finite transition per live prefix.

1. Expand all live prefixes. Add a token's log probability to its parent's cumulative score.
2. Keep up to width finite candidates **globally** by raw cumulative score at this step. Break ties by the lexicographically smaller generated token list. Move retained EOS candidates to a finished pool and only extend the remaining candidates on the next call. A later expansion may again retain up to width candidates.
3. Stop when no live prefix remains or max_len tokens have been generated. Compare all finished candidates and any live candidates at the limit by `raw_score / length**alpha`. Length excludes BOS and includes a generated EOS. Use the same lexicographic tie rule for the final choice. Return the winning token list (without BOS) and its normalized score.

**Trace.** Let A and B have probabilities .6 and .4 at the first step. The best continuation from A has probability .51 and from B has probability .99. With two steps and alpha=0, greedy keeps the .306 path while a width-two beam can find the .396 path.

**Follow-up.** When could you use partial selection for the width best candidates? What bound would justify early stopping once a completed sequence exists?
