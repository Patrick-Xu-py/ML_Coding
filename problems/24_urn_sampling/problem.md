# 24 · Draw k balls without replacement
<!-- lib: python | minutes: 35 | level: 2 -->

## Main task · What fills the empty slot?

You have a list of L distinct balls and want to draw k of them uniformly without replacement. Implement `sample_ids(balls, k, rng)`. Return the IDs in draw order and leave the L − k undrawn balls in the input list. Their relative order can change. Assume `0 <= k <= L`.

Use `rng.randrange(len(balls))` to choose one of the remaining slots on each draw. If you draw from the middle, how can you fill that slot and shorten the list in O(1) amortized time? Aim for O(k) total time and O(1) extra space beyond the returned IDs.

**Trace two draws.** Start with `[A, B, C, D, E]`. Suppose the random index is 1 on both draws. First record B, move the last ball E into its slot, and pop the tail. The bag is now `[A, E, C, D]`. Index 1 is valid again and this time draws E. The result is `[B, E]` and the remaining bag is `[A, D, C]`. Also trace a draw that selects the last slot itself.

**Interview follow-ups**

1. After you fill the hole, why does every remaining ball still have the same chance of being drawn next?
2. In a Python list, what work does `pop(i)` do when i is in the middle? How does moving the last ball into the hole change the cost?
3. Suppose you get only the integer L, the IDs are 0 through L − 1, and k is tiny compared with L. How could a dictionary record just the slots whose contents have changed?

Check the main task with `python3 mlc.py test 24 -k ids`.

## Coding follow-up A · Monte Carlo simulation

A bag holds R red balls and B blue balls. Estimate the probability of drawing exactly r reds. All counts are nonnegative, k is at most R+B, and trials is positive.

Implement `estimate_exact_red(red, blue, k, r, trials, rng)`. Start every trial with the original red and blue counts. Within a trial, let each draw change the population for the next draw. Return the fraction of trials that produce exactly r reds. Use O(1) extra space and simulate the draws using counts. An impossible event has probability zero.

**Hand check.** A bag contains two red balls and one blue ball. For two draws, the probability of two reds is `(2/3) * (1/2) = 1/3`. For zero draws, the number of reds is always zero.

**Interview follow-up.** Derive the exact probability using combinations. How would you use it to validate the simulator? How much must you increase the trial count to halve the Monte Carlo standard error?

## Coding follow-up B · Reservoir sampling

Implement `reservoir_sample(stream, k, rng)`. The caller gives you an iterator of unknown length. Return a uniform subset of k items in any order, or all items if fewer than k arrive. Sample positions, so equal-valued items at different positions are distinct candidates. Consume at most one pass and keep O(k) items. For k=0, return an empty list without advancing the stream.

**Interview follow-up.** Immediately after seeing item i (counting from 1, with i > k), what should its inclusion probability be? Explain why an earlier item's chance of remaining in the sample is also k/i.

Use `python3 mlc.py test 24 -k urn` or `-k reservoir` to check the follow-ups. All three functions use the supplied RNG.
