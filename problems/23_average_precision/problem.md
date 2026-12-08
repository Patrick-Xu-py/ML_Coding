# 23 · Average precision with ranked results and tied scores
<!-- lib: python | minutes: 25 | level: 2 -->

A search team sends you two evaluation files. One contains results in their displayed order. The other contains unsorted model scores, and several documents can have the same score. Implement both versions of binary average precision (AP) in plain Python.

## Part 1 · Evaluate a displayed ranking

Implement `ranked_ap(labels, total_relevant)`. Each entry in `labels` is 0 or 1, in best-first order. At each relevant result, add the precision through that rank. Divide the sum by the number of relevant documents in the entire collection, including documents missing from the list. Return 0.0 if there are no relevant documents. Assume valid inputs and process the list in O(n) time.

For `labels=[1, 0, 1]`, the hits contribute 1/1 and 2/3. When there are two relevant documents, AP is 5/6. If a third relevant document was never retrieved, AP drops to 5/9.

## Part 2 · Evaluate score thresholds

Implement `score_ap(labels, scores)`. The two equal-length lists describe the full evaluation set. Labels are binary, scores are finite, and a larger score ranks higher. Sweep distinct scores from largest to smallest. At each threshold, admit **all examples with that score together**. Add the increase in recall multiplied by the precision after admitting the group. Return 0.0 for an empty set or a set with no positives. Aim for O(n log n) time and leave the inputs unchanged.

**Hand check.** Two examples have score 0.8. One is positive and one is negative. There is only one threshold, so recall increases by 1 at precision 1/2. AP must be 1/2 whichever example appears first in the file.

Run `python3 mlc.py test 23 -k ranked` or `python3 mlc.py test 23 -k score` to check one part.

## Interview follow-ups

1. When all scores are distinct, how would you use your ranked implementation to check the threshold implementation?
2. If every example receives the same score, how does AP relate to the fraction of positives? What happens if you break ties by input order?
3. Two queries have very different numbers of relevant documents. How does averaging their individual AP values differ from pooling their scored examples into one list?
