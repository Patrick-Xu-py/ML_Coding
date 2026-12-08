# General ML Coding Prep

Practice implementing machine learning algorithms for coding interviews in Python, NumPy,
and PyTorch. Start with array operations such as masked means, per-row indexing, and
shuffled batches. Then use those skills to train models, evaluate predictions, build
retrievers, or implement transformer layers.

## Quick start

Open a terminal in this folder, in the Python environment you normally run torch in:

```bash
python3 mlc.py serve
```

A browser tab opens at `http://127.0.0.1:8765/`. Leave the terminal open while you
practice and stop it with Ctrl+C. Everything runs on your own machine and the page works
offline.

**numpy and torch.** The bottom of the problem list shows which Python runs the tests and
whether numpy and torch are available. If either is missing, press **Install numpy and
torch** there (or run `python3 mlc.py setup`). That creates a private environment in
`~/.mlc-practice/venv` and installs both into it; nothing else on your computer changes,
and from then on the tests run in that environment. To undo it, delete `~/.mlc-practice`.

## NumPy tutorial

Choose **NumPy tutorial** in the sidebar or run `python3 mlc.py tutorial numpy` to list nine lessons, grouped by the skill they train. Each has a worked example, a shape prediction, an exercise, hints, and runnable tests. Start with `python3 mlc.py start N1` and check your solution with `python3 mlc.py test N1`.

| Skill | Lesson | What you practice | Practice problems |
|---|---|---|---|
| Broadcasting | N1 | Per-feature offsets and per-example weights | 00, 02 |
| Broadcasting | N2 | Drills: predict twelve shapes, write five one-liners, then answer checked follow-ups on why they work | 00 |
| Broadcasting | N3 | Insert singleton axes to compare all pairs of vectors | 00, 03 |
| Axis reductions | N4 | Reduce rows with `axis` and `keepdims` for a stable softmax | 00, 01 |
| Indexing and masking | N5 | Mask invalid scores and gather the best choice per row | 00, 04 |
| Sorting and top-k | N6 | `argsort`, `argpartition` and `take_along_axis` for the top k per row | 00, 04, 05 |
| Reshaping and axes | N7 | Split, reorder and merge axes with `reshape` and `transpose` | 10 |
| Matrix products | N8 | Batched `@` and `einsum` for query-key scores | 04, 10 |
| Numerical stability | N9 | Log-sum-exp and a log-softmax that stays finite | 01, 11 |

N2 is different from the others: it has three parts in one file. You predict result shapes without running NumPy, implement five functions whose tests use square inputs to expose a wrong axis, and then fill in follow-up answers that the tests also check. After it, say `review N2` in the Claude chat.

## PyTorch tutorial

Choose **PyTorch tutorial** in the browser sidebar for six hands-on lessons. Each lesson has a worked example, a short exercise, progressive hints, and tests. Read them in order or jump to the operation you need. Lesson progress is tracked separately from the numbered problems.

| Lesson | Skill | Practice problems |
|---|---|---|
| T1 | Slice batches into next-token inputs and targets | 13 |
| T2 | Reduce and broadcast along an axis | 09, 14 |
| T3 | Gather one class score per token | 09, 12 |
| T4 | Mask and normalize attention scores | 10, 15, 16 |
| T5 | Split heads and multiply batches of matrices | 10, 15 |
| T6 | Trace gradients and take an optimizer step | 09, 13 |

From the terminal, run `python3 mlc.py tutorial` to list the lessons, `python3 mlc.py start T1` to begin, and `python3 mlc.py test T1` to check your work. The same lesson ID works with `hint`, `ref`, and `reset`.

## The browser interface

| Area | What it does |
|---|---|
| Problem list (left) | All problems with their status: started, tests passing so far, solved, solved on the first run, and the time it took |
| Start the clock | A problem shows only its title until you start it, so the timer covers reading the statement too |
| Problem tab | The statement and the follow-up questions an interviewer is likely to ask |
| Editor | Your `solution.py`. It saves by itself as you type; Cmd/Ctrl + S saves at once |
| Run tests | Cmd/Ctrl + Enter. One square per test, then each failing test with its message and the line of your code that raised |
| Clock | Time on this problem against the target; it stops when every test passes |
| Pause / Resume | Pause saves pending edits and opens a break screen. Resume returns to the exercise. Active time excludes breaks, including time spent with the page closed. |
| Hints tab | Three canned hints, from a nudge to nearly the full answer, opened one at a time |
| Ask Claude tab | A box for your questions, and Claude's review of this problem once you have asked for one |
| Reference tab | The reference solution (opening it is recorded) |
| Reset | Archives your attempt to `attempts/`, restores the empty stub and restarts the clock |

You can still edit `solution.py` in your own editor; the page picks the change up.

## The same thing from the terminal

Every action in the page has a command, and both write to the same log.

| Command | What it does |
|---|---|
| `python3 mlc.py setup` | Install numpy and torch into the private environment |
| `python3 mlc.py doctor` | Show which Python runs the tests and whether numpy and torch are available |
| `python3 mlc.py` | List all problems with status, number of runs, time taken, hints used |
| `python3 mlc.py start 3` | Start problem 03 (`start kmeans` works too). `-o` opens your editor, `-q` skips printing the statement |
| `python3 mlc.py next` | Start the first problem you have not solved yet |
| `python3 mlc.py test 3` | Run the tests. `-k grad` runs only tests with "grad" in the name |
| `python3 mlc.py hint 3` | Reveal the next canned hint |
| `python3 mlc.py ref 3` | Print the reference solution (logged as "peeked") |
| `python3 mlc.py reset 3` | Archive your attempt, restart from the empty stub, restart the clock |

Each problem lives in `problems/NN_name/`:

| File | Purpose |
|---|---|
| `problem.md` | The statement, plus follow-up questions an interviewer is likely to ask |
| `solution.py` | **Your code** (created when you start the problem) |
| `tests.py` | The tests. Do not read them before solving — they inevitably give things away |
| `hints.md` | Canned hints; reveal them one at a time with the `hint` command |
| `questions.md` | What you typed in the Ask Claude tab |
| `review.md` | Claude's feedback on your solution (appears after you ask for a review) |

Reference solutions are in `reference/`. `CHEATSHEET.md` is a quick reference for the NumPy
and PyTorch idioms these problems use.

## Talking to Claude

The page cannot call Claude by itself: you talk to Claude in the Claude chat, and Claude
reads and writes this folder. So **you never need to paste code**.

1. Type your questions in the **Ask Claude** tab (or leave `# Q: ...` comments in your code).
2. Say one line in the Claude chat, for example `review 3`. The tab has a copy button for it.
3. Claude reads your `solution.py`, your questions, the latest test output and the log of
   how long you took, how many runs you needed and which hints you opened.
4. Claude's answer is written to `review.md` and appears in the Ask Claude tab within a few
   seconds, with a dot on the tab if you are looking elsewhere.

Say this in the chat:

| You say | Claude does |
|---|---|
| `review 3` | Reads your `solution.py`, the test results and the log, and gives feedback the way an interviewer would grade it: correctness, edge cases, complexity, vectorization, clarity, and how to talk through it. Also saved to `review.md` |
| `hint 3` | Looks at **your current code** and gives the next nudge without handing over the answer |
| `why does test xxx fail in 3` | Points at the exact line |
| `mock` or `mock retrieval` | Writes a new problem you have not seen into `problems/`, timed. Afterwards Claude plays interviewer and asks follow-ups |
| `add a problem on <topic>` | Adds a new tested problem, e.g. beam search, LoRA, RRF |
| `explain <concept>` | A short concept-to-code refresher |
| `progress` | Reads the log and summarizes what was not solved first try, where the time went, and what to practice next |

**Asking questions inside your code**: while you write, leave a line such as
`# Q: why keepdims here?` instead of stopping to switch tabs. The next time you say
`review 3`, Claude answers every `# Q:` in the file along with the Ask Claude box.

## Problems

| # | Problem | Lib | Why it is here |
|---|---|---|---|
| 00 | NumPy drills | numpy | Broadcasting, `axis`, fancy indexing, `argpartition` — getting your hands back |
| 01 | Softmax + cross-entropy | numpy | Numerical stability, deriving the gradient |
| 02 | Logistic regression + SGD | numpy | A model and its training loop from scratch |
| 03 | K-Means | numpy | Classic ML-coding question; empty clusters, convergence |
| 04 | Dense retrieval top-k | numpy | The brute-force baseline of vector search |
| 05 | Ranking metrics | python | Recall@k, MRR, AP, NDCG |
| 06 | ROC AUC + grouped AUC | numpy | O(N log N), handling ties |
| 07 | BM25 + inverted index | python | The lexical retrieval baseline |
| 08 | MLP with manual backprop | numpy | Chain rule, shapes, gradient checking |
| 09 | PyTorch drills | torch | `gather`, masks, padding, the training step |
| 10 | Attention / multi-head | torch | Scaled dot-product attention, masking, and splitting attention heads |
| 11 | InfoNCE contrastive loss | torch | How dual-encoder retrievers are trained |
| 12 | Decoding: temperature / top-k / top-p | torch | The generation side |
| 13 | Mini GPT | torch | Assembling and training a transformer |
| 14 | Rotary position embeddings (RoPE) | torch | Rotating adjacent channel pairs at arbitrary positions |
| 15 | Grouped-query attention (GQA) | torch | Sharing KV heads across groups of query heads |
| 16 | KV cache for chunked decoding | torch | Matching full causal attention across chunk boundaries |
| 17 | Multi-head cross-attention | torch | Attending to encoder states and reusing projected source keys and values |
| 18 | Masked attention | numpy | Combine causal and padding masks, predict how masking affects outputs, and prevent leakage between packed documents |
| 19 | GRPO loss | torch | Normalize rewards within each prompt and implement the clipped policy objective with a reference KL penalty |
| 20 | OPD loss | torch | Train on student-sampled tokens using a frozen teacher's log probabilities and a reverse-KL policy gradient |
| 21 | LayerNorm | torch | Normalize trailing feature dimensions independently for each token and learn the affine transform |
| 22 | BatchNorm1d | torch | Normalize per channel and maintain running statistics for inference |
| 23 | Average precision | python | Evaluate a displayed ranking, account for missing positives, and handle tied model scores |
| 24 | Sampling without replacement | python | Draw k balls by filling each selected slot from the tail, then explore urn simulation and reservoir sampling |
| 25 | Multi-head attention from scratch | torch | Write all four projections, split and merge heads, and implement masked scaled dot-product attention |
| 26 | K-nearest-neighbor classification | numpy | Select neighbors and resolve distance and voting ties |
| 27 | Sparse dot products and matrix multiplication | python | Accumulate contributions from overlapping nonzero coordinates |
| 28 | Conv2d and Gaussian image filtering | numpy | Contract image patches and implement a normalized blur |
| 29 | AdamW and a warmup-cosine schedule | numpy | Track optimizer moments, decouple weight decay, and schedule the learning rate |
| 30 | Beam search | numpy | Expand live prefixes, retire EOS, and rank completed sequences |
| 31 | Rolling mean and local minimum | python | Maintain a streaming window and find a local minimum in logarithmic time |
| 32 | LayerNorm backward and RMSNorm | numpy | Derive input and affine gradients and check them by finite differences |

## Practice paths

| Focus | Suggested order |
|---|---|
| ML fundamentals | Start with NumPy drills (00), implement softmax and logistic regression (01–02), then practice clustering (03), evaluation (06), and backpropagation (08). |
| Search and ranking | Implement dense retrieval (04), measure ranking quality (05), build a lexical index (07), then try contrastive training (09 → 11). |
| Transformers and generation | Start with PyTorch drills and attention (09–10), implement sampling and a mini GPT (12–13), then explore position embeddings, attention variants, and KV caching (14–17). |

## Practicing the way the interview runs

1. **Talk before you type.** Restate the problem in a sentence or two (out loud), confirm
   the input and output shapes, and state your plan and its complexity.
2. **Write everything, then run.** In a real interview you often cannot run repeatedly.
   Finish the whole problem, trace a tiny example in your head, and only then press Run
   tests for the first time. The "first try" marker in the problem list tracks exactly this.
3. **Watch the target time.** Going over is fine, but know where the time went: a forgotten
   API, a wrong shape, an edge case?
4. **Redo the next day.** For anything that was not a first-try pass, press Reset and write
   it again. That is worth more than a new problem.
5. **Prepare the follow-ups.** Every `problem.md` ends with follow-up questions. After
   solving, try to answer each in two or three sentences, and ask Claude about any you are
   unsure of.
