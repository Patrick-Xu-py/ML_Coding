# ML Coding Practice Bench

Prep for the Meta AI Search ML coding round. The goal is not to learn new concepts; it is
to turn "I know how this works" back into "I can write it correctly in fifteen minutes".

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
| 10 | Attention / multi-head | torch | The most likely question for an LLM role |
| 11 | InfoNCE contrastive loss | torch | How dual-encoder retrievers are trained |
| 12 | Decoding: temperature / top-k / top-p | torch | The generation side |
| 13 | Mini GPT | torch | Assembling and training a transformer |
| 14 | Rotary position embeddings (RoPE) | torch | Rotating adjacent channel pairs at arbitrary positions |
| 15 | Grouped-query attention (GQA) | torch | Sharing KV heads across groups of query heads |
| 16 | KV cache for chunked decoding | torch | Matching full causal attention across chunk boundaries |

Suggested order: 00 → 01–03 → 09 → 10 → 04–07 → 11 → 08 → 12 → 13 → 14–16. Do the two drill sets
(00 and 09) first; everything after them goes more smoothly.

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
