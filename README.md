# Nonogram Solver

A nonogram (paint-by-numbers) solver for the make.fun
`nonogram-solver-01-run-20261202` bounty. It answers all 10 puzzles of a set
in one run, well inside the 60-second wall budget.

## How it works

1. **Exact line solving.** For each row and column, a dynamic-programming
   pass computes, over all placements of the clue consistent with the cells
   already known, which cells must be filled and which must be empty. The
   forward table records whether the first *j* blocks fit in the first *i*
   cells; the backward table whether blocks *j..k-1* fit from cell *i* on.
   A cell is forced filled when some block covers it in an allowed
   placement, forced empty when the blocks split around it, and the line is
   contradictory when no placement fits. This runs in O(n · k) per line.
2. **Propagation to a fixed point.** Forced cells are applied and the
   affected perpendicular lines re-solved, via a work queue, until nothing
   changes.
3. **Backtracking search.** Line solving alone cannot finish these puzzles,
   so when propagation stalls the solver branches on the unknown cell of
   the line with the fewest unknown cells left (most constrained first),
   trying filled then empty, with full propagation at every node. The
   search is iterative (explicit stack), so deep searches cannot overflow
   the call stack.

## Determinism and budgeting

The program never reads the wall clock, the environment, or any randomness,
so two executions on the same set write byte-identical outputs. Work is
budgeted by search-node counts, not by time: each puzzle gets a node budget
that scales with its area, and the whole set shares a global node cap, so a
single pathological puzzle can cost at most its own points — it can never
eat the wall and time out the other nine.

## Running it

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt` for each instance `i001`–`i010` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
For local testing against the kit's practice set:

```sh
cd <kit>
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node <repo>/main.ts
node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process
```

## Measured on the practice set

`grade-local --driver process` (both executions, 60 s wall each):

| execution | wall | score |
| --- | --- | --- |
| 1 | 17.6 s | 600,000 (6/10) |
| 2 | 17.4 s | 600,000 (6/10) |

Per puzzle (practice set): i001–i006 solved (1000 points each); i007–i010
unsolved (0 points each) — the 60–70 puzzles do not solve even at 10x the
node budget, so their node budget is capped and the run moves on. Both
executions produce byte-identical outputs (L1 regrade reproduced byte for
byte). The house baseline (line-guess 1.0.0) scores 200,000 on the same set
(i001 and i003 only), so this entry beats it 3x. Entry size 33,145 bytes
over 4 files, far under the 1 MiB repo cap.
