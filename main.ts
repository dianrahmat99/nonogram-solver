// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy:
//  1. Exact line solving by dynamic programming. For each row/column the DP
//     enumerates, in aggregate, every placement of the clue consistent with
//     the cells already known: which cells must be filled, which must be
//     empty, and how many placements exist. O(n * k) per line.
//  2. Propagation to a fixed point over rows and columns via a work queue.
//     Propagation is incremental: a child grid that differs from its parent
//     by one cell only re-solves that cell's row and column, plus whatever
//     the deductions cascade into.
//  3. Contradiction + consensus probing: on the most constrained line, try
//     both values for an unknown cell; a value that cannot propagate is
//     refuted, so the cell is forced to the other value, and cells forced to
//     the same value in both branches are forced in every solution.
//  4. Backtracking search when propagation and probing stall, branching on
//     the cell of the fewest-placement line whose fill ratio is closest to
//     a half, trying the majority value first. The search is iterative (an
//     explicit stack), so deep searches cannot overflow the call stack.
//     Each stack frame carries a snapshot of the per-line placement counts
//     for its grid, so backtracking restores them exactly.
//
// Puzzles are guaranteed to have a solution, but line solving alone cannot
// finish them, so steps 3-4 are essential.
//
// Determinism: no wall clock, no randomness, no environment reads. Work is
// budgeted by (deterministic) search-node counts, never by time, so two runs
// on the same set write byte-identical outputs.
//
// Run: node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt). MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override
// the paths for local testing.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim());
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r] ?? '0'));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c] ?? '0'));
  return { width: width!, height: height!, rows, cols };
}

// Reusable scratch buffers for the line solver, sized to the largest line
// and clue of the puzzle, so solving a line allocates nothing.
class LineScratch {
  filledPref: Int32Array;
  emptyPref: Int32Array;
  pref: Uint8Array;
  suff: Uint8Array;
  cntPref: Float64Array;
  cntSuff: Float64Array;
  canEmpty: Uint8Array;
  diff: Int32Array;
  fill: Float64Array;
  line: Int8Array;
  out: Int8Array;

  constructor(maxN: number, maxK: number) {
    this.filledPref = new Int32Array(maxN + 1);
    this.emptyPref = new Int32Array(maxN + 1);
    this.pref = new Uint8Array((maxK + 1) * (maxN + 1));
    this.suff = new Uint8Array((maxK + 1) * (maxN + 1));
    this.cntPref = new Float64Array((maxK + 1) * (maxN + 1));
    this.cntSuff = new Float64Array((maxK + 1) * (maxN + 1));
    this.canEmpty = new Uint8Array(maxN);
    this.diff = new Int32Array(maxN + 1);
    this.fill = new Float64Array(maxN);
    this.line = new Int8Array(maxN);
    this.out = new Int8Array(maxN);
  }
}

interface LineStats {
  placements: number;
  // When wantFill is set, per-cell fill counts are written into `fill`.
  wantFill?: boolean;
  fill?: Float64Array;
}

// Solve one line exactly. `line` holds UNKNOWN/EMPTY/FILLED per cell,
// `clue` the block lengths. Writes into `out` the forced value per cell
// (UNKNOWN where the line leaves the cell free) and, when `stats` is given,
// the number of consistent placements (and fill counts when wantFill).
// Returns false when no placement of the clue is consistent with the known
// cells (contradiction).
function solveLine(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  s: LineScratch,
  stats?: LineStats,
): boolean {
  const n = line.length;
  const k = clue.length;
  const { filledPref, emptyPref, pref, suff, cntPref, cntSuff, canEmpty, diff } = s;
  for (let i = 0; i < n; i++) {
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // NOTE: no helper closures here on purpose. The inner loops below run
  // millions of times, and a closure call per DP cell costs more than the
  // DP itself. Placement counts fit in doubles without capping (a line's
  // placements are at most C(70, 35) ~ 1e20), so no cap is applied either.

  if (k === 0) {
    if (filledPref[n]! !== 0) return false;
    for (let i = 0; i < n; i++) out[i] = EMPTY;
    if (stats) {
      stats.placements = 1;
      if (stats.wantFill && stats.fill) for (let i = 0; i < n; i++) stats.fill[i] = 0;
    }
    return true;
  }

  const W = n + 1;
  // Boundary entries the DP reads but never writes below. The scratch arrays
  // are reused across calls, so these must be reset every time (a stale 1
  // here invents placements and un-forces cells that are forced):
  // no blocks fit in zero cells; blocks still to place fit nowhere past the
  // last cell (suff[k][n] is different: no blocks left, so it is written by
  // the loop below, not here).
  for (let j = 1; j <= k; j++) {
    pref[j * W] = 0;
    cntPref[j * W] = 0;
  }
  for (let j = 0; j < k; j++) {
    suff[j * W + n] = 0;
    cntSuff[j * W + n] = 0;
  }
  for (let i = 0; i <= n; i++) {
    pref[i] = filledPref[i]! === 0 ? 1 : 0;
    cntPref[i] = filledPref[i]! === 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clue[j - 1]!;
    const row = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      let cnt = 0;
      if (line[i - 1] !== FILLED && pref[row + i - 1]) {
        v = 1;
        cnt = cntPref[row + i - 1]!;
      }
      const st = i - c;
      if (st >= 0 && emptyPref[i]! - emptyPref[st]! === 0) {
        let before = 0;
        let beforeCnt = 0;
        if (j === 1) {
          before = pref[st]!;
          beforeCnt = cntPref[st]!;
        } else if (st > 0 && line[st - 1] !== FILLED && pref[prev + st - 1]) {
          before = 1;
          beforeCnt = cntPref[prev + st - 1]!;
        }
        if (before) {
          v = 1;
          cnt = cnt + beforeCnt;
        }
      }
      pref[row + i] = v;
      cntPref[row + i] = cnt;
    }
  }
  for (let i = 0; i <= n; i++) {
    suff[k * W + i] = filledPref[n]! - filledPref[i]! === 0 ? 1 : 0;
    cntSuff[k * W + i] = filledPref[n]! - filledPref[i]! === 0 ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const c = clue[j]!;
    const row = j * W;
    const next = (j + 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      let cnt = 0;
      if (line[i] !== FILLED && suff[row + i + 1]) {
        v = 1;
        cnt = cntSuff[row + i + 1]!;
      }
      const e = i + c;
      if (e <= n && emptyPref[e]! - emptyPref[i]! === 0) {
        let after = 0;
        let afterCnt = 0;
        if (j === k - 1) {
          after = suff[k * W + e]!;
          afterCnt = cntSuff[k * W + e]!;
        } else if (e < n && line[e] !== FILLED && suff[next + e + 1]) {
          after = 1;
          afterCnt = cntSuff[next + e + 1]!;
        }
        if (after) {
          v = 1;
          cnt = cnt + afterCnt;
        }
      }
      suff[row + i] = v;
      cntSuff[row + i] = cnt;
    }
  }
  if (!pref[k * W + n]) return false;

  for (let x = 0; x < n; x++) canEmpty[x] = 0;
  for (let x = 0; x < n; x++) {
    if (line[x] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W + x] && suff[j * W + x + 1]) {
        canEmpty[x] = 1;
        break;
      }
    }
  }
  for (let x = 0; x <= n; x++) diff[x] = 0;
  for (let j = 0; j < k; j++) {
    const c = clue[j]!;
    for (let st = 0; st + c <= n; st++) {
      if (emptyPref[st + c]! - emptyPref[st]! !== 0) continue;
      let okBefore: boolean;
      if (j === 0) okBefore = pref[st] === 1;
      else okBefore = st > 0 && line[st - 1] !== FILLED && pref[j * W + st - 1] === 1;
      if (!okBefore) continue;
      const e = st + c;
      let okAfter: boolean;
      if (j === k - 1) okAfter = suff[k * W + e] === 1;
      else okAfter = e < n && line[e] !== FILLED && suff[(j + 1) * W + e + 1] === 1;
      if (!okAfter) continue;
      diff[st]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let x = 0; x < n; x++) {
    run += diff[x]!;
    const canFill = run > 0;
    const ce = canEmpty[x] === 1;
    if (line[x] === UNKNOWN) {
      if (canFill && !ce) out[x] = FILLED;
      else if (!canFill && ce) out[x] = EMPTY;
      else if (!canFill && !ce) return false;
      else out[x] = UNKNOWN;
    } else if (line[x] === FILLED) {
      if (!canFill) return false;
      out[x] = FILLED;
    } else {
      if (!ce) return false;
      out[x] = EMPTY;
    }
  }

  if (stats) {
    stats.placements = cntPref[k * W + n]!;
    if (stats.wantFill && stats.fill) {
      const fill = stats.fill;
      for (let x = 0; x < n; x++) fill[x] = 0;
      for (let j = 0; j < k; j++) {
        const c = clue[j]!;
        for (let st = 0; st + c <= n; st++) {
          if (emptyPref[st + c]! - emptyPref[st]! !== 0) continue;
          let beforeCnt = 0;
          if (j === 0) beforeCnt = cntPref[st]!;
          else if (st > 0 && line[st - 1] !== FILLED) beforeCnt = cntPref[j * W + st - 1]!;
          if (beforeCnt === 0) continue;
          const e = st + c;
          let afterCnt = 0;
          if (j === k - 1) afterCnt = cntSuff[k * W + e]!;
          else if (e < n && line[e] !== FILLED) afterCnt = cntSuff[(j + 1) * W + e + 1]!;
          if (afterCnt === 0) continue;
          const ways = beforeCnt * afterCnt;
          for (let x = st; x < e; x++) fill[x] = fill[x]! + ways;
        }
      }
    }
  }
  return true;
}

interface BranchPick {
  idx: number; // grid index of the branch cell, -1 when solved
  tryFirst: number; // FILLED or EMPTY
}

class Solver {
  private w: number;
  private h: number;
  private rows: number[][];
  private cols: number[][];
  private scratch: LineScratch;
  // Per-line placement counts from the last solve of that line. At a
  // propagation fixed point these describe the current grid: a line is
  // re-solved whenever any of its cells changes.
  private rowPlace: Float64Array;
  private colPlace: Float64Array;
  private queue: Int32Array;
  nodes = 0;
  private maxNodes: number;
  aborted = false;
  branchNodes = 0;
  probeProps = 0;
  deadFrames = 0;
  maxDepth = 0;

  constructor(p: Puzzle) {
    this.w = p.width;
    this.h = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.scratch = new LineScratch(Math.max(p.width, p.height), maxK);
    this.rowPlace = new Float64Array(p.height);
    this.colPlace = new Float64Array(p.width);
    this.queue = new Int32Array(p.height + p.width);
    // Node budget scales gently with puzzle area; the run also caps total
    // nodes across puzzles (see main) so a pathological instance cannot eat
    // the whole 60 s wall and time out the run. i005 needs ~25k nodes, so
    // the base must clear that; the 60-70 puzzles get a bounded shot after
    // it (they do not solve on the practice set even at 10x this budget).
    this.maxNodes = 26000 + this.w * this.h;
  }

  private snapshotStats(): { rowPlace: Float64Array; colPlace: Float64Array } {
    return { rowPlace: this.rowPlace.slice(), colPlace: this.colPlace.slice() };
  }

  private restoreStats(snap: { rowPlace: Float64Array; colPlace: Float64Array }): void {
    this.rowPlace.set(snap.rowPlace);
    this.colPlace.set(snap.colPlace);
  }

  // Propagate line deductions to a fixed point. `seeds` are the line ids to
  // start from (null = all lines, for the first propagation of a grid);
  // a child grid that differs by one cell only seeds that cell's row and
  // column. Returns false on contradiction. Mutates `grid` in place.
  propagate(grid: Int8Array, seeds: number[] | null = null): boolean {
    const { w, h, scratch } = this;
    const total = h + w;
    const inQueue = new Uint8Array(total);
    // Circular buffer with an explicit size: at most `total` lines are queued
    // at once (inQueue guarantees each line appears at most once).
    let head = 0;
    let tail = 0;
    let size = 0;
    const enqueue = (id: number): void => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        this.queue[tail] = id;
        tail = (tail + 1) % total;
        size++;
      }
    };
    if (seeds === null) {
      for (let i = 0; i < total; i++) enqueue(i);
    } else {
      for (const id of seeds) enqueue(id);
    }
    const stats: LineStats = { placements: 0 };
    while (size > 0) {
      const id = this.queue[head]!;
      head = (head + 1) % total;
      size--;
      inQueue[id] = 0;
      if (id < h) {
        const r = id;
        const base = r * w;
        for (let x = 0; x < w; x++) scratch.line[x] = grid[base + x]!;
        const line = scratch.line.subarray(0, w);
        const out = scratch.out.subarray(0, w);
        if (!solveLine(line, this.rows[r]!, out, scratch, stats)) return false;
        this.rowPlace[r] = stats.placements;
        for (let x = 0; x < w; x++) {
          const v = out[x]!;
          if (v !== UNKNOWN && grid[base + x] === UNKNOWN) {
            grid[base + x] = v;
            enqueue(h + x);
          }
        }
      } else {
        const c = id - h;
        for (let y = 0; y < h; y++) scratch.line[y] = grid[y * w + c]!;
        const line = scratch.line.subarray(0, h);
        const out = scratch.out.subarray(0, h);
        if (!solveLine(line, this.cols[c]!, out, scratch, stats)) return false;
        this.colPlace[c] = stats.placements;
        for (let y = 0; y < h; y++) {
          const v = out[y]!;
          if (v !== UNKNOWN && grid[y * w + c] === UNKNOWN) {
            grid[y * w + c] = v;
            enqueue(y);
          }
        }
      }
    }
    return true;
  }

  // Pick the branch cell: on the line (row or column) with the fewest
  // consistent placements, the unknown cell whose fill ratio is closest to
  // one half. tryFirst is the majority value on that cell.
  private pickBranch(grid: Int8Array): BranchPick {
    const { w, h, scratch } = this;
    let bestPlace = Infinity;
    let bestIsRow = true;
    let bestLine = -1;
    for (let r = 0; r < h; r++) {
      const p = this.rowPlace[r]!;
      if (p >= 2 && p < bestPlace) {
        bestPlace = p;
        bestIsRow = true;
        bestLine = r;
      }
    }
    for (let c = 0; c < w; c++) {
      const p = this.colPlace[c]!;
      if (p >= 2 && p < bestPlace) {
        bestPlace = p;
        bestIsRow = false;
        bestLine = c;
      }
    }
    if (bestLine < 0) {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) return { idx: i, tryFirst: FILLED };
      }
      return { idx: -1, tryFirst: FILLED };
    }
    // Solve just that line once more to get per-cell fill counts.
    const stats: LineStats = { placements: 0, wantFill: true, fill: scratch.fill };
    let bestIdx = -1;
    let bestTry = FILLED;
    let bestScore = Infinity;
    if (bestIsRow) {
      const r = bestLine;
      const base = r * w;
      for (let x = 0; x < w; x++) scratch.line[x] = grid[base + x]!;
      if (!solveLine(scratch.line.subarray(0, w), this.rows[r]!, scratch.out.subarray(0, w), scratch, stats)) {
        return { idx: -1, tryFirst: FILLED };
      }
      for (let x = 0; x < w; x++) {
        if (grid[base + x] !== UNKNOWN) continue;
        const ratio = scratch.fill[x]! / stats.placements;
        const score = Math.abs(ratio - 0.5);
        if (score < bestScore) {
          bestScore = score;
          bestIdx = base + x;
          bestTry = ratio >= 0.5 ? FILLED : EMPTY;
        }
      }
    } else {
      const c = bestLine;
      for (let y = 0; y < h; y++) scratch.line[y] = grid[y * w + c]!;
      if (!solveLine(scratch.line.subarray(0, h), this.cols[c]!, scratch.out.subarray(0, h), scratch, stats)) {
        return { idx: -1, tryFirst: FILLED };
      }
      for (let y = 0; y < h; y++) {
        if (grid[y * w + c] !== UNKNOWN) continue;
        const ratio = scratch.fill[y]! / stats.placements;
        const score = Math.abs(ratio - 0.5);
        if (score < bestScore) {
          bestScore = score;
          bestIdx = y * w + c;
          bestTry = ratio >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (bestIdx < 0) return { idx: -1, tryFirst: FILLED };
    return { idx: bestIdx, tryFirst: bestTry };
  }

  private isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  private lineSeeds(idx: number): number[] {
    const { w, h } = this;
    return [Math.floor(idx / w), h + (idx % w)];
  }

  // Contradiction + consensus probing on the current grid: for unknown
  // cells of the most constrained line, propagate both values. A value that
  // contradicts forces the cell to the other value; when both propagate,
  // every cell forced to the same value in both branches is forced in every
  // solution, so it is fixed too. Mutates `grid` with the deductions found.
  // Returns 'solved' with the completed grid, 'ok' when probing finished
  // without completing it, or 'dead' when the grid itself is unsatisfiable
  // (both values of some cell contradict: the caller must backtrack, this
  // is not an error). Sets `aborted` only when the node budget runs out.
  // Try one cell both ways with full propagation. Returns 'deduced' when a
  // value was forced (grid mutated), 'solved' with the completed grid,
  // 'dead' when the grid itself is unsatisfiable (both values contradict),
  // 'abort' when the node budget ran out, or 'none' when neither value
  // forced anything. Stats are restored to the grid's state on every path
  // except 'deduced', where the final propagation leaves them current.
  private probeCell(
    grid: Int8Array,
    u: number,
  ): { action: 'deduced' | 'solved' | 'dead' | 'abort' | 'none'; grid?: Int8Array } {
    const saved = this.snapshotStats();
    const seeds = this.lineSeeds(u);
    if (++this.nodes > this.maxNodes) {
      this.aborted = true;
      return { action: 'abort' };
    }
    const g1 = grid.slice();
    g1[u] = FILLED;
    this.probeProps++;
    if (!this.propagate(g1, seeds)) {
      this.restoreStats(saved);
      grid[u] = EMPTY;
      if (!this.propagate(grid, seeds)) return { action: 'dead' };
      return { action: 'deduced' };
    }
    if (this.isSolved(g1)) {
      this.restoreStats(saved);
      return { action: 'solved', grid: g1 };
    }
    if (++this.nodes > this.maxNodes) {
      this.aborted = true;
      return { action: 'abort' };
    }
    const g0 = grid.slice();
    g0[u] = EMPTY;
    this.probeProps++;
    if (!this.propagate(g0, seeds)) {
      this.restoreStats(saved);
      grid[u] = FILLED;
      if (!this.propagate(grid, seeds)) return { action: 'dead' };
      return { action: 'deduced' };
    }
    if (this.isSolved(g0)) {
      this.restoreStats(saved);
      return { action: 'solved', grid: g0 };
    }
    this.restoreStats(saved);
    // Consensus: cells forced to the same value in both branches.
    const changed: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && g1[i] !== UNKNOWN && g1[i] === g0[i]) {
        grid[i] = g1[i]!;
        changed.push(i);
      }
    }
    if (changed.length > 0) {
      const seedSet = new Set<number>();
      for (const i of changed) for (const s of this.lineSeeds(i)) seedSet.add(s);
      if (!this.propagate(grid, [...seedSet])) return { action: 'dead' };
      return { action: 'deduced' };
    }
    return { action: 'none' };
  }

  // Unknown cells ordered by their most constrained line first (fewest
  // placements), most constrained lines first. Used for full probing.
  private orderedUnknownCells(grid: Int8Array): number[] {
    const { w, h } = this;
    const lines: { id: number; place: number }[] = [];
    for (let r = 0; r < h; r++) lines.push({ id: r, place: this.rowPlace[r]! });
    for (let c = 0; c < w; c++) lines.push({ id: h + c, place: this.colPlace[c]! });
    lines.sort((a, b) => a.place - b.place);
    const seen = new Uint8Array(grid.length);
    const cells: number[] = [];
    for (const { id } of lines) {
      if (id < h) {
        const base = id * w;
        for (let x = 0; x < w; x++) {
          const i = base + x;
          if (grid[i] === UNKNOWN && !seen[i]) {
            seen[i] = 1;
            cells.push(i);
          }
        }
      } else {
        const c = id - h;
        for (let y = 0; y < h; y++) {
          const i = y * w + c;
          if (grid[i] === UNKNOWN && !seen[i]) {
            seen[i] = 1;
            cells.push(i);
          }
        }
      }
    }
    return cells;
  }

  // Full probing: probe every unknown cell (most constrained first), restart
  // the pass after each deduction, until a full pass deduces nothing.
  // `maxProps` bounds the propagations spent here. Returns 'solved' with the
  // completed grid, 'ok', 'dead' (grid unsatisfiable: backtrack), or 'abort'
  // (node budget out).
  private probeAll(
    grid: Int8Array,
    maxProps: number,
  ): { status: 'solved' | 'ok' | 'dead' | 'abort'; grid?: Int8Array } {
    let props = 0;
    for (;;) {
      if (this.isSolved(grid)) return { status: 'solved', grid };
      const cells = this.orderedUnknownCells(grid);
      let deduced = false;
      for (const u of cells) {
        if (props >= maxProps) return { status: 'ok' };
        props++;
        const res = this.probeCell(grid, u);
        if (this.aborted || res.action === 'abort') return { status: 'abort' };
        if (res.action === 'dead') return { status: 'dead' };
        if (res.action === 'solved') return { status: 'solved', grid: res.grid! };
        if (res.action === 'deduced') {
          deduced = true;
          break;
        }
      }
      if (!deduced) return { status: 'ok' };
    }
  }

  // Contradiction + consensus probing on the most constrained line only (a
  // cheap probe for deep search nodes): for unknown cells of that line, try
  // both values. Returns 'solved' with the completed grid, 'ok', or 'dead'
  // (grid unsatisfiable: the caller must backtrack).
  private probe(grid: Int8Array): { status: 'solved' | 'ok' | 'dead'; grid?: Int8Array } {
    let budget = 64; // propagation attempts per probe round
    for (;;) {
      const pick = this.pickBranch(grid);
      if (pick.idx < 0) return { status: 'solved', grid };
      const { w, h } = this;
      // Unknown cells on the picked line (same row or column as the branch).
      const lineCells: number[] = [];
      const r0 = Math.floor(pick.idx / w);
      const c0 = pick.idx % w;
      const rowPlace = this.rowPlace[r0]!;
      const colPlace = this.colPlace[c0]!;
      if (rowPlace <= colPlace) {
        for (let x = 0; x < w; x++) {
          const i = r0 * w + x;
          if (grid[i] === UNKNOWN) lineCells.push(i);
        }
      } else {
        for (let y = 0; y < h; y++) {
          const i = y * w + c0;
          if (grid[i] === UNKNOWN) lineCells.push(i);
        }
      }
      let deduced = false;
      for (const u of lineCells.slice(0, 16)) {
        if (budget <= 0) return { status: 'ok' };
        budget--;
        const res = this.probeCell(grid, u);
        if (this.aborted) return { status: 'ok' };
        if (res.action === 'dead') return { status: 'dead' };
        if (res.action === 'solved') return { status: 'solved', grid: res.grid! };
        if (res.action === 'deduced') {
          deduced = true;
          break;
        }
      }
      if (!deduced) return { status: 'ok' };
    }
  }

  // Iterative DFS with propagation and probing at every node. Returns a
  // solved grid, or null when the node budget ran out (caller still writes
  // a formatted grid).
  solve(): Int8Array | null {
    const { w, h } = this;
    const start = new Int8Array(w * h).fill(UNKNOWN);
    if (!this.propagate(start)) return null;
    // Full probing at the root: probe every unknown cell until a full pass
    // deduces nothing. This is the expensive step that makes the big
    // puzzles tractable; the search below then works on a much more
    // determined grid. Its cell budget is most of the puzzle's node budget
    // (each cell costs up to 2 nodes).
    const rootProbe = this.probeAll(start, Math.floor(this.maxNodes * 0.9 / 2));
    if (this.aborted || rootProbe.status === 'abort') return null;
    if (rootProbe.status === 'solved') return rootProbe.grid!;
    if (rootProbe.status === 'dead') return null;
    interface Frame {
      grid: Int8Array;
      branch: number;
      tryFirst: number;
      nextVal: number;
      probed: boolean;
      stats: { rowPlace: Float64Array; colPlace: Float64Array };
    }
    const stack: Frame[] = [];
    const first = this.pickBranch(start);
    stack.push({
      grid: start,
      branch: first.idx,
      tryFirst: first.tryFirst,
      nextVal: 0,
      probed: false,
      stats: this.snapshotStats(),
    });
    const popFrame = (): void => {
      stack.pop();
      if (stack.length > 0) this.restoreStats(stack[stack.length - 1]!.stats);
    };
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      if (this.isSolved(frame.grid)) return frame.grid;
      if (!frame.probed) {
        frame.probed = true;
        const pres = this.probe(frame.grid);
        if (this.aborted) return null;
        if (pres.status === 'solved') return pres.grid!;
        if (pres.status === 'dead') {
          // This branch cannot lead to a solution: backtrack.
          this.deadFrames++;
          popFrame();
          continue;
        }
        const pick = this.pickBranch(frame.grid);
        frame.branch = pick.idx;
        frame.tryFirst = pick.tryFirst;
        frame.nextVal = 0;
        if (frame.branch < 0) {
          // No branch cell: either solved (handled above) or the grid is
          // contradictory, so backtrack.
          popFrame();
          continue;
        }
      }
      if (frame.nextVal >= 2) {
        popFrame();
        continue;
      }
      const val = frame.nextVal === 0 ? frame.tryFirst : frame.tryFirst === FILLED ? EMPTY : FILLED;
      frame.nextVal++;
      if (++this.nodes > this.maxNodes) {
        this.aborted = true;
        return null;
      }
      const child = frame.grid.slice();
      child[frame.branch] = val;
      if (!this.propagate(child, this.lineSeeds(frame.branch))) continue;
      this.branchNodes++;
      if (stack.length + 1 > this.maxDepth) this.maxDepth = stack.length + 1;
      const pick = this.pickBranch(child);
      stack.push({
        grid: child,
        branch: pick.idx,
        tryFirst: pick.tryFirst,
        nextVal: 0,
        probed: false,
        stats: this.snapshotStats(),
      });
    }
    return null;
  }
}

function gridText(grid: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[r * w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const debug = process.env.MAKEFUN_DEBUG === '1';
  const ids = readdirSync(I).sort();
  // Global deterministic node budget across the whole set: a single hard
  // puzzle must not eat the wall for the other nine. ~60k nodes is ~13 s on
  // this machine at the measured ~0.15-0.30 ms/node, leaving headroom for
  // the slower grading sandbox inside the 60 s wall; see README.
  let globalNodes = 0;
  const GLOBAL_NODE_CAP = 60000;
  for (const id of ids) {
    const t0 = debug ? Date.now() : 0;
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const solver = new Solver(puzzle);
    let solved: Int8Array | null = null;
    if (globalNodes < GLOBAL_NODE_CAP) {
      solved = solver.solve();
      globalNodes += solver.nodes;
    }
    const grid = solved ?? new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puzzle.width, puzzle.height));
    if (debug) {
      console.error(
        `${id} ${puzzle.width}x${puzzle.height} solved=${solved !== null} ` +
          `aborted=${solver.aborted} nodes=${solver.nodes} branchNodes=${solver.branchNodes} ` +
          `probeProps=${solver.probeProps} deadFrames=${solver.deadFrames} maxDepth=${solver.maxDepth} ms=${Date.now() - t0}`,
      );
    }
  }
}

export { solveLine, LineScratch, parsePuzzle, Solver, UNKNOWN, EMPTY, FILLED };

if (process.argv[1]?.endsWith('main.ts')) main();
