// Nonogram solver: exact line propagation (forward/backward DP over each
// clue) to a fixed point, then deterministic depth-first search. Branching
// tries whole-line placements of the most constrained line first, falling
// back to a single cell when a line has too many placements. Work is
// budgeted by counting line solves, never by the clock, so two runs on the
// same set write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const first = lines[0]!.trim().split(/\s+/);
  const width = Number(first[0]);
  const height = Number(first[1]);
  const clueOf = (line: string): Clue => {
    const t = line.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clueOf(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clueOf(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function cluesOfLine(cells: Int8Array): Clue {
  const out: Clue = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: Clue, b: Clue): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// One line against its clue: writes every cell all consistent placements
// agree on into `out` (UNKNOWN where placements disagree). Returns false
// when no placement fits the known cells.
class LineWorker {
  private filledBefore = new Int32Array(0);
  private emptyBefore = new Int32Array(0);
  private fwd = new Uint8Array(0);
  private bwd = new Uint8Array(0);
  private canEmpty = new Uint8Array(0);
  private fillMark = new Int32Array(0);

  solve(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    if (this.filledBefore.length < L + 1) {
      this.filledBefore = new Int32Array(L + 1);
      this.emptyBefore = new Int32Array(L + 1);
    }
    // Allocated on their own lengths: another method may have grown the
    // prefix arrays first, and a zero-length scratch array silently drops
    // every write, which made solve() report contradictions that were
    // not there.
    if (this.canEmpty.length < L) this.canEmpty = new Uint8Array(L);
    if (this.fillMark.length < L + 1) this.fillMark = new Int32Array(L + 1);
    const filledBefore = this.filledBefore;
    const emptyBefore = this.emptyBefore;
    for (let i = 0; i < L; i++) {
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;

    const w1 = L + 1;
    if (this.fwd.length < (k + 1) * w1) this.fwd = new Uint8Array((k + 1) * w1);
    const fwd = this.fwd;
    // fwd[j*w1+i]: first j blocks fit inside the first i cells.
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * w1;
      const prev = (j - 1) * w1;
      fwd[base] = 0; // no block fits in zero cells; the slot is never written below
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * w1 + L] !== 1) return false;

    const w2 = L + 2;
    if (this.bwd.length < (k + 1) * w2) this.bwd = new Uint8Array((k + 1) * w2);
    const bwd = this.bwd;
    // bwd[j*w2+i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * w2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * w2;
      const next = (j + 1) * w2;
      bwd[base + L] = 0; // no block fits in an empty suffix; never written below
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * w2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    canEmpty.fill(0);
    fillMark.fill(0);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * w1 + c] === 1 && bwd[j * w2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * w1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * w2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * w2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const canFill = run > 0;
      const emptyOk = canEmpty[c] === 1;
      if (line[c] === FILLED && !canFill) return false;
      if (line[c] === EMPTY && !emptyOk) return false;
      if (!canFill && !emptyOk) return false;
      out[c] = line[c] !== UNKNOWN ? line[c] : canFill && emptyOk ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    return true;
  }

  private fwdC = new Float64Array(0);
  private bwdC = new Float64Array(0);
  private markC = new Float64Array(0);

  // Placement counts per cell: fill[c] becomes the number of placements of
  // the line (capped at CAP) in which cell c is filled. Returns the total
  // number of placements (capped), or 0 when none fits.
  marginals(line: Int8Array, clue: Clue, fill: Float64Array): number {
    const CAP = 1000000;
    const L = line.length;
    const k = clue.length;
    const filledBefore = this.filledBefore;
    const emptyBefore = this.emptyBefore;
    if (filledBefore.length < L + 1) {
      this.filledBefore = new Int32Array(L + 1);
      this.emptyBefore = new Int32Array(L + 1);
    }
    for (let i = 0; i < L; i++) {
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
    const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
    const w1 = L + 1;
    if (this.fwdC.length < (k + 1) * w1) this.fwdC = new Float64Array((k + 1) * w1);
    const fwd = this.fwdC;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * w1;
      const prev = (j - 1) * w1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwd[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
        }
        fwd[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = fwd[k * w1 + L];
    if (total === 0) return 0;
    const w2 = L + 2;
    if (this.bwdC.length < (k + 1) * w2) this.bwdC = new Float64Array((k + 1) * w2);
    const bwd = this.bwdC;
    for (let i = 0; i <= L; i++) bwd[k * w2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * w2;
      const next = (j + 1) * w2;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwd[k * w2 + e];
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
        }
        bwd[base + i] = v > CAP ? CAP : v;
      }
    }
    if (this.markC.length < L + 1) this.markC = new Float64Array(L + 1);
    const mark = this.markC;
    mark.fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[j * w1 + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * w2 + e] : e < L && line[e] !== FILLED ? bwd[(j + 1) * w2 + e + 1] : 0;
        if (right === 0) continue;
        const p = left * right;
        mark[s] += p;
        mark[e] -= p;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      fill[c] = run > CAP ? CAP : run;
    }
    return total;
  }
}

// Depth-first search over one puzzle. `work` counts line solves; the search
// stops deterministically when it passes `budget`, so the caller can move on
// to the next puzzle with a valid (if partial) answer instead of timing out.
class PuzzleSolver {
  private worker = new LineWorker();
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  work = 0;
  // Optional per-trial work cap: propagate stops with 'over' past it.
  private workCap: number | null = null;

  private puzzle: Puzzle;
  private budget: number;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.budget = budget;
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    this.rowDirty = new Uint8Array(puzzle.height);
    this.colDirty = new Uint8Array(puzzle.width);
  }

  // Propagate every dirty line to a fixed point. Returns 'solved',
  // 'stuck' or 'contradiction'; 'over' when the work budget is spent.
  // With initRows/initCols given, only those lines start dirty: a line
  // whose cells did not change since the last fixed point is already
  // consistent, so re-solving it would only burn work. With neither
  // given, every line starts dirty.
  propagate(grid: Int8Array, initRows?: Uint8Array, initCols?: Uint8Array): string {
    const { width: W, height: H, rows, cols } = this.puzzle;
    if (initRows) this.rowDirty.set(initRows); else this.rowDirty.fill(1);
    if (initCols) this.colDirty.set(initCols); else this.colDirty.fill(1);
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > (this.workCap ?? this.budget)) return 'over';
        if (!this.worker.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            this.colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > (this.workCap ?? this.budget)) return 'over';
        if (!this.worker.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            this.rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const line = new Int8Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x]!;
      if (!sameClue(cluesOfLine(line.subarray(0, W)), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      if (!sameClue(cluesOfLine(line.subarray(0, H)), cols[x]!)) return false;
    }
    return true;
  }

  // All placements of one line consistent with its known cells, as filled
  // bit masks (bit i = cell i filled). Returns null when more than `cap`
  // placements exist, so the caller can fall back to a single-cell branch.
  placements(line: Int8Array, clue: Clue, cap: number): bigint[] | null {
    const L = line.length;
    const k = clue.length;
    const out: bigint[] = [];
    // Minimum span of blocks bi..k-1 starting at or after `at`.
    const span = (bi: number): number => {
      let s = 0;
      for (let j = bi; j < k; j++) s += clue[j]! + (j > bi ? 1 : 0);
      return s;
    };
    const rec = (bi: number, at: number, mask: bigint): boolean => {
      if (out.length > cap) return false;
      if (bi === k) {
        for (let i = at; i < L; i++) if (line[i] === FILLED) return true;
        out.push(mask);
        return true;
      }
      const len = clue[bi]!;
      for (let s = at; s + span(bi) <= L; s++) {
        if (s + len > L) break;
        let ok = true;
        for (let i = at; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (ok) for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        // The cell right after a block is its separator: a known filled
        // cell there can belong to no block, so this start is invalid.
        if (ok && s + len < L && line[s + len] === FILLED) ok = false;
        if (!ok) continue;
        let m = mask;
        for (let i = s; i < s + len; i++) m |= 1n << BigInt(i);
        if (!rec(bi + 1, s + len + 1, m)) return false;
        // A known filled cell in the gap forces the next block to cover it:
        // once s passes the first filled cell at or after `at`, no later
        // start can cover it, so stop scanning starts.
        for (let i = at; i < s; i++) if (line[i] === FILLED) return true;
      }
      return true;
    };
    rec(0, 0, 0n);
    return out.length > cap ? null : out;
  }

  // Number of placements of one line consistent with its known cells,
  // capped at `cap`. Counts by block starts, so each placement is counted
  // once: at each position a placement either leaves the cell empty or
  // starts the next block there.
  countPlacements(line: Int8Array, clue: Clue, cap: number): number {
    const L = line.length;
    const k = clue.length;
    const emptyBefore = new Int32Array(L + 1);
    const filledBefore = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const w = L + 2;
    const g = new Int32Array((k + 1) * w);
    for (let i = 0; i <= L; i++) g[k * w + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let i = L; i >= 0; i--) {
        let total = 0;
        if (i < L && line[i] !== FILLED) total += g[j * w + i + 1];
        if (i + len <= L && emptyBefore[i + len] - emptyBefore[i] === 0) {
          const after = i + len + 1;
          if (after <= L) total += g[(j + 1) * w + after];
          else if (j + 1 === k) total += 1;
        }
        g[j * w + i] = total > cap ? cap + 1 : total;
      }
    }
    return g[0];
  }

  // The most constrained line: fewest unknown cells, rows before columns
  // on a tie. Returns {isRow, index, unknowns}.
  pickLine(grid: Int8Array): { isRow: boolean; index: number; unknowns: number } {
    const { width: W, height: H } = this.puzzle;
    let best = { isRow: true, index: 0, unknowns: Infinity };
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < best.unknowns) best = { isRow: true, index: y, unknowns: n };
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < best.unknowns) best = { isRow: false, index: x, unknowns: n };
    }
    return best;
  }

  private marginalCache = new Map<string, { total: number; fill: Float64Array }>();

  // Line marginals with a cache keyed by the line's exact contents: a
  // depth-first search revisits the same line in many sibling subtrees,
  // and the DP is the most expensive step per node.
  lineStats(isRow: boolean, index: number, line: Int8Array, clue: Clue, fillOut: Float64Array): number {
    let key = (isRow ? 'r' : 'c') + index + ':';
    for (let i = 0; i < line.length; i++) key += String(line[i]! + 1);
    const hit = this.marginalCache.get(key);
    if (hit) {
      fillOut.set(hit.fill);
      return hit.total;
    }
    const total = this.worker.marginals(line, clue, fillOut);
    if (this.marginalCache.size > 40000) this.marginalCache.clear();
    this.marginalCache.set(key, { total, fill: Float64Array.from(fillOut.subarray(0, line.length)) });
    return total;
  }

  // Probing: for the unknown cells of the most constrained lines, try
  // both values with propagation; force what both trials agree on, and
  // rule out a value whose trial contradicts. The grid must already be
  // at a fixed point on entry; every change tracks its dirty rows and
  // columns, so no pass ever re-solves a line that did not change.
  // Returns a propagate-like status.
  probe(grid: Int8Array): string {
    const { width: W, height: H } = this.puzzle;
    const lineBuf = new Int8Array(Math.max(W, H));
    const fillBuf = new Float64Array(Math.max(W, H));
    let pendingRows: Uint8Array | null = null;
    let pendingCols: Uint8Array | null = null;
    const markChanged = (before: Int8Array, after: Int8Array): void => {
      if (pendingRows === null) { pendingRows = new Uint8Array(H); pendingCols = new Uint8Array(W); }
      for (let i = 0; i < before.length; i++) {
        if (before[i] !== after[i]) { pendingRows[(i / W) | 0] = 1; pendingCols[i % W] = 1; }
      }
    };
    for (let pass = 0; pass < 4; pass++) {
      if (pendingRows !== null) {
        const status = this.propagate(grid, pendingRows, pendingCols!);
        pendingRows = null;
        pendingCols = null;
        if (status !== 'stuck') return status;
      }
      const totals: { isRow: boolean; index: number; total: number }[] = [];
      for (let y = 0; y < H; y++) {
        let u = 0;
        for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]!; if (lineBuf[x] === UNKNOWN) u++; }
        if (u === 0) continue;
        const t = this.lineStats(true, y, lineBuf.subarray(0, W), this.puzzle.rows[y]!, fillBuf);
        if (t === 0) return 'contradiction';
        totals.push({ isRow: true, index: y, total: t });
      }
      for (let x = 0; x < W; x++) {
        let u = 0;
        for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]!; if (lineBuf[y] === UNKNOWN) u++; }
        if (u === 0) continue;
        const t = this.lineStats(false, x, lineBuf.subarray(0, H), this.puzzle.cols[x]!, fillBuf);
        if (t === 0) return 'contradiction';
        totals.push({ isRow: false, index: x, total: t });
      }
      totals.sort((a, b) => a.total - b.total);
      const cells: number[] = [];
      const seen = new Uint8Array(W * H);
      for (const ln of totals.slice(0, 2)) {
        if (ln.isRow) for (let x = 0; x < W; x++) { const c = ln.index * W + x; if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; cells.push(c); } }
        else for (let y = 0; y < H; y++) { const c = y * W + ln.index; if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; cells.push(c); } }
        if (cells.length >= 24) break;
      }
      let changed = false;
      for (const cell of cells.slice(0, 24)) {
        if (grid[cell] !== UNKNOWN) continue;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const before = grid.slice();
        const a = grid.slice();
        a[cell] = FILLED;
        const sa = this.propagate(a, dr, dc);
        const b = grid.slice();
        b[cell] = EMPTY;
        const sb = this.propagate(b, dr, dc);
        this.workCap = null;
        if (sa === 'over' || sb === 'over') return 'over';
        if (sa === 'solved') { grid.set(a); return 'solved'; }
        if (sb === 'solved') { grid.set(b); return 'solved'; }
        if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
        if (sa === 'contradiction') { markChanged(before, b); grid.set(b); changed = true; break; }
        if (sb === 'contradiction') { markChanged(before, a); grid.set(a); changed = true; break; }
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i];
            if (pendingRows === null) { pendingRows = new Uint8Array(H); pendingCols = new Uint8Array(W); }
            pendingRows[(i / W) | 0] = 1;
            pendingCols[i % W] = 1;
            changed = true;
          }
        }
      }
      if (!changed) return 'stuck';
    }
    return 'stuck';
  }

  search(grid: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array, depth = 0): boolean {
    const status = this.propagate(grid, dirtyRows, dirtyCols);
    if (status === 'solved') return true;
    if (status !== 'stuck') return false;
    const probeStatus = this.probe(grid);
    if (probeStatus === 'solved') return true;
    if (probeStatus !== 'stuck') return false;
    const { width: W, height: H } = this.puzzle;
    // Branch on the unknown cell whose row and column placements agree
    // most strongly (combined log-odds from per-line placement counts),
    // trying its majority value first: on random planted puzzles the
    // majority is usually right, so the first path rarely backtracks.
    const rowFill = new Float64Array(W * H);
    const colFill = new Float64Array(W * H);
    const rowTotal = new Float64Array(H);
    const colTotal = new Float64Array(W);
    const rowUnknowns = new Int32Array(H);
    const colUnknowns = new Int32Array(W);
    const lineBuf = new Int8Array(Math.max(W, H));
    const fillBuf = new Float64Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      let unknowns = 0;
      for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]!; if (lineBuf[x] === UNKNOWN) unknowns++; }
      rowUnknowns[y] = unknowns;
      if (unknowns === 0) continue;
      const total = this.lineStats(true, y, lineBuf.subarray(0, W), this.puzzle.rows[y]!, fillBuf);
      if (total === 0) return false;
      rowTotal[y] = total;
      for (let x = 0; x < W; x++) rowFill[y * W + x] = fillBuf[x]! / total;
    }
    for (let x = 0; x < W; x++) {
      let unknowns = 0;
      for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]!; if (lineBuf[y] === UNKNOWN) unknowns++; }
      colUnknowns[x] = unknowns;
      if (unknowns === 0) continue;
      const total = this.lineStats(false, x, lineBuf.subarray(0, H), this.puzzle.cols[x]!, fillBuf);
      if (total === 0) return false;
      colTotal[x] = total;
      for (let y = 0; y < H; y++) colFill[y * W + x] = fillBuf[y]! / total;
    }
    // Whole-line branch when some line has few placements: committing a
    // whole line per node shrinks the tree far more than one cell can.
    let bestLine: { isRow: boolean; index: number; total: number; unknowns: number } | null = null;
    for (let y = 0; y < H; y++) {
      if (rowUnknowns[y] === 0 || rowTotal[y] < 2) continue;
      if (bestLine === null || rowTotal[y] < bestLine.total || (rowTotal[y] === bestLine.total && rowUnknowns[y] < bestLine.unknowns)) {
        bestLine = { isRow: true, index: y, total: rowTotal[y], unknowns: rowUnknowns[y] };
      }
    }
    for (let x = 0; x < W; x++) {
      if (colUnknowns[x] === 0 || colTotal[x] < 2) continue;
      if (bestLine === null || colTotal[x] < bestLine.total || (colTotal[x] === bestLine.total && colUnknowns[x] < bestLine.unknowns)) {
        bestLine = { isRow: false, index: x, total: colTotal[x], unknowns: colUnknowns[x] };
      }
    }
    if (bestLine !== null && bestLine.total <= 8) {
      const len = bestLine.isRow ? W : H;
      const line = new Int8Array(len);
      const clue = bestLine.isRow ? this.puzzle.rows[bestLine.index]! : this.puzzle.cols[bestLine.index]!;
      if (bestLine.isRow) for (let x = 0; x < W; x++) line[x] = grid[bestLine.index * W + x]!;
      else for (let y = 0; y < H; y++) line[y] = grid[y * W + bestLine.index]!;
      const places = this.placements(line, clue, 64);
      if (places !== null && places.length > 1) {
        const scored = places.map((mask) => {
          let s = 0;
          for (let i = 0; i < len; i++) {
            if (line[i] !== UNKNOWN) continue;
            const cell = bestLine!.isRow ? bestLine!.index * W + i : i * W + bestLine!.index;
            // Score by the OTHER dimension's marginals only: the line's
            // own marginals make every placement of it look equally
            // likely, so only the crossing lines carry signal.
            const p = Math.min(0.999, Math.max(0.001, bestLine!.isRow ? colFill[cell] : rowFill[cell]));
            s += ((mask >> BigInt(i)) & 1n) === 1n ? Math.log(p) : Math.log(1 - p);
          }
          return { mask, s };
        });
        scored.sort((a, b) => (b.s - a.s) || (a.mask < b.mask ? -1 : a.mask > b.mask ? 1 : 0));
        for (const { mask } of scored) {
          if (this.work > this.budget) return false;
          const next = grid.slice();
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          for (let i = 0; i < len; i++) {
            if (line[i] !== UNKNOWN) continue;
            const v = ((mask >> BigInt(i)) & 1n) === 1n ? FILLED : EMPTY;
            if (bestLine!.isRow) { next[bestLine!.index * W + i] = v; dr[bestLine!.index] = 1; dc[i] = 1; }
            else { next[i * W + bestLine!.index] = v; dc[bestLine!.index] = 1; dr[i] = 1; }
          }
          if (this.search(next, dr, dc, depth + 1)) {
            grid.set(next);
            return true;
          }
        }
        return false;
      }
    }
    let bestCell = -1;
    let bestScore = -1;
    let bestValue = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const fr = Math.min(0.9999, Math.max(0.0001, rowFill[i]));
      const fc = Math.min(0.9999, Math.max(0.0001, colFill[i]));
      const lo = Math.log(fr / (1 - fr)) + Math.log(fc / (1 - fc));
      const score = Math.abs(lo);
      if (score > bestScore) {
        bestScore = score;
        bestCell = i;
        bestValue = lo > 0 ? FILLED : EMPTY;
      }
    }
    if (bestCell < 0) return false;
    for (const v of [bestValue, 1 - bestValue]) {
      if (this.work > this.budget) return false;
      const next = grid.slice();
      next[bestCell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(bestCell / W) | 0] = 1;
      dc[bestCell % W] = 1;
      if (this.search(next, dr, dc, depth + 1)) {
        grid.set(next);
        return true;
      }
    }
    return false;
  }
}

function solvePuzzle(puzzle: Puzzle, budget: number): Int8Array {
  const grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
  const solver = new PuzzleSolver(puzzle, budget);
  solver.probe(grid);
  solver.search(grid);
  return grid;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle, scaled by size and capped so the whole set stays
// well inside the wall budget on a slower machine. Deterministic: it counts
// line solves only.
function budgetFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  return Math.min(90000, Math.max(12000, cells * 25));
}

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, budgetFor(puzzle));
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
