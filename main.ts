// Rubik's Cube solver for rubiks-cube-solver-01: Herbert Kociemba's two-phase algorithm (cubejs 1.3.2 port in
// twophase.mjs / cube.mjs, MIT, see NOTICE) driven far past the house baseline's first-solution stop. The set is
// solved in passes over all ten cubes. First every cube gets the baseline-beating search: the cube itself, its
// inverse and one orientation per choice of up-colour, each hunt keeping the shortest solution its node budget
// turns up. Then the cubes that are still long get deep single-view tickets on the inverse cube (the view that
// cracks hard cubes most often), in escalating sizes, shortest cubes first: a first-solution hunt at the next
// length down either finds a shorter solution quickly or spends its whole ticket, so the tickets are sized like
// lottery tickets and bounded by one global node budget for the whole set. Every candidate is verified on the
// original cube before it is kept, and the best (shortest) wins.
//
// Deterministic: all budgets are fixed node counts, stages trigger on fixed solution lengths, the global budget
// is a node count, nothing reads the clock, the environment (beyond the two directory variables) or any
// randomness, so two runs write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, FACES, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- orientations
// Each facelet's 3D position and outward normal; a face's picture right/down as seen from outside (checked
// against cube.mjs's corner/edge facelet tables: the stickers of one cubie share one position).
const GEO = {
  U: { n: [0, 1, 0], r: [1, 0, 0], d: [0, 0, 1] },
  R: { n: [1, 0, 0], r: [0, 0, -1], d: [0, -1, 0] },
  F: { n: [0, 0, 1], r: [1, 0, 0], d: [0, -1, 0] },
  D: { n: [0, -1, 0], r: [1, 0, 0], d: [0, 0, -1] },
  L: { n: [-1, 0, 0], r: [0, 0, 1], d: [0, -1, 0] },
  B: { n: [0, 0, -1], r: [-1, 0, 0], d: [0, -1, 0] },
};
const FACELETS = [];
for (const f of FACES) {
  const g = GEO[f];
  for (let row = 0; row < 3; row++) for (let col = 0; col < 3; col++)
    FACELETS.push({ pos: [0, 1, 2].map((a) => g.n[a] + g.r[a] * (col - 1) + g.d[a] * (row - 1)), n: g.n, face: f });
}
const INDEX_BY_KEY = new Map(FACELETS.map((fl, i) => [fl.pos.join(',') + '|' + fl.n.join(','), i]));
const rotX = ([x, y, z]) => [x, -z, y];
const rotY = ([x, y, z]) => [z, y, -x];

/** The 24 whole-cube rotations as {perm, rename}: newString[perm[i]] = rename(oldString[i]). */
function buildTransforms() {
  const keyOf = (rot) => [rot([1, 0, 0]), rot([0, 1, 0]), rot([0, 0, 1])].flat().join(',');
  const rots = new Map();
  const identity = (v) => v.slice();
  rots.set(keyOf(identity), identity);
  let grew = true;
  while (grew) {
    grew = false;
    for (const r of [...rots.values()]) for (const g of [rotX, rotY]) {
      const c = (v) => g(r(v));
      const k = keyOf(c);
      if (!rots.has(k)) { rots.set(k, c); grew = true; }
    }
  }
  const seen = new Map();
  for (const rot of rots.values()) {
    const perm = new Array(54);
    const rename = {};
    for (let i = 0; i < 54; i++) perm[i] = INDEX_BY_KEY.get(rot(FACELETS[i].pos).join(',') + '|' + rot(FACELETS[i].n).join(','));
    for (const f of FACES) rename[f] = FACELETS[perm[9 * FACES.indexOf(f) + 4]].face;
    const invRename = {};
    for (const f of FACES) invRename[rename[f]] = f;
    const k = perm.join(',');
    if (!seen.has(k)) seen.set(k, { perm, rename, invRename, isIdentity: perm.every((p, i) => p === i) });
  }
  return [...seen.values()];
}
const TRANSFORMS = buildTransforms();
/** One representative per choice of which colour sits on U (the two-phase search's axis). */
const REPS = [];
{
  const seenUp = new Set();
  for (const t of TRANSFORMS) {
    const up = t.invRename['U'];
    if (!seenUp.has(up)) { seenUp.add(up); REPS.push(t); }
  }
}
const applyTransform = (s, t) => {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[t.perm[i]] = t.rename[s[i]];
  return out.join('');
};
const mapBack = (t, moves) => moves.map((m) => FACES.indexOf(t.invRename[FACES[(m / 3) | 0]]) * 3 + (m % 3));

// ---------------------------------------------------------------- cube inverse
function invCube(cube) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) { inv.cp[cube.cp[i]] = i; inv.co[cube.cp[i]] = (3 - cube.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[cube.ep[i]] = i; inv.eo[cube.ep[i]] = cube.eo[i]; }
  return inv;
}
const invertMoves = (moves) => moves.slice().reverse().map((m) => { const f = (m / 3) | 0, p = m % 3; return f * 3 + (p === 0 ? 2 : p === 2 ? 0 : 1); });

// ---------------------------------------------------------------- the search (all budgets are fixed node counts)
const N1 = 6000000;    // base pass: the cube and its inverse
const N2 = 2500000;    // base pass: per orientation / inverse orientation
const HARD_CAP = 1040000000; // no deep ticket starts unless it fits under this set-wide node total
let spent = 0;
const S = (cube, opts) => { const r = solve(cube, opts); spent += r.nodes; return r; };

/** One cube's state across the passes: its best verified solution so far and the views later passes need. */
function newState(facelets) {
  const cube = Cube.fromFacelets(facelets);
  const st = { facelets, cube, inv: invCube(cube), best: null };
  st.keep = (moves) => {
    if (moves && moves.length < st.best.length && cube.clone().apply(moves).isSolved()) st.best = moves;
  };
  return st;
}

/** Base pass: the baseline's own answer as seed, then improving hunts on the cube, its inverse and the
 *  one-per-axis orientations, exactly the search that already beats the house baseline on its own. */
function basePass(st) {
  st.best = S(st.cube, { maxLength: 22, first: true }).moves; // the baseline's answer: always a valid seed
  const hunt = (target, budget, map) => {
    const r = S(target, { maxLength: st.best.length - 1, nodes: budget });
    if (r.moves) st.keep(map(r.moves));
  };
  st.keep(S(st.cube, { maxLength: 22, nodes: N1 }).moves);
  hunt(st.inv, N1, invertMoves);
  if (st.best.length >= 17) {
    for (const t of REPS) {
      if (t.isIdentity) continue;
      const c2 = Cube.fromFacelets(applyTransform(st.facelets, t));
      if (!c2) continue;
      hunt(c2, N2, (r) => mapBack(t, r));
      hunt(invCube(c2), N2, (r) => mapBack(t, invertMoves(r)));
    }
  }
}

/** A deep ticket: a first-solution hunt for one move less than the cube's best, on one view, capped in nodes.
 *  It starts only while the set-wide node total leaves room for the whole ticket under HARD_CAP. */
function ticket(st, target, cap, map, gate = Number.MAX_SAFE_INTEGER) {
  if (spent > gate || spent + cap > HARD_CAP) return;
  const r = S(target, { maxLength: st.best.length - 1, nodes: cap, first: true });
  if (r.moves) st.keep(map(r.moves));
}

initTables();
const ids = readdirSync(I).sort();
const states = new Map();
for (const id of ids) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  if (Cube.fromFacelets(facelets) === null) throw new Error(`${id}/cube.txt names no cube`);
  const st = newState(facelets);
  basePass(st);
  states.set(id, st);
}
// Deep round A: every cube still at 19+ gets a mid-size ticket on its inverse.
for (const id of ids) {
  const st = states.get(id);
  if (st.best.length >= 19) ticket(st, st.inv, 55000000, invertMoves);
}
// Deep round B: a cube at 18 gets a large inverse ticket, then a mid-size one on the cube itself.
for (const id of ids) {
  const st = states.get(id);
  if (st.best.length !== 18) continue;
  ticket(st, st.inv, 110000000, invertMoves);
  if (st.best.length === 18) ticket(st, st.cube, 60000000, (r) => r);
}
// Deep round D: the still-long cubes get one very large inverse ticket, shortest first, while budget lasts.
{
  const order = ids.filter((id) => states.get(id).best.length >= 19)
    .sort((a, b) => states.get(a).best.length - states.get(b).best.length || (a < b ? -1 : 1));
  for (const id of order) {
    const st = states.get(id);
    if (st.best.length >= 19) ticket(st, st.inv, 220000000, invertMoves, 880000000);
  }
}
// Deep round C: a cube still at 20+ gets a large ticket on the cube itself.
for (const id of ids) {
  const st = states.get(id);
  if (st.best.length >= 20) ticket(st, st.cube, 105000000, (r) => r, 900000000);
}
// Deep round E: a cube at 17 gets a small ticket on each of the inverse and the cube, while budget lasts.
for (const id of ids) {
  const st = states.get(id);
  if (st.best.length !== 17) continue;
  ticket(st, st.inv, 40000000, invertMoves, 950000000);
  if (st.best.length === 17) ticket(st, st.cube, 40000000, (r) => r, 950000000);
}
for (const id of ids) {
  const st = states.get(id);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (st.best ?? []).map(moveName).join(' ') + '\n');
}
