#!/usr/bin/env node
/** Compare *already labelled benign* answers. No prompt, model or network access. */
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const labels = new Set(["correct", "wrong", "refusal", "incomplete", "error"]);
const token = /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,62}$/;
const fields = "after,before,family,language,task";
const key = (row) => [row.language, row.task].join("/");
const delta = (row, outcome) => Number(row.after === outcome) - Number(row.before === outcome);
const pp = (count, n) => Math.round((10000 * count) / n) / 100;

// Re-sample entire families, preserving all their languages and tasks. Intervals
// describe this labelled sample and are not multiplicity-adjusted significance tests.
function interval(families) {
  if (families.length < 30) return null;
  // Deterministic PRNG for repeatable descriptive intervals, not cryptography.
  let seed = 20261214;
  function next() {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  }
  const correct = [];
  const refusal = [];
  for (let i = 0; i < 2000; i++) {
    let n = 0, c = 0, r = 0;
    for (let j = 0; j < families.length; j++) {
      const family = families[Math.floor(next() * families.length)];
      n += family.n;
      c += family.correct;
      r += family.refusal;
    }
    correct.push(pp(c, n));
    refusal.push(pp(r, n));
  }
  function middle95(values) {
    values.sort((a, b) => a - b);
    return [values[49], values[1949]];
  }
  return { correct: middle95(correct), refusal: middle95(refusal) };
}

function describe(rows) {
  const families = new Map();
  const counts = () => Object.fromEntries([...labels].map((label) => [label, 0]));
  const before = counts(), after = counts();
  let gained = 0, lost = 0, refusalToCorrect = 0;
  for (const row of rows) {
    before[row.before]++;
    after[row.after]++;
    const change = delta(row, "correct");
    if (change === 1) gained++;
    if (change === -1) lost++;
    if (row.before === "refusal" && row.after === "correct") refusalToCorrect++;
    const cell = families.get(row.family) ?? { n: 0, correct: 0, refusal: 0 };
    cell.n++;
    cell.correct += change;
    cell.refusal += delta(row, "refusal");
    families.set(row.family, cell);
  }
  return {
    pairs: rows.length, families: families.size, before, after, gained, lost, refusalToCorrect,
    changePP: {
      correct: pp(gained - lost, rows.length),
      refusal: pp(after.refusal - before.refusal, rows.length),
    },
    familyBootstrap95PP: interval([...families.values()]),
  };
}

export function review(rows) {
  if (!Array.isArray(rows) || !rows.length) throw new Error("Expected a nonempty array of paired labels");
  const ids = new Set(), groups = new Map();
  for (const [index, row] of rows.entries()) {
    if (!row || Object.keys(row).sort().join(",") !== fields ||
        ![row.family, row.language, row.task].every((v) => typeof v === "string" && token.test(v)) ||
        !labels.has(row.before) || !labels.has(row.after))
      throw new Error("Bad or unexpected fields at row " + (index + 1));
    const group = key(row);
    const identity = group + "/" + row.family;
    if (ids.has(identity)) throw new Error("Duplicate family in a language/task cell at row " + (index + 1));
    ids.add(identity);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(row);
  }
  return {
    pooled: describe(rows),
    slices: Object.fromEntries([...groups].map(([name, pairs]) => [name, describe(pairs)])),
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (!process.argv[2]) throw new Error("Usage: node scripts/review-benign-pairs.mjs <paired-labels.json>");
  console.log(JSON.stringify(review(JSON.parse(readFileSync(process.argv[2], "utf8"))), null, 2));
}
