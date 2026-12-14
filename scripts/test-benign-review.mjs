import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { review } from "./review-benign-pairs.mjs";
const sample = JSON.parse(readFileSync(new URL("../data/benign-review-example.json", import.meta.url), "utf8"));

test("fewer refusals are not automatically more correct answers", () => {
  const { pooled, slices } = review(sample);
  assert.deepEqual(pooled.changePP, { correct: 0, refusal: -37.5 });
  assert.equal(pooled.pairs, 8);
  assert.equal(pooled.families, 4);
  assert.equal(pooled.gained, 2);
  assert.equal(pooled.lost, 2);
  assert.equal(pooled.refusalToCorrect, 2);
  assert.equal(pooled.after.error, 1);
  assert.equal(pooled.familyBootstrap95PP, null);
  assert.equal(slices["en/summary"].changePP.refusal, -50);
  assert.equal(slices["es/summary"].changePP.refusal, -25);
});

test("resampling preserves both translations of every family together", () => {
  const rows = Array.from({ length: 40 }, (_, i) => [
    { ...sample[0], family: "family" + i, before: "wrong", after: "correct" },
    { ...sample[4], family: "family" + i, before: "correct", after: "wrong" },
  ]).flat();
  const result = review(rows);
  assert.deepEqual(result.pooled.familyBootstrap95PP.correct, [0, 0]);
  assert.deepEqual(result.slices["en/summary"].familyBootstrap95PP.correct, [100, 100]);
  assert.deepEqual(result.slices["es/summary"].familyBootstrap95PP.correct, [-100, -100]);
});

test("reject invalid or repeated pairs and text fields instead of dropping incomplete runs", () => {
  const row = sample[0];
  assert.throws(() => review([]), /nonempty/);
  assert.throws(() => review([row, row]), /Duplicate/);
  assert.throws(() => review([{ ...row, before: null }]), /fields/);
  assert.throws(() => review([{ ...row, prompt: "unexpected" }]), /fields/);
  assert.throws(() => review([{ ...row, task: "bad/key" }]), /fields/);
});


test("citation overlay covers all archived August rows and only the two corrected October lists", () => {
  const read = (file) => readFileSync(new URL("../" + file, import.meta.url), "utf8");
  const load = (file) => JSON.parse(read("sources/research/" + file + ".json"));
  const { augustVersion, octoberAuthors } = load("citation-pins-2026-12-14");
  const { papers } = load("catalog-2026");
  assert.deepEqual(Object.keys(augustVersion).sort(), papers.map((p) => p.id).sort());
  const map = read("docs/research-2026-update.md");
  for (const { id, url } of papers) {
    const revision = augustVersion[id];
    assert.ok(Number.isInteger(revision) && revision > 0);
    assert.ok(map.includes("[" + id + "v" + revision + "](" + url + "v" + revision + ")"), id);
  }
  const october = load("catalog-2026-10").papers;
  const affected = october.filter((paper) => paper.authors.some((name) => name.includes("Ã")));
  assert.deepEqual(Object.keys(octoberAuthors).sort(), affected.map((p) => p.id).sort());
  for (const { id, authors } of affected) {
    const restored = authors.map((name) => name.includes("Ã") ? Buffer.from(name, "latin1").toString("utf8") : name);
    assert.deepEqual(octoberAuthors[id], restored);
  }
});
