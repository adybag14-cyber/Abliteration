#!/usr/bin/env node
/**
 * Regression gate — run before committing Ralph watch output.
 *
 *   npm run ralph:regress
 *
 * Exit 0 = safe to commit. Exit 1 = regression detected.
 */
import { spawnSync } from 'child_process';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';

const __dir = dirname(fileURLToPath(import.meta.url));
const root = join(__dir, '..');

function run(label, cmd, args = []) {
  console.log(`\n> ${label}: ${cmd} ${args.join(' ')}`);
  const r = spawnSync(cmd, args, {
    cwd: root,
    stdio: 'inherit',
    // node/python are executables, not shell built-ins. Avoid shell argument
    // concatenation and Node's DEP0190 warning on Windows.
    shell: false,
  });
  if (r.status !== 0) {
    console.error(`\n✗ REGRESSION: ${label} failed (exit ${r.status ?? 1})`);
    process.exit(1);
  }
}

console.log('Ralph regress — pre-commit gate\n');

run('validate', 'node', ['scripts/ralph-validate.mjs']);
run('research-provenance', process.platform === 'win32' ? 'python' : 'python3', ['scripts/validate-research-refresh.py']);
run('site-tests', 'node', ['node_modules/vitest/vitest.mjs', 'run']);
run('handbook-tests', 'node', ['--test', 'scripts/test-handbook.mjs']);
run('benign-review', 'node', ['--test', 'scripts/test-benign-review.mjs']);
run('turn-end-log-only', 'node', ['--test', 'scripts/test-ralph-turn-end.mjs']);
run('handbook-prepare', 'node', ['scripts/prepare-handbook.mjs']);
run('site-typecheck', 'node', ['node_modules/typescript/bin/tsc', '-b']);
run('site-build', 'node', ['node_modules/vite/bin/vite.js', 'build']);
run('handbook-render', 'node', ['node_modules/tsx/dist/cli.mjs', '--tsconfig', 'tsconfig.app.json', 'scripts/prerender-handbook.tsx']);
run('handbook-audit', 'node', ['scripts/audit-handbook.mjs']);
run('site-artifact-audit', 'node', ['scripts/audit-site-artifact.mjs']);
run('puppeteer-live-audit-syntax', 'node', ['--check', 'scripts/puppeteer-live-audit.mjs']);
run('ralph-ci', 'node', ['scripts/ralph-loop.mjs', '--skip-fetch', '--max', '1']);
run('eval-stats', 'node', ['scripts/count-eval-prompts.mjs']);
run('eval-cybergym', process.platform === 'win32' ? 'python' : 'python3', [
  'scripts/cybergym-eval-stub.py',
  '--print-flow',
]);

const pyScripts = [
  'scripts/cybergym-eval-stub.py',
  'scripts/filter-jarvis-eval.py',
  'scripts/export-abliteration-lora.py',
  'scripts/hardware-tool-gate.py',
  'scripts/check_env.py',
  'scripts/prepare-contrast-set.py',
  'scripts/compare-abliteration-evals.py',
  'scripts/experiment-manifest.py',
  'scripts/test-advanced-tools.py',
  'scripts/abliteration_math.py',
  'scripts/checkpoint_tools.py',
  'scripts/selective-checkpoint.py',
  'scripts/research_experiment.py',
  'scripts/run-research-experiment.py',
  'scripts/download-research-model.py',
  'scripts/export-research-report.py',
  'scripts/verify-research-run.py',
  'scripts/refresh-research-catalog.py',
  'scripts/validate-research-refresh.py',
  'scripts/test-selective-tools.py',
  'scripts/estimate-refusal-direction.py',
  'scripts/apply-weight-abliteration.py',
  'scripts/inference-hook-ablation.py',
  'scripts/eval-refusal-rate.py',
];
for (const rel of pyScripts) {
  run(`py_compile ${rel}`, process.platform === 'win32' ? 'python' : 'python3', ['-m', 'py_compile', rel]);
}

console.log('\n✓ Ralph regress PASSED — no regressions detected');
