import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { FIXTURE_CASES, startFixtureServer } from './fixture_server.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RESULTS_PATH = path.join(__dirname, 'results', 'shipgage_1.0.0.json');
const SHIPGAGE_PKG = 'shipgage@1.0.0';

function parseJunitSummary(junitXml) {
  const types = [...junitXml.matchAll(/<failure\b[^>]*\btype="([^"]+)"/g)].map((m) => m[1]);
  const classnames = [...junitXml.matchAll(/<testcase\b[^>]*\bclassname="([^"]+)"/g)].map(
    (m) => m[1]
  );
  return {
    junit_types: [...new Set(types)].sort(),
    junit_classnames: [...new Set(classnames)].sort(),
  };
}

function spawnAsync(cmd, args, envExtra = {}, timeoutMs = 120_000) {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      env: { ...process.env, ...envExtra },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    let timedOut = false;

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill('SIGKILL');
    }, timeoutMs);

    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf8');
    });
    child.on('close', (status) => {
      clearTimeout(timer);
      resolve({ status, stdout, stderr, timedOut });
    });
  });
}

async function runCase(baseUrl, fixture, tmpRoot, modeName, envExtra) {
  const slug = `${modeName}-${fixture.id}`;
  const outDir = path.join(tmpRoot, `${slug}-specs`);
  const junitPath = path.join(tmpRoot, `${slug}-junit.xml`);
  const args = ['--yes'];
  if (process.env.SHIPGAGE_OFFLINE === '1') {
    args.push('--offline');
  }
  args.push(
    SHIPGAGE_PKG,
    '--url',
    `${baseUrl}${fixture.route}`,
    '--out-dir',
    outDir,
    '--junit',
    junitPath,
    '--max-pages',
    '1',
    '--fail-on-defect'
  );

  const t0 = performance.now();
  const proc = await spawnAsync('npx', args, envExtra, 120_000);
  const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;

  const junitXml = fs.existsSync(junitPath) ? fs.readFileSync(junitPath, 'utf8') : '';
  const { junit_types, junit_classnames } = parseJunitSummary(junitXml);
  const specFiles = fs.existsSync(outDir)
    ? fs.readdirSync(outDir).filter((f) => f.endsWith('.spec.ts'))
    : [];

  let parsedJson = null;
  const lastJsonLine = (proc.stdout || '')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.startsWith('{'))
    .at(-1);
  if (lastJsonLine) {
    try {
      parsedJson = JSON.parse(lastJsonLine);
    } catch {
      parsedJson = null;
    }
  }

  const exitCode = proc.status;
  const gateMatched = fixture.shouldFail ? exitCode === 1 : exitCode === 0;

  return {
    id: fixture.id,
    route: fixture.route,
    mode: modeName,
    should_fail: fixture.shouldFail,
    expected_vectors: fixture.expectedVectors,
    exit_code: exitCode,
    gate_matched: gateMatched,
    defects_count: parsedJson?.defectsCount ?? null,
    duration_ms_reported: parsedJson?.durationMs ?? null,
    elapsed_ms: elapsedMs,
    junit_exported: junitXml.length > 0,
    junit_types,
    junit_classnames,
    spec_files_count: specFiles.length,
    timed_out: proc.timedOut,
  };
}

function summarizeMode(cases) {
  const seeded = cases.filter((r) => r.should_fail);
  const controls = cases.filter((r) => !r.should_fail);
  return {
    total_cases: cases.length,
    gate_accuracy: `${cases.filter((r) => r.gate_matched).length}/${cases.length}`,
    seeded_recall: `${seeded.filter((r) => r.exit_code === 1).length}/${seeded.length}`,
    control_false_positives: controls.filter((r) => r.exit_code !== 0).length,
    junit_exported_count: cases.filter((r) => r.junit_exported).length,
    spec_generated_cases: cases.filter((r) => r.spec_files_count > 0).length,
    median_elapsed_ms: [...cases]
      .map((r) => r.elapsed_ms)
      .sort((a, b) => a - b)[Math.floor(cases.length / 2)],
  };
}

async function main() {
  const { baseUrl, close } = await startFixtureServer();
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'shipgage-bench-'));
  const modes = [
    { name: 'default', env: {} },
    { name: 'engine_v2', env: { QAFORGE_FF_ENGINE_V2: 'true' } },
  ];
  const byMode = {};

  try {
    for (const mode of modes) {
      const results = [];
      for (const fixture of FIXTURE_CASES) {
        const r = await runCase(baseUrl, fixture, tmpRoot, mode.name, mode.env);
        results.push(r);
        console.log(
          `[${r.gate_matched ? 'PASS' : 'MISS'}] ${mode.name}:${r.id} exit=${r.exit_code} ` +
            `defects=${r.defects_count} types=${JSON.stringify(r.junit_types)} ` +
            `specs=${r.spec_files_count} ${r.elapsed_ms}ms`
        );
      }
      byMode[mode.name] = {
        summary: summarizeMode(results),
        cases: results,
      };
    }
  } finally {
    await close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

  const output = {
    package: SHIPGAGE_PKG,
    node_version: process.version,
    modes: byMode,
  };

  fs.mkdirSync(path.dirname(RESULTS_PATH), { recursive: true });
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(output, null, 2) + '\n');
  console.log('\nSUMMARY:', JSON.stringify({
    default: byMode.default.summary,
    engine_v2: byMode.engine_v2.summary,
  }, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
