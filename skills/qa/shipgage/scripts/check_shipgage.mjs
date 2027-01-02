#!/usr/bin/env node
/**
 * Zero-dependency agent-ergonomic wrapper for shipgage@1.0.0.
 *
 * Pre-validates Node >= 20, --max-pages bounds, and SSRF-blocked URLs locally
 * (including RFC1918, link-local, 0.0.0.0, and metadata endpoints), supports
 * --dry-run, and emits compact JSON with exit-code recovery guidance.
 *
 * Exit codes:
 *   0: Passed (or --dry-run preview succeeded)
 *   1: Verified 2/2 defects found or runtime error
 *   2: Invalid arguments or blocked URL (SSRF policy)
 *   3: Incomplete coverage (skipped cross-origin frames/shadow roots)
 */

import { spawnSync } from 'node:child_process';

const EXIT_HINTS = {
  0: 'Passed (defectsCount === 0).',
  1: 'Verified 2/2 defects found (or Chromium missing). Fix defects or run: npx playwright install chromium',
  2: 'Invalid flags or URL blocked by SSRF policy. Never bypass metadata/link-local or non-HTTP(S) blocks.',
  3: 'Incomplete coverage. Review coverageGaps for cross-origin/closed-shadow surfaces.',
};

function parseArgs(argv) {
  const opts = { mode: 'audit', v2: false, allowPrivate: false, dryRun: false, json: false, maxPages: '10' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--url' && argv[i + 1]) opts.url = argv[++i];
    else if (a === '--mode' && argv[i + 1]) opts.mode = argv[++i];
    else if (a === '--max-pages' && argv[i + 1]) opts.maxPages = argv[++i];
    else if (a === '--out-dir' && argv[i + 1]) opts.outDir = argv[++i];
    else if (a === '--junit' && argv[i + 1]) opts.junit = argv[++i];
    else if (a === '--v2') opts.v2 = true;
    else if (a === '--allow-private') opts.allowPrivate = true;
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--json') opts.json = true;
    else return { error: `Unknown or incomplete flag: ${a}` };
  }
  return opts;
}

function isLinkLocalMetadata(host) {
  const h = host.toLowerCase();
  if (h === '169.254.169.254' || h === '169.254.170.2' || h === 'metadata.google.internal') {
    return true;
  }
  return /^169\.254\.\d{1,3}\.\d{1,3}$/.test(h);
}

function isPrivateOrLoopback(host) {
  const h = host.toLowerCase().replace(/^\[|\]$/g, '');
  if (h === 'localhost' || h === '0.0.0.0' || h === '::1' || h === '::') return true;
  if (/^fe[89ab][0-9a-f]:/.test(h) || /^f[cd][0-9a-f]{2}:/.test(h)) return true;
  const m = h.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/);
  if (!m) return false;
  const [a, b] = [Number(m[1]), Number(m[2])];
  if (a === 127 || a === 10 || a === 0) return true;
  if (a === 192 && b === 168) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  return false;
}

function validateUrl(raw, allowPrivate) {
  let u;
  try {
    u = new URL(raw);
  } catch {
    return `Invalid URL: ${raw}`;
  }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') {
    return `Blocked non-HTTP(S) protocol: ${u.protocol}`;
  }
  if (isLinkLocalMetadata(u.hostname)) {
    return `Blocked link-local/metadata endpoint (${u.hostname}).`;
  }
  if (isPrivateOrLoopback(u.hostname) && !allowPrivate) {
    return `Private/loopback URL (${u.hostname}) blocked by default; pass --allow-private explicitly for local dev servers.`;
  }
  return null;
}

function fail(code, message) {
  console.log(JSON.stringify({ status: 'error', exit_code: code, message, hint: EXIT_HINTS[code] || '' }));
  process.exit(code);
}

const opts = parseArgs(process.argv.slice(2));
if (opts.error || !opts.url) fail(2, opts.error || 'Missing required --url <url>');

const major = Number(process.versions.node.split('.')[0]);
if (major < 20) fail(1, `Node >= 20 required, got ${process.versions.node}`);

if (!/^\d+$/.test(opts.maxPages) || Number(opts.maxPages) < 1 || Number(opts.maxPages) > 50) {
  fail(2, `Invalid --max-pages '${opts.maxPages}' (must be an integer 1..50).`);
}

const urlErr = validateUrl(opts.url, opts.allowPrivate);
if (urlErr) fail(2, urlErr);

const args = ['--yes', 'shipgage@1.0.0'];
if (opts.mode === 'pre-push') {
  args.push('pre-push', '--url', opts.url, '--max-pages', opts.maxPages);
} else if (opts.mode === 'audit') {
  args.push('--url', opts.url, '--max-pages', opts.maxPages, '--fail-on-defect');
  if (opts.outDir) args.push('--out-dir', opts.outDir);
  if (opts.junit) args.push('--junit', opts.junit);
  if (!opts.allowPrivate) args.push('--no-private');
} else {
  fail(2, `Invalid --mode '${opts.mode}' (use audit or pre-push)`);
}

const env = { ...process.env };
if (opts.v2) env.QAFORGE_FF_ENGINE_V2 = 'true';

if (opts.dryRun) {
  console.log(JSON.stringify({
    status: 'dry_run',
    exit_code: 0,
    cmd: ['npx', ...args],
    env_overrides: opts.v2 ? { QAFORGE_FF_ENGINE_V2: 'true' } : {},
  }));
  process.exit(0);
}

const res = spawnSync('npx', args, { encoding: 'utf8', env, timeout: 180_000 });
const code = res.status ?? 1;
const summary = {
  status: code === 0 ? 'pass' : 'fail',
  exit_code: code,
  hint: EXIT_HINTS[code] || 'Inspect stderr for details.',
  stderr_tail: (res.stderr || '').trim().split('\n').slice(-10).join('\n'),
  stdout_tail: (res.stdout || '').trim().split('\n').slice(-15).join('\n'),
};
console.log(opts.json ? JSON.stringify(summary) : `[${summary.status.toUpperCase()} exit=${code}] ${summary.hint}\n${summary.stdout_tail}`);
process.exit(code);
