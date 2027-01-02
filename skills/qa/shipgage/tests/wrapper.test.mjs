import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const WRAPPER = path.join(ROOT, 'scripts', 'check_shipgage.mjs');
const SKILL_MD = path.join(ROOT, 'SKILL.md');

function runWrapper(args) {
  const res = spawnSync(process.execPath, [WRAPPER, ...args], { encoding: 'utf8', timeout: 10_000 });
  return { status: res.status, json: JSON.parse(res.stdout.trim()) };
}

test('wrapper --dry-run builds expected pre-push and v2 audit commands', () => {
  const r1 = runWrapper(['--url', 'http://127.0.0.1:4173', '--mode', 'pre-push', '--allow-private', '--max-pages', '5', '--dry-run']);
  assert.equal(r1.status, 0);
  assert.equal(r1.json.status, 'dry_run');
  assert.deepEqual(r1.json.cmd, ['npx', '--yes', 'shipgage@1.0.0', 'pre-push', '--url', 'http://127.0.0.1:4173', '--max-pages', '5']);

  const r2 = runWrapper(['--url', 'https://staging.example.com', '--mode', 'audit', '--v2', '--dry-run']);
  assert.equal(r2.status, 0);
  assert.deepEqual(r2.json.env_overrides, { QAFORGE_FF_ENGINE_V2: 'true' });
  assert.ok(r2.json.cmd.includes('--no-private'));
  assert.ok(r2.json.cmd.includes('--fail-on-defect'));
});

test('wrapper unconditionally blocks metadata, link-local, and non-HTTP(S) even with --allow-private', () => {
  for (const url of [
    'http://169.254.169.254/latest/meta-data',
    'http://169.254.170.2/v2/credentials',
    'http://169.254.1.5/',
    'http://metadata.google.internal/',
    'file:///etc/passwd',
    'ftp://example.com',
  ]) {
    const r = runWrapper(['--url', url, '--allow-private', '--dry-run']);
    assert.equal(r.status, 2, `Expected exit 2 for ${url}, got ${r.status}`);
  }
});

test('wrapper blocks loopback and RFC1918 targets unless --allow-private is set', () => {
  for (const url of [
    'http://127.0.0.1:4173',
    'http://localhost:3000',
    'http://10.0.0.5',
    'http://192.168.1.10',
    'http://172.16.0.1',
    'http://0.0.0.0:8080',
  ]) {
    const r = runWrapper(['--url', url, '--dry-run']);
    assert.equal(r.status, 2, `Expected exit 2 without --allow-private for ${url}`);
  }
});

test('wrapper rejects missing --url, invalid --mode, and out-of-range --max-pages', () => {
  assert.equal(runWrapper([]).status, 2);
  assert.equal(runWrapper(['--url', 'https://example.com', '--mode', 'weird']).status, 2);
  for (const mp of ['0', '-1', '51', 'abc']) {
    assert.equal(runWrapper(['--url', 'https://example.com', '--max-pages', mp]).status, 2);
  }
});

test('SKILL.md preserves all 5 MCP tool names and negative routing boundary', () => {
  const txt = fs.readFileSync(SKILL_MD, 'utf8');
  for (const tool of [
    'qaforge_verify_url',
    'qaforge_replay_defect',
    'qaforge_synthesize_fix',
    'qaforge_get_share_report',
    'qaforge_triage_disposition',
  ]) {
    assert.ok(txt.includes(tool), `Missing tool in SKILL.md: ${tool}`);
  }
  assert.match(txt, /Do not use for/i);
});
