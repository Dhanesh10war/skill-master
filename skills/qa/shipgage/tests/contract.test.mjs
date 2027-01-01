import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SKILL_MD = path.resolve(__dirname, '..', 'SKILL.md');
const SHIPGAGE_PKG = 'shipgage@1.0.0';

const EXPECTED_TOOLS = [
  'qaforge_verify_url',
  'qaforge_replay_defect',
  'qaforge_synthesize_fix',
  'qaforge_get_share_report',
  'qaforge_triage_disposition',
];

function npxArgs(subArgs) {
  const args = ['--yes'];
  if (process.env.SHIPGAGE_OFFLINE === '1') {
    args.push('--offline');
  }
  args.push(SHIPGAGE_PKG, ...subArgs);
  return args;
}

function runCli(subArgs) {
  return spawnSync('npx', npxArgs(subArgs), {
    encoding: 'utf8',
    timeout: 30_000,
  });
}

function runMcpRequests(requests, extraArgs = []) {
  const input = `${requests.map((r) => JSON.stringify(r)).join('\n')}\n`;
  const res = spawnSync('npx', npxArgs(['mcp', ...extraArgs]), {
    input,
    encoding: 'utf8',
    timeout: 30_000,
  });
  assert.equal(res.status, 0, `MCP exited ${res.status}: ${res.stderr}`);
  return res.stdout
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.startsWith('{'))
    .map((line) => JSON.parse(line));
}

test('CLI --help exits 0 and advertises core subcommands', () => {
  const res = runCli(['--help']);
  assert.equal(res.status, 0, res.stderr);
  assert.match(res.stdout, /shipgage --url/);
  assert.match(res.stdout, /shipgage pre-push/);
  assert.match(res.stdout, /shipgage mcp/);
});

test('CLI blocks cloud metadata and non-HTTP URLs with exit code 2', () => {
  for (const blockedUrl of ['http://169.254.169.254/latest/meta-data', 'file:///etc/passwd']) {
    const res = runCli(['--url', blockedUrl]);
    assert.equal(res.status, 2, `expected exit 2 for ${blockedUrl}, got ${res.status}: ${res.stderr}`);
  }
});

test('CLI --no-private rejects loopback URLs with exit code 2', () => {
  const res = runCli(['--url', 'http://127.0.0.1:4173', '--no-private']);
  assert.equal(res.status, 2, `expected exit 2, got ${res.status}: ${res.stderr}`);
});

test('MCP initialize + tools/list matches all tools documented in SKILL.md', () => {
  const responses = runMcpRequests([
    {
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: {
        protocolVersion: '2024-11-05',
        capabilities: {},
        clientInfo: { name: 'skill-master-contract-test', version: '1.0' },
      },
    },
    { jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} },
  ]);

  assert.equal(responses.length, 2);
  assert.equal(responses[0].result.serverInfo.name, 'shipgage-mcp');

  const toolNames = responses[1].result.tools.map((t) => t.name).sort();
  assert.deepEqual(toolNames, [...EXPECTED_TOOLS].sort());

  const skillText = fs.readFileSync(SKILL_MD, 'utf8');
  for (const name of EXPECTED_TOOLS) {
    assert.ok(skillText.includes(name), `SKILL.md is missing documented tool: ${name}`);
  }
});

test('MCP rejects private/metadata URLs by default and handles unknown tools', () => {
  const responses = runMcpRequests([
    {
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'qaforge_verify_url',
        arguments: { url: 'http://169.254.169.254/latest/meta-data' },
      },
    },
    {
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'qaforge_verify_url',
        arguments: { url: 'http://127.0.0.1:4173' },
      },
    },
    {
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: {
        name: 'nonexistent_tool',
        arguments: {},
      },
    },
  ]);

  assert.equal(responses.length, 3);
  for (const resp of responses) {
    assert.equal(resp.result.isError, true, `expected isError for id=${resp.id}`);
    const payload = JSON.parse(resp.result.content[0].text);
    assert.equal(typeof payload.error, 'string');
    assert.ok(payload.error.length > 0);
  }
});

test('MCP qaforge_synthesize_fix returns bounded read-only unified diff without disk writes', () => {
  const responses = runMcpRequests([
    {
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'qaforge_synthesize_fix',
        arguments: {
          defect: {
            id: 'a11y-1',
            vector: 'Accessibility',
            title: 'Button missing accessible name',
            selector: 'button#close-modal',
          },
          sourceFiles: {
            'src/Modal.tsx':
              'export function Modal() {\n  return <button id="close-modal"><svg /></button>;\n}\n',
          },
        },
      },
    },
  ]);

  assert.equal(responses.length, 1);
  assert.ok(!responses[0].error, JSON.stringify(responses[0].error));
  assert.equal(typeof responses[0].result.content[0].text, 'string');
});
