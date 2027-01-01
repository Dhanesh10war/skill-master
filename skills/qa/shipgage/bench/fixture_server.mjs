import http from 'node:http';

const OK_SVG =
  '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="#2563eb"/></svg>';

function page(title, body, script = '') {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${title}</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; line-height: 1.5; }
    main { max-width: 640px; }
    button { padding: 8px 14px; cursor: pointer; }
  </style>
</head>
<body>
  <main>
    <h1>${title}</h1>
    ${body}
  </main>
  ${script ? `<script>${script}</script>` : ''}
</body>
</html>`;
}

export const FIXTURE_CASES = [
  {
    id: 'clean_control',
    route: '/clean',
    expectedVectors: [],
    shouldFail: false,
    html: page(
      'Clean Control',
      `
      <p>Healthy fixture page with accessible controls and valid assets.</p>
      <img src="/ok.svg" alt="Blue status badge" width="64" height="64" />
      <label for="email">Email</label>
      <input id="email" type="email" value="dev@example.com" />
      <button id="save-btn" type="button">Save preferences</button>
      <p id="status" role="status">Ready</p>
      `,
      `
      fetch('/api/health').then(r => r.json()).then(() => {
        document.getElementById('status').textContent = 'Healthy';
      });
      document.getElementById('save-btn').addEventListener('click', () => {
        document.getElementById('status').textContent = 'Saved';
      });
      `
    ),
  },
  {
    id: 'console_exception',
    route: '/console-error',
    expectedVectors: ['ConsoleException'],
    shouldFail: true,
    html: page(
      'Console Exception Fixture',
      '<p>Throws a deterministic unhandled TypeError during boot.</p>',
      `
      const missing = null;
      setTimeout(() => { missing.explode(); }, 20);
      `
    ),
  },
  {
    id: 'failed_network',
    route: '/failed-network',
    expectedVectors: ['FailedNetwork'],
    shouldFail: true,
    html: page(
      'Failed Network Fixture',
      '<p id="msg">Loading data...</p>',
      `
      fetch('/api/boom').then(res => {
        document.getElementById('msg').textContent = 'Status: ' + res.status;
      });
      `
    ),
  },
  {
    id: 'broken_image',
    route: '/broken-image',
    expectedVectors: ['BrokenImage'],
    shouldFail: true,
    html: page(
      'Broken Image Fixture',
      '<p>Missing hero image asset returning HTTP 404.</p><img src="/missing-hero.png" alt="Hero banner" width="120" height="80" />'
    ),
  },
  {
    id: 'protocol_error_graphql',
    route: '/protocol-error',
    expectedVectors: ['ProtocolError'],
    shouldFail: true,
    html: page(
      'Protocol Error Fixture',
      '<p id="gql-status">Fetching GraphQL query...</p>',
      `
      fetch('/graphql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: '{ viewer { id } }' }),
      }).then(() => {
        document.getElementById('gql-status').textContent = 'Done';
      });
      `
    ),
  },
  {
    id: 'accessibility_missing_name',
    route: '/a11y-missing-name',
    expectedVectors: ['Accessibility'],
    shouldFail: true,
    html: page(
      'Accessibility Fixture',
      `
      <button id="icon-only" type="button"><svg width="16" height="16"><circle cx="8" cy="8" r="6" /></svg></button>
      <img src="/ok.svg" width="64" height="64" />
      `
    ),
  },
  {
    id: 'dead_end_cta',
    route: '/dead-end',
    expectedVectors: ['DeadEndFlow'],
    shouldFail: true,
    html: page(
      'Dead End Fixture',
      '<p>Primary CTA produces no DOM, URL, or network change when clicked.</p><button id="noop-cta" type="button">Submit order</button>'
    ),
  },
];

export async function startFixtureServer() {
  const byRoute = new Map(FIXTURE_CASES.map((c) => [c.route, c]));

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];

    if (urlPath === '/ok.svg') {
      res.writeHead(200, { 'Content-Type': 'image/svg+xml' });
      res.end(OK_SVG);
      return;
    }
    if (urlPath === '/api/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    if (urlPath === '/api/boom') {
      res.writeHead(500, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Internal fixture failure' }));
      return;
    }
    if (urlPath === '/graphql') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: null, errors: [{ message: 'Unauthorized resolver' }] }));
      return;
    }
    if (urlPath === '/favicon.ico') {
      res.writeHead(204);
      res.end();
      return;
    }
    if (byRoute.has(urlPath)) {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(byRoute.get(urlPath).html);
      return;
    }

    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  return {
    server,
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}
