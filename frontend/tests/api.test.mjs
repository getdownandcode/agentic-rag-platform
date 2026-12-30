import test from 'node:test';
import assert from 'node:assert/strict';
import { getDocumentPreview } from '../src/lib/api.js';

test('private document preview sends excerpt and section in POST body, not URL', async () => {
  let captured;
  const excerpt = 'Fictional private expense note ' + 'x'.repeat(320);
  const section = 'Fictional private heading';
  const result = await getDocumentPreview('sb-fixture', 'doc-fixture',
    { page: 2, section, excerpt, row: 7, row_end: 8 },
    {
      apiBase: 'https://demo.example.test',
      fetchImpl: async (url, options) => {
        captured = {url, ...options};
        return new Response(JSON.stringify({
          page: 2,
          content_url: '/api/workspaces/sb-fixture/documents/doc-fixture/content#page=2',
        }), { status: 200, headers: {'content-type': 'application/json'} });
      },
    }
  );
  assert.equal(captured.url, 'https://demo.example.test/api/workspaces/sb-fixture/documents/doc-fixture/preview');
  assert.equal(captured.method, 'POST');
  assert.equal(captured.credentials, 'same-origin');
  assert.equal(captured.headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(captured.body), {page: 2, section, excerpt: excerpt.slice(0, 300), row: 7, row_end: 8});
  assert.equal(result.content_url, '/api/workspaces/sb-fixture/documents/doc-fixture/content#page=2');
});
