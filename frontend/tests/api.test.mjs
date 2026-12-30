import test from 'node:test';
import assert from 'node:assert/strict';
import { getConfig, listDocuments, listWorkspaces, getDocumentPreview } from '../src/lib/api.js';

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


const json = (value, status = 200) => new Response(JSON.stringify(value), {
  status, headers: {'content-type': 'application/json'},
});

test('connection discovery rejects unavailable or malformed configuration instead of guessing', async () => {
  for (const response of [
    () => json({detail: 'Temporary config failure'}, 503),
    () => json(null),
    () => json({provider: 'gemini'}),
  ]) {
    await assert.rejects(getConfig({fetchImpl: async () => response()}));
  }
  const config = {uploads_enabled: false, sandbox_mode: true, provider: 'gemini'};
  assert.deepEqual(await getConfig({fetchImpl: async () => json(config)}), config);
});

test('workspace discovery and document inventory reject malformed successful responses', async () => {
  for (const malformed of [null, {}, {workspaces: 'invalid'}, {documents: 'invalid'}]) {
    await assert.rejects(listWorkspaces({fetchImpl: async () => json(malformed)}), /invalid workspace list/);
    await assert.rejects(listDocuments('workspace', {fetchImpl: async () => json(malformed)}), /invalid document list/);
  }
  assert.deepEqual(await listWorkspaces({fetchImpl: async () => json({workspaces: []})}), {workspaces: []});
  assert.deepEqual(await listDocuments('workspace', {fetchImpl: async () => json({documents: []})}), {documents: []});
});
