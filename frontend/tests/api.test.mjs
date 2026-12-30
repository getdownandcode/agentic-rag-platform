import test from 'node:test';
import assert from 'node:assert/strict';
import {
  authLogin,
  authLogout,
  authMe,
  authRegister,
  createConversation,
  deleteConversation,
  getConfig,
  getConversation,
  getDocumentPreview,
  listConversations,
  listDocuments,
  listWorkspaces,
  updateConversation,
} from '../src/lib/api.js';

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

test('conversation API helpers encode IDs, send expected methods/bodies, and validate payloads', async () => {
  const calls = [];
  const fetchMock = async (url, options) => {
    calls.push({ url, method: options.method, body: options.body, headers: options.headers });
    if (url.endsWith('/conversations') && options.method === 'GET') {
      return json({ conversations: [{ id: 'conv-1', title: 'First' }] });
    }
    if (url.endsWith('/conversations') && options.method === 'POST') {
      return json({ conversation: { id: 'conv-1', title: 'Created' } }, 201);
    }
    if (options.method === 'GET') {
      return json({ conversation: { id: 'conv-1', title: 'First' }, messages: [] });
    }
    if (options.method === 'PATCH') {
      return json({ conversation: { id: 'conv-1', title: 'Renamed' } });
    }
    if (options.method === 'DELETE') {
      return json({ deleted: true, id: 'conv-1' });
    }
    return json({});
  };

  const opts = { apiBase: 'https://demo.example.test', fetchImpl: fetchMock };
  const listed = await listConversations('ws/a', opts);
  assert.equal(listed.conversations.length, 1);

  const created = await createConversation('ws/a', {
    title: 'Created',
    conversation_id: 'conv-1',
    selected_document_ids: ['doc-1'],
  }, opts);
  assert.equal(created.conversation.title, 'Created');

  const fetched = await getConversation('ws/a', 'conv/1', opts);
  assert.deepEqual(fetched.messages, []);

  const updated = await updateConversation('ws/a', 'conv/1', {
    title: 'Renamed',
    selected_document_ids: ['doc-2'],
  }, opts);
  assert.equal(updated.conversation.title, 'Renamed');

  const deleted = await deleteConversation('ws/a', 'conv/1', opts);
  assert.equal(deleted.deleted, true);

  assert.equal(calls[0].url, 'https://demo.example.test/api/workspaces/ws%2Fa/conversations');
  assert.equal(calls[0].method, 'GET');
  assert.equal(calls[1].method, 'POST');
  assert.deepEqual(JSON.parse(calls[1].body), {
    title: 'Created',
    conversation_id: 'conv-1',
    selected_document_ids: ['doc-1'],
  });
  assert.equal(calls[2].url, 'https://demo.example.test/api/workspaces/ws%2Fa/conversations/conv%2F1');
  assert.equal(calls[2].method, 'GET');
  assert.equal(calls[3].method, 'PATCH');
  assert.deepEqual(JSON.parse(calls[3].body), {
    title: 'Renamed',
    selected_document_ids: ['doc-2'],
  });
  assert.equal(calls[4].method, 'DELETE');

  await assert.rejects(
    listConversations('ws', { fetchImpl: async () => json({ conversations: 'bad' }) }),
    /invalid conversation list/,
  );
  await assert.rejects(
    updateConversation('ws', 'conv-1', { title: '   ' }, opts),
    /Enter a conversation title/,
  );
});

test('auth API helpers send expected endpoints, methods, payloads, and same-origin credentials', async () => {
  const calls = [];
  const fetchMock = async (url, options) => {
    calls.push({
      url,
      method: options.method,
      credentials: options.credentials,
      headers: options.headers,
      body: options.body,
    });
    if (url.endsWith('/api/auth/logout')) {
      return json({ logged_out: true });
    }
    return json({ user: { id: 'u1', email: 'alice@example.com', display_name: 'Alice' } });
  };

  const opts = { apiBase: 'https://demo.example.test', fetchImpl: fetchMock };
  const reg = await authRegister(
    { email: '  alice@example.com ', password: 'password-123', display_name: ' Alice ' },
    opts,
  );
  assert.equal(reg.user.email, 'alice@example.com');

  const login = await authLogin(
    { email: ' alice@example.com ', password: 'password-123' },
    opts,
  );
  assert.equal(login.user.id, 'u1');

  const me = await authMe(opts);
  assert.equal(me.user.display_name, 'Alice');

  const out = await authLogout(opts);
  assert.equal(out.logged_out, true);

  assert.equal(calls[0].url, 'https://demo.example.test/api/auth/register');
  assert.equal(calls[0].method, 'POST');
  assert.equal(calls[0].credentials, 'same-origin');
  assert.equal(calls[0].headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(calls[0].body), {
    email: 'alice@example.com',
    password: 'password-123',
    display_name: 'Alice',
  });

  assert.equal(calls[1].url, 'https://demo.example.test/api/auth/login');
  assert.equal(calls[1].method, 'POST');
  assert.equal(calls[1].credentials, 'same-origin');
  assert.deepEqual(JSON.parse(calls[1].body), {
    email: 'alice@example.com',
    password: 'password-123',
  });

  assert.equal(calls[2].url, 'https://demo.example.test/api/auth/me');
  assert.equal(calls[2].method, 'GET');
  assert.equal(calls[2].credentials, 'same-origin');

  assert.equal(calls[3].url, 'https://demo.example.test/api/auth/logout');
  assert.equal(calls[3].method, 'POST');
  assert.equal(calls[3].credentials, 'same-origin');
});
