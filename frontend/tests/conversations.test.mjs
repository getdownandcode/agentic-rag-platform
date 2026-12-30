import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ACTIVE_CONVERSATIONS_KEY,
  SAMPLE_CONVERSATIONS_KEY,
  clearAllConversationStorage,
  clearWorkspaceConversationStorage,
  deleteSampleConversation,
  deriveConversationTitle,
  filterReadyDocumentIds,
  mapMessagesToTurns,
  readActiveConversationId,
  readSampleConversationState,
  renameSampleConversation,
  upsertSampleConversationTurn,
  writeActiveConversationId,
  writeSampleConversationState,
} from '../src/lib/conversations.js';

function createMemoryStorage(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return store.has(key) ? store.get(key) : null;
    },
    setItem(key, value) {
      store.set(key, String(value));
    },
    removeItem(key) {
      store.delete(key);
    },
    _dump() {
      return Object.fromEntries(store.entries());
    },
  };
}

test('mapMessagesToTurns normalizes citations, tools, document labels, and metadata', () => {
  const docs = [
    { id: 'doc-1', filename: 'travel-policy.md', status: 'ready' },
    { id: 'doc-2', filename: 'old-draft.pdf', status: 'indexing' },
  ];
  const turns = mapMessagesToTurns(
    [
      {
        id: 'msg-1',
        question: 'What is the hotel limit?',
        answer: 'Up to $220 per night [1].',
        answer_model: 'llama-3.3-70b',
        answer_provider: 'groq',
        answer_mode: 'llm',
        abstained: false,
        document_ids: ['doc-1', 'doc-deleted'],
        citations: [
          {
            id: '1',
            kind: 'document',
            title: 'travel-policy.md',
            excerpt: 'The hotel reimbursement limit is $220 per night.',
            document_id: 'doc-1',
            filename: 'travel-policy.md',
            url: '/api/workspaces/default/documents/doc-1/content',
          },
          {
            id: '2',
            kind: 'document',
            title: 'deleted.txt',
            excerpt: 'Deleted doc excerpt',
            document_id: 'doc-deleted',
            filename: 'deleted.txt',
          },
        ],
        tools: [{ name: 'search_documents', status: 'ok', summary: 'Found 2 chunks' }],
      },
    ],
    docs,
  );

  assert.equal(turns.length, 1);
  assert.equal(turns[0].id, 'msg-1');
  assert.equal(turns[0].status, 'complete');
  assert.equal(turns[0].answerModel, 'llama-3.3-70b');
  assert.equal(turns[0].answerProvider, 'groq');
  assert.equal(turns[0].answerMode, 'llm');
  assert.deepEqual(turns[0].requestDocIds, ['doc-1', 'doc-deleted']);
  assert.deepEqual(turns[0].documentIds, ['doc-1', 'doc-deleted']);
  assert.deepEqual(turns[0].documentLabels, ['travel-policy.md', 'deleted.txt']);
  assert.equal(turns[0].citations.length, 2);
  assert.equal(turns[0].tools.length, 1);
  assert.equal(turns[0].tools[0].label, 'search_documents');
});

test('filterReadyDocumentIds intersects restored document IDs with existing ready documents', () => {
  const docs = [
    { id: 'doc-ready-1', status: 'ready' },
    { id: 'doc-indexing', status: 'indexing' },
    { id: 'doc-ready-2', status: 'ready' },
  ];
  assert.deepEqual(
    filterReadyDocumentIds(['doc-ready-1', 'doc-missing', 'doc-indexing', 'doc-ready-1', 'doc-ready-2'], docs),
    ['doc-ready-1', 'doc-ready-2'],
  );
  assert.deepEqual(filterReadyDocumentIds(null, docs), []);
});

test('active conversation storage persists safely and tolerates corrupt or throwing storage', () => {
  const storage = createMemoryStorage({
    [ACTIVE_CONVERSATIONS_KEY]: '{not-valid-json',
  });
  assert.equal(readActiveConversationId(storage, 'ws-1'), '');

  writeActiveConversationId(storage, 'ws-1', 'conv-abc');
  writeActiveConversationId(storage, 'ws-2', 'conv-xyz');
  assert.equal(readActiveConversationId(storage, 'ws-1'), 'conv-abc');
  assert.equal(readActiveConversationId(storage, 'ws-2'), 'conv-xyz');

  clearWorkspaceConversationStorage(storage, 'ws-1');
  assert.equal(readActiveConversationId(storage, 'ws-1'), '');
  assert.equal(readActiveConversationId(storage, 'ws-2'), 'conv-xyz');

  const throwingStorage = {
    getItem() {
      throw new Error('blocked');
    },
    setItem() {
      throw new Error('quota');
    },
  };
  assert.equal(readActiveConversationId(throwingStorage, 'ws-1'), '');
  assert.doesNotThrow(() => writeActiveConversationId(throwingStorage, 'ws-1', 'conv-1'));
});

test('sample conversation storage round-trips, renames, deletes, and handles corrupt JSON', () => {
  const corruptStorage = createMemoryStorage({
    [SAMPLE_CONVERSATIONS_KEY]: '{"conversations":"bad","messagesById":[]}',
  });
  assert.deepEqual(readSampleConversationState(corruptStorage), {
    conversations: [],
    messagesById: {},
    activeId: '',
  });

  const storage = createMemoryStorage();
  let state = readSampleConversationState(storage);
  state = upsertSampleConversationTurn(state, {
    conversationId: 'sample-conv-1',
    question: 'What is the Enterprise Plan price?',
    answer: '18 USD per seat [1].',
    answerModel: 'test-model',
    answerProvider: 'groq',
    answerMode: 'llm',
    documentIds: ['doc-a'],
    citations: [{ id: '1', title: 'pricing.pdf', excerpt: '$18' }],
    tools: [],
  });
  state = renameSampleConversation(state, 'sample-conv-1', 'Enterprise Pricing');
  writeSampleConversationState(storage, state);

  const reloaded = readSampleConversationState(storage);
  assert.equal(reloaded.activeId, 'sample-conv-1');
  assert.equal(reloaded.conversations.length, 1);
  assert.equal(reloaded.conversations[0].title, 'Enterprise Pricing');
  assert.deepEqual(reloaded.conversations[0].selected_document_ids, ['doc-a']);
  assert.equal(reloaded.messagesById['sample-conv-1'].length, 1);

  const afterDelete = deleteSampleConversation(reloaded, 'sample-conv-1');
  assert.equal(afterDelete.conversations.length, 0);
  assert.equal(afterDelete.activeId, '');
  assert.equal(deriveConversationTitle('   '), 'New chat');

  // setActive: false preserves current activeId when a background turn finishes
  const seeded = upsertSampleConversationTurn(
    { conversations: [], messagesById: {}, activeId: '' },
    { conversationId: 'conv-current', question: 'Q1?', answer: 'A1.' },
  );
  const background = upsertSampleConversationTurn(seeded, {
    conversationId: 'conv-other',
    question: 'Q2?',
    answer: 'A2.',
    setActive: false,
  });
  assert.equal(background.activeId, 'conv-current');

  writeActiveConversationId(storage, 'ws-1', 'conv-1');
  clearAllConversationStorage(storage);
  assert.equal(readActiveConversationId(storage, 'ws-1'), '');
  assert.deepEqual(readSampleConversationState(storage), {
    conversations: [],
    messagesById: {},
    activeId: '',
  });
});
