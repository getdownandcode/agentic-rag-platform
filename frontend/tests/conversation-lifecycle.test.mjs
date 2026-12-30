import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as conversations from '../src/lib/conversations.js';
import { sameDocumentIds } from '../src/lib/sse.js';

// Exercise the actual App callbacks, not copies of their logic. This lightweight
// hook harness intentionally avoids adding a DOM/test renderer dependency.
const appSource = readFileSync(new URL('../src/App.jsx', import.meta.url), 'utf8');
function appCallback(name, scope) {
  const start = appSource.indexOf(`  const ${name} = useCallback(`);
  assert.notEqual(start, -1, `${name} callback exists`);
  const end = appSource.indexOf('\n  const ', start + 1);
  assert.notEqual(end, -1, `${name} callback has a following declaration`);
  return Function(...Object.keys(scope), `${appSource.slice(start, end)}; return ${name};`)(
    ...Object.values(scope),
  );
}
function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}
function harness({ readOnly = false, getConversation } = {}) {
  const data = new Map();
  const storage = {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: (key) => data.delete(key),
  };
  const wid = readOnly ? 'sample' : 'workspace';
  const state = {
    active: { [wid]: 'A' }, turns: { [wid]: [] }, conversations: { [wid]: [] },
    loading: false, streaming: false, announcement: '',
  };
  const setter = (key) => (value) => {
    state[key] = typeof value === 'function' ? value(state[key]) : value;
  };
  const scope = {
    ...conversations,
    useCallback: (fn) => fn,
    getBrowserStorage: () => storage,
    activeWorkspaceId: wid,
    activeWorkspace: {},
    activeConversationId: 'A',
    activeWorkspaceRef: { current: wid },
    mountedRef: { current: true },
    conversationRequestRef: { current: 0 },
    pendingConversationDeletesRef: { current: new Set() },
    conversationIdsRef: { current: { [wid]: 'A' } },
    abortControllerRef: { current: null },
    followUpRef: { current: null },
    lastTriggerRef: { current: null },
    inputRef: { current: null },
    documents: [{ id: 'doc', status: 'ready' }],
    isWorkspaceReadOnly: () => readOnly,
    handleUnauthorized: () => false,
    getConversation,
    deleteConversation: async () => {},
    setActiveConversationIdByWorkspace: setter('active'),
    setTurnsByWorkspace: setter('turns'),
    setConversationsByWorkspace: setter('conversations'),
    setIsLoadingConversations: setter('loading'),
    setIsStreaming: setter('streaming'),
    setAnnouncement: setter('announcement'),
    setSelectedTurnId: setter('selectedTurn'),
    setActiveCitationId: () => {}, setHasJumpBackTarget: () => {},
    setSourcesOpen: () => {}, setInputError: () => {},
    setConversationsError: () => {}, setConfirmingClearThread: () => {},
    canAsk: true, loadError: '', loadingDocuments: false, isLoadingConversations: false, sandboxExpiry: NaN,
    readyDocs: [{ id: 'doc', status: 'ready' }], selectedReadyDocs: [],
    currentRequestDocIds: ['doc'], contextScopeToken: Symbol('scope'),
    turnsByWorkspace: state.turns, nextIdRef: { current: 1 },
    MAX_QUESTION_LENGTH: 1000, MAX_CLIENT_HISTORY_TURNS: 6,
    setQuestion: () => {}, scrollThreadToBottom: () => {},
    requestAnimationFrame: (fn) => fn(), sameDocumentIds,
    ChatRequestError: class extends Error {},
    listConversations: async () => ({ conversations: [] }),
    updateTurn: (workspaceId, id, update) => {
      state.turns = { ...state.turns, [workspaceId]: (state.turns[workspaceId] || [])
        .map((turn) => turn.id === id ? update(turn) : turn) };
    },
  };
  scope.applyRestoredConversation = (workspaceId, conv, messages) => {
    scope.conversationIdsRef.current[workspaceId] = conv.id;
    state.active[workspaceId] = conv.id;
    state.turns[workspaceId] = messages;
  };
  // Stop is deliberately controller invalidation, just like App's handleStop.
  scope.handleStop = () => {
    scope.abortControllerRef.current?.abort();
    scope.abortControllerRef.current = null;
    state.streaming = false;
  };
  scope.handleNewConversation = appCallback('handleNewConversation', scope);
  return { scope, state, storage, wid };
}

test('New chat wins over a delayed saved-conversation detail response', async () => {
  const detail = deferred();
  const { scope, state, wid } = harness({ getConversation: () => detail.promise });
  const select = appCallback('handleSelectConversation', scope);
  const pending = select('B');
  assert.equal(state.loading, true);
  scope.handleNewConversation();
  const freshId = state.active[wid];
  assert.notEqual(freshId, 'A');
  detail.resolve({ conversation: { id: 'B', title: 'Old chat' }, messages: ['old-B'] });
  await pending;
  assert.equal(state.active[wid], freshId);
  assert.equal(state.loading, false);
  assert.deepEqual(state.turns[wid], []);
  assert.equal(state.announcement, 'Started a new conversation.');
});

test('a newer selection wins when saved conversation reads finish out of order', async () => {
  const b = deferred();
  const c = deferred();
  const { scope, state, wid } = harness({
    getConversation: (_wid, id) => id === 'B' ? b.promise : c.promise,
  });
  const select = appCallback('handleSelectConversation', scope);
  const pendingB = select('B');
  const pendingC = select('C');
  c.resolve({ conversation: { id: 'C', title: 'C' }, messages: ['current-C'] });
  await pendingC;
  b.resolve({ conversation: { id: 'B', title: 'B' }, messages: ['stale-B'] });
  await pendingB;
  assert.equal(state.active[wid], 'C');
  assert.deepEqual(state.turns[wid], ['current-C']);
  assert.equal(state.loading, false);
});

test('deleting active sample chat aborts it and ignores late answer/status/error events', async () => {
  const { scope, state, storage, wid } = harness({ readOnly: true });
  let saved = { conversations: [], messagesById: {}, activeId: null };
  for (const id of ['B', 'A']) {
    saved = conversations.upsertSampleConversationTurn(saved, {
      conversationId: id, question: `Question ${id}`, answer: `Answer ${id}`,
      documentIds: ['doc'], citations: [], tools: [], setActive: true,
    });
  }
  conversations.writeSampleConversationState(storage, saved);
  state.conversations[wid] = saved.conversations;
  scope.conversationsByWorkspace = state.conversations;
  const stream = deferred();
  let callbacks;
  scope.streamChat = (options) => { callbacks = options; return stream.promise; };
  const submit = appCallback('submitQuestion', scope);
  const pending = submit('Another question');
  assert.ok(callbacks);
  assert.equal(state.streaming, true);
  const remove = appCallback('handleDeleteConversation', scope);
  await remove('A');
  assert.equal(state.active[wid], 'B');
  const before = structuredClone(state.turns);
  callbacks.onAnswer({ answer: 'Late answer', answerMode: 'live',
    answerModel: 'fictional-model', answerProvider: 'fictional-provider',
    conversationId: 'A', citations: [], tools: [] });
  callbacks.onStatus('Late status');
  callbacks.onError({ message: 'Late error' });
  assert.equal(state.active[wid], 'B');
  assert.deepEqual(state.turns, before);
  assert.deepEqual(conversations.readSampleConversationState(storage).conversations.map((c) => c.id), ['B']);
  assert.equal(callbacks.signal.aborted, true);
  stream.resolve({ outcome: 'aborted' });
  await pending;
  assert.equal(state.active[wid], 'B');
});

test('New chat remains active and the list reconciles after a late server deletion', async () => {
  const removal = deferred();
  const { scope, state, wid } = harness();
  state.conversations[wid] = [{ id: 'A' }, { id: 'B' }];
  scope.conversationsByWorkspace = state.conversations;
  scope.deleteConversation = () => removal.promise;
  scope.getConversation = async () => { throw new Error('must not restore after New chat'); };
  const remove = appCallback('handleDeleteConversation', scope);
  const pending = remove('A');
  scope.handleNewConversation();
  const freshId = state.active[wid];
  // A newer list update happened before the server acknowledges the deletion.
  state.conversations = { [wid]: [{ id: 'A' }, { id: 'B' }, { id: freshId }] };
  removal.resolve();
  await pending;
  assert.equal(state.active[wid], freshId);
  assert.deepEqual(state.turns[wid], []);
  assert.deepEqual(state.conversations[wid].map((item) => item.id), ['B', freshId]);
  assert.equal(state.announcement, 'Started a new conversation.');
});


test('deleting a different sample chat does not discard the active answer', async () => {
  const { scope, state, storage, wid } = harness({ readOnly: true });
  let saved = { conversations: [], messagesById: {}, activeId: null };
  for (const id of ['B', 'A']) {
    saved = conversations.upsertSampleConversationTurn(saved, {
      conversationId: id, question: `Question ${id}`, answer: `Answer ${id}`,
      documentIds: ['doc'], citations: [], tools: [], setActive: true,
    });
  }
  conversations.writeSampleConversationState(storage, saved);
  scope.conversationsByWorkspace = { [wid]: saved.conversations };
  const stream = deferred();
  let callbacks;
  scope.streamChat = (options) => { callbacks = options; return stream.promise; };
  const pending = appCallback('submitQuestion', scope)('Another question');
  await appCallback('handleDeleteConversation', scope)('B');
  callbacks.onAnswer({ answer: 'Current answer', answerMode: 'live',
    answerModel: 'fictional-model', answerProvider: 'fictional-provider',
    conversationId: 'A', citations: [], tools: [] });
  assert.equal(callbacks.signal.aborted, false);
  assert.equal(state.active[wid], 'A');
  const persisted = conversations.readSampleConversationState(storage);
  assert.deepEqual(persisted.conversations.map((c) => c.id), ['A']);
  assert.equal(persisted.messagesById.A.at(-1).answer, 'Current answer');
  stream.resolve({ outcome: 'complete' });
  await pending;
});


test('cannot submit to an active remote conversation while deletion is pending', async () => {
  const removal = deferred();
  const { scope, state, wid } = harness();
  scope.conversationsByWorkspace = { [wid]: [{ id: 'A' }, { id: 'B' }] };
  scope.deleteConversation = () => removal.promise;
  scope.getConversation = async () => ({ conversation: { id: 'B' }, messages: ['remaining'] });
  const requests = [];
  scope.streamChat = async (options) => {
    requests.push(options);
    return { outcome: 'complete' };
  };
  // Simulate a callback captured before the loading state has re-rendered.
  const submit = appCallback('submitQuestion', scope);
  const pending = appCallback('handleDeleteConversation', scope)('A');
  assert.equal(state.active[wid], 'A');
  await submit('Do not recreate the deleted chat');
  assert.equal(requests.length, 0);
  assert.equal(state.loading, true);
  // New chat supersedes deletion-triggered restoration and can submit immediately.
  scope.handleNewConversation();
  const freshId = state.active[wid];
  assert.notEqual(freshId, 'A');
  await submit('New chat question');
  assert.equal(requests.length, 1);
  assert.equal(requests[0].conversationId, freshId);
  removal.resolve();
  await pending;
  assert.equal(state.active[wid], freshId);
  assert.equal(state.loading, false);
  assert.equal(scope.pendingConversationDeletesRef.current.size, 0);
});


test('serializes remote deletions in one workspace and keeps the active chat valid', async () => {
  const removal = deferred();
  const { scope, state, wid } = harness();
  state.conversations[wid] = [{ id: 'A' }, { id: 'B' }, { id: 'C' }];
  scope.conversationsByWorkspace = state.conversations;
  const requested = [];
  scope.deleteConversation = (_wid, id) => { requested.push(id); return removal.promise; };
  scope.getConversation = async (_wid, id) => ({ conversation: { id }, messages: ['restored'] });
  const remove = appCallback('handleDeleteConversation', scope);
  const pendingA = remove('A');
  await remove('B');
  assert.deepEqual(requested, ['A']);
  removal.resolve();
  await pendingA;
  assert.equal(state.active[wid], 'B');
  assert.deepEqual(state.conversations[wid].map((item) => item.id), ['B', 'C']);
  assert.equal(state.loading, false);
  assert.equal(scope.pendingConversationDeletesRef.current.size, 0);
});
