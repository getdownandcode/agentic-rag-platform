import { normalizeCitations, normalizeTools } from './citations.js';

export const ACTIVE_CONVERSATIONS_KEY = 'rag-active-conversations-v1';
export const SAMPLE_CONVERSATIONS_KEY = 'rag-sample-conversations-v1';

const CONVERSATION_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const MAX_TITLE_CHARS = 120;
const MAX_SAMPLE_CONVERSATIONS = 25;
const MAX_SAMPLE_MESSAGES_PER_CONVERSATION = 30;

export function createConversationId() {
  if (typeof globalThis.crypto?.randomUUID === 'function') {
    return globalThis.crypto.randomUUID();
  }
  return `conv-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function deriveConversationTitle(text, fallback = 'New chat') {
  if (typeof text !== 'string') {
    return fallback;
  }
  const collapsed = text.replace(/\s+/g, ' ').trim();
  if (!collapsed) {
    return fallback;
  }
  return collapsed.slice(0, MAX_TITLE_CHARS);
}

export function filterReadyDocumentIds(selectedDocumentIds, documents = []) {
  if (!Array.isArray(selectedDocumentIds) || !Array.isArray(documents)) {
    return [];
  }
  const readySet = new Set(
    documents
      .filter((doc) => doc && doc.status === 'ready' && typeof doc.id === 'string' && doc.id)
      .map((doc) => doc.id),
  );
  const filtered = [];
  const seen = new Set();
  for (const rawId of selectedDocumentIds) {
    if (typeof rawId !== 'string') continue;
    const id = rawId.trim();
    if (!id || seen.has(id) || !readySet.has(id)) continue;
    seen.add(id);
    filtered.push(id);
  }
  return filtered;
}

export function mapMessagesToTurns(messages, documents = []) {
  if (!Array.isArray(messages)) {
    return [];
  }
  const docNameById = new Map();
  if (Array.isArray(documents)) {
    for (const doc of documents) {
      if (doc && typeof doc.id === 'string' && doc.id) {
        docNameById.set(doc.id, doc.filename || doc.title || doc.id);
      }
    }
  }

  return messages
    .filter((msg) => msg && typeof msg === 'object' && typeof msg.question === 'string')
    .map((msg, index) => {
      const citations = normalizeCitations(msg.citations);
      const tools = normalizeTools(msg.tools);
      const rawDocIds = Array.isArray(msg.document_ids)
        ? msg.document_ids
        : Array.isArray(msg.documentIds)
          ? msg.documentIds
          : [];
      const requestDocIds = [];
      const seenDocs = new Set();
      for (const rawId of rawDocIds) {
        if (typeof rawId !== 'string') continue;
        const cleaned = rawId.trim();
        if (!cleaned || seenDocs.has(cleaned)) continue;
        seenDocs.add(cleaned);
        requestDocIds.push(cleaned);
      }

      const citationNameByDocId = new Map();
      for (const citation of citations) {
        if (citation.document_id && citation.filename && !citationNameByDocId.has(citation.document_id)) {
          citationNameByDocId.set(citation.document_id, citation.filename);
        }
      }

      const documentLabels = Array.isArray(msg.documentLabels)
        ? msg.documentLabels.filter((label) => typeof label === 'string' && label.trim())
        : requestDocIds.map((id) => docNameById.get(id) || citationNameByDocId.get(id) || id);

      return {
        id: typeof msg.id === 'string' && msg.id ? msg.id : `turn-restored-${index + 1}`,
        question: msg.question,
        documentIds: [...requestDocIds],
        documentLabels,
        requestDocIds,
        contextScopeToken: null,
        previousContext: null,
        status: 'complete',
        statusMessage: '',
        providerUpdates: [],
        answer: typeof msg.answer === 'string' ? msg.answer : '',
        answerModel: msg.answer_model ?? msg.answerModel ?? null,
        answerProvider: msg.answer_provider ?? msg.answerProvider ?? null,
        answerMode: msg.answer_mode ?? msg.answerMode ?? null,
        abstained: Boolean(msg.abstained),
        citations,
        tools,
        error: null,
      };
    });
}

function readJsonObject(storage, key) {
  if (!storage || typeof storage.getItem !== 'function') {
    return null;
  }
  try {
    const raw = storage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

function writeJsonObject(storage, key, value) {
  if (!storage || typeof storage.setItem !== 'function') {
    return;
  }
  try {
    storage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota or restricted-mode errors.
  }
}

export function readActiveConversationId(storage, workspaceId) {
  if (!workspaceId) return '';
  const map = readJsonObject(storage, ACTIVE_CONVERSATIONS_KEY);
  const candidate = map?.[workspaceId];
  return typeof candidate === 'string' && CONVERSATION_ID_RE.test(candidate) ? candidate : '';
}

export function writeActiveConversationId(storage, workspaceId, conversationId) {
  if (!workspaceId) return;
  const map = readJsonObject(storage, ACTIVE_CONVERSATIONS_KEY) || {};
  const next = { ...map };
  if (typeof conversationId === 'string' && CONVERSATION_ID_RE.test(conversationId)) {
    next[workspaceId] = conversationId;
  } else {
    delete next[workspaceId];
  }
  writeJsonObject(storage, ACTIVE_CONVERSATIONS_KEY, next);
}

export function clearWorkspaceConversationStorage(storage, workspaceId) {
  writeActiveConversationId(storage, workspaceId, '');
}

export function clearAllConversationStorage(storage) {
  if (!storage || typeof storage.removeItem !== 'function') {
    return;
  }
  try {
    storage.removeItem(ACTIVE_CONVERSATIONS_KEY);
    storage.removeItem(SAMPLE_CONVERSATIONS_KEY);
  } catch {
    // Ignore restricted storage errors.
  }
}

export function readSampleConversationState(storage) {
  const empty = { conversations: [], messagesById: {}, activeId: '' };
  const parsed = readJsonObject(storage, SAMPLE_CONVERSATIONS_KEY);
  if (!parsed) {
    return empty;
  }
  const rawConversations = Array.isArray(parsed.conversations) ? parsed.conversations : [];
  const rawMessagesById =
    parsed.messagesById && typeof parsed.messagesById === 'object' && !Array.isArray(parsed.messagesById)
      ? parsed.messagesById
      : {};

  const conversations = [];
  const messagesById = {};
  const seenIds = new Set();

  for (const item of rawConversations) {
    if (!item || typeof item !== 'object' || typeof item.id !== 'string') continue;
    const id = item.id.trim();
    if (!CONVERSATION_ID_RE.test(id) || seenIds.has(id)) continue;
    seenIds.add(id);
    const msgs = Array.isArray(rawMessagesById[id])
      ? rawMessagesById[id].filter((m) => m && typeof m === 'object' && typeof m.question === 'string')
      : [];
    messagesById[id] = msgs.slice(-MAX_SAMPLE_MESSAGES_PER_CONVERSATION);
    conversations.push({
      id,
      workspace_id: 'sample',
      title: deriveConversationTitle(item.title),
      selected_document_ids: Array.isArray(item.selected_document_ids)
        ? item.selected_document_ids.filter((docId) => typeof docId === 'string' && docId)
        : [],
      message_count: messagesById[id].length,
      created_at: typeof item.created_at === 'string' ? item.created_at : '',
      updated_at: typeof item.updated_at === 'string' ? item.updated_at : '',
    });
  }

  const activeId =
    typeof parsed.activeId === 'string' && seenIds.has(parsed.activeId)
      ? parsed.activeId
      : conversations[0]?.id || '';

  return {
    conversations: conversations.slice(0, MAX_SAMPLE_CONVERSATIONS),
    messagesById,
    activeId,
  };
}

export function writeSampleConversationState(storage, state) {
  if (!state || typeof state !== 'object') {
    return;
  }
  const conversations = Array.isArray(state.conversations)
    ? state.conversations.slice(0, MAX_SAMPLE_CONVERSATIONS)
    : [];
  const allowedIds = new Set(conversations.map((c) => c.id));
  const messagesById = {};
  for (const id of allowedIds) {
    const raw = state.messagesById?.[id];
    messagesById[id] = Array.isArray(raw) ? raw.slice(-MAX_SAMPLE_MESSAGES_PER_CONVERSATION) : [];
  }
  const activeId = typeof state.activeId === 'string' && allowedIds.has(state.activeId)
    ? state.activeId
    : '';
  writeJsonObject(storage, SAMPLE_CONVERSATIONS_KEY, {
    conversations,
    messagesById,
    activeId,
  });
}

export function upsertSampleConversationTurn(state, turnPayload) {
  const now = new Date().toISOString();
  const base = state || { conversations: [], messagesById: {}, activeId: '' };
  const id =
    typeof turnPayload.conversationId === 'string' && CONVERSATION_ID_RE.test(turnPayload.conversationId)
      ? turnPayload.conversationId
      : createConversationId();
  const existing = base.conversations.find((c) => c.id === id);
  const existingMsgs = Array.isArray(base.messagesById?.[id]) ? base.messagesById[id] : [];
  const docIds = Array.isArray(turnPayload.documentIds)
    ? turnPayload.documentIds.filter((docId) => typeof docId === 'string' && docId)
    : [];

  const nextMsg = {
    id: turnPayload.id || `sample-msg-${Date.now().toString(36)}-${existingMsgs.length + 1}`,
    conversation_id: id,
    workspace_id: 'sample',
    ord: existingMsgs.length + 1,
    question: String(turnPayload.question || '').trim(),
    answer: String(turnPayload.answer || ''),
    answer_model: turnPayload.answerModel ?? null,
    answer_provider: turnPayload.answerProvider ?? null,
    answer_mode: turnPayload.answerMode ?? null,
    abstained: Boolean(turnPayload.abstained),
    document_ids: docIds,
    citations: Array.isArray(turnPayload.citations) ? turnPayload.citations : [],
    tools: Array.isArray(turnPayload.tools) ? turnPayload.tools : [],
    created_at: now,
  };

  const nextMsgs = [...existingMsgs, nextMsg].slice(-MAX_SAMPLE_MESSAGES_PER_CONVERSATION);
  const nextConv = existing
    ? {
        ...existing,
        selected_document_ids: docIds,
        message_count: nextMsgs.length,
        updated_at: now,
      }
    : {
        id,
        workspace_id: 'sample',
        title: deriveConversationTitle(turnPayload.question),
        selected_document_ids: docIds,
        message_count: nextMsgs.length,
        created_at: now,
        updated_at: now,
      };

  const conversations = [
    nextConv,
    ...base.conversations.filter((c) => c.id !== id),
  ].slice(0, MAX_SAMPLE_CONVERSATIONS);

  const setActive = turnPayload.setActive !== false;

  return {
    conversations,
    messagesById: {
      ...base.messagesById,
      [id]: nextMsgs,
    },
    activeId: setActive ? id : (base.activeId || ''),
  };
}

export function renameSampleConversation(state, conversationId, title) {
  const normalized = deriveConversationTitle(title, '');
  if (!normalized || !state) return state;
  const now = new Date().toISOString();
  return {
    ...state,
    conversations: (state.conversations || []).map((conv) =>
      conv.id === conversationId ? { ...conv, title: normalized, updated_at: now } : conv,
    ),
  };
}

export function deleteSampleConversation(state, conversationId) {
  if (!state) return { conversations: [], messagesById: {}, activeId: '' };
  const conversations = (state.conversations || []).filter((conv) => conv.id !== conversationId);
  const messagesById = { ...(state.messagesById || {}) };
  delete messagesById[conversationId];
  const activeId =
    state.activeId === conversationId ? conversations[0]?.id || '' : state.activeId || '';
  return { conversations, messagesById, activeId };
}
