import { sanitizeCitationUrl } from './citations.js';
import {
  ChatRequestError,
  extractHttpErrorMessage,
  getConfiguredApiBase,
  resolveApiEndpoint,
} from './sse.js';

async function requestJson(
  path,
  {
    method = 'GET',
    body,
    headers = {},
    apiBase = getConfiguredApiBase(),
    signal,
    fetchImpl = globalThis.fetch,
  } = {},
) {
  if (typeof fetchImpl !== 'function') {
    throw new ChatRequestError('Fetch API is not available in this environment.', {
      code: 'NO_FETCH',
    });
  }
  const url = resolveApiEndpoint(apiBase, path);
  let response;
  try {
    response = await fetchImpl(url, {
      method,
      credentials: 'same-origin',
      headers: {
        Accept: 'application/json',
        ...headers,
      },
      body,
      signal,
    });
  } catch (error) {
    if (signal?.aborted || error?.name === 'AbortError') {
      throw new ChatRequestError('Request cancelled.', { code: 'ABORTED' });
    }
    throw new ChatRequestError(
      'Unable to reach the server. Check that the backend is running and try again.',
      { code: 'NETWORK_ERROR' },
    );
  }

  const contentType = response.headers?.get?.('content-type') ?? '';
  let rawText = '';
  try {
    rawText = await response.text();
  } catch {
    rawText = '';
  }

  if (!response.ok) {
    throw new ChatRequestError(
      extractHttpErrorMessage(response.status, contentType, rawText),
      { status: response.status, code: 'HTTP_ERROR' },
    );
  }

  if (!rawText.trim()) {
    return { data: null, status: response.status };
  }

  try {
    return { data: JSON.parse(rawText), status: response.status };
  } catch {
    throw new ChatRequestError('The server returned invalid JSON.', {
      status: response.status,
      code: 'INVALID_JSON',
    });
  }
}

export async function getConfig(options = {}) {
  const { data } = await requestJson('/api/config', options);
  if (!data || typeof data.uploads_enabled !== 'boolean' || typeof data.sandbox_mode !== 'boolean') {
    throw new ChatRequestError('The server returned an invalid workspace configuration.', { code: 'INVALID_CONFIG' });
  }
  return data;
}

export async function authMe(options = {}) {
  const { data } = await requestJson('/api/auth/me', options);
  if (!data || typeof data !== 'object' || !data.user) {
    throw new ChatRequestError('The server returned an invalid user session.', {
      code: 'INVALID_AUTH',
    });
  }
  return data;
}

export async function authLogin({ email, password }, options = {}) {
  const { data } = await requestJson('/api/auth/login', {
    ...options,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: JSON.stringify({
      email: typeof email === 'string' ? email.trim() : '',
      password: typeof password === 'string' ? password : '',
    }),
  });
  return data;
}

export async function authRegister({ email, password, display_name }, options = {}) {
  const payload = {
    email: typeof email === 'string' ? email.trim() : '',
    password: typeof password === 'string' ? password : '',
  };
  if (typeof display_name === 'string' && display_name.trim()) {
    payload.display_name = display_name.trim();
  }
  const { data } = await requestJson('/api/auth/register', {
    ...options,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: JSON.stringify(payload),
  });
  return data;
}

export async function authLogout(options = {}) {
  const { data } = await requestJson('/api/auth/logout', {
    ...options,
    method: 'POST',
  });
  return data;
}

export async function listWorkspaces(options = {}) {
  const { data } = await requestJson('/api/workspaces', options);
  if (!Array.isArray(data?.workspaces)) {
    throw new ChatRequestError('The server returned an invalid workspace list.', { code: 'INVALID_INVENTORY' });
  }
  return data;
}

export async function createWorkspace(name, options = {}) {
  const trimmed = typeof name === 'string' ? name.trim() : '';
  if (!trimmed) {
    throw new ChatRequestError('Enter a workspace name.', { code: 'INVALID_INPUT' });
  }
  const { data } = await requestJson('/api/workspaces', {
    ...options,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: JSON.stringify({ name: trimmed }),
  });
  return data;
}

export async function loadHarborDeskSample(workspaceId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const { data } = await requestJson(`/api/workspaces/${ws}/samples/harbordesk`, {
    ...options,
    method: 'POST',
  });
  return data;
}

export async function listDocuments(workspaceId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const { data } = await requestJson(`/api/workspaces/${ws}/documents`, options);
  if (!Array.isArray(data?.documents)) {
    throw new ChatRequestError('The server returned an invalid document list.', { code: 'INVALID_INVENTORY' });
  }
  return data;
}

export async function uploadDocument(workspaceId, file, metadata = null, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const formData = new FormData();
  formData.append('file', file);
  if (metadata && typeof metadata === 'object') {
    formData.append('metadata', JSON.stringify(metadata));
  }
  const { data, status } = await requestJson(`/api/workspaces/${ws}/documents`, {
    ...options,
    method: 'POST',
    body: formData,
  });
  return {
    document: data?.document ?? null,
    duplicate: Boolean(data?.duplicate),
    status,
  };
}

export async function retryDocument(workspaceId, documentId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const id = encodeURIComponent(documentId);
  const { data } = await requestJson(`/api/workspaces/${ws}/documents/${id}/retry`, {
    ...options,
    method: 'POST',
  });
  return data;
}

export async function deleteDocument(workspaceId, documentId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const id = encodeURIComponent(documentId);
  const { data } = await requestJson(`/api/workspaces/${ws}/documents/${id}`, {
    ...options,
    method: 'DELETE',
  });
  return data;
}

export async function resetSandbox(options = {}) {
  const { data } = await requestJson('/api/sandbox/reset', {
    ...options,
    method: 'POST',
  });
  return data;
}

export async function getDocumentPreview(
  workspaceId,
  documentId,
  { page, section, row, row_end, excerpt } = {},
  options = {},
) {
  const ws = encodeURIComponent(workspaceId);
  const id = encodeURIComponent(documentId);
  const selectors = {};
  if (page !== undefined && page !== null && page !== '') {
    selectors.page = page;
  }
  if (section) {
    selectors.section = String(section).slice(0, 300);
  }
  if (row !== undefined && row !== null && row !== '') {
    selectors.row = row;
  }
  if (row_end !== undefined && row_end !== null && row_end !== '') {
    selectors.row_end = row_end;
  }
  if (excerpt) {
    selectors.excerpt = String(excerpt).slice(0, 300);
  }
  const path = `/api/workspaces/${ws}/documents/${id}/preview`;
  const { data } = await requestJson(path, {
    ...options,
    method: 'POST',
    headers: { ...options.headers, 'Content-Type': 'application/json' },
    body: JSON.stringify(selectors),
  });
  if (!data || typeof data !== 'object') {
    return null;
  }
  const { url: safeContentUrl } = sanitizeCitationUrl(data.content_url, data.page ?? page ?? null);
  return {
    ...data,
    content_url: safeContentUrl,
  };
}

export async function listConversations(workspaceId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const { data } = await requestJson(`/api/workspaces/${ws}/conversations`, options);
  if (!Array.isArray(data?.conversations)) {
    throw new ChatRequestError('The server returned an invalid conversation list.', {
      code: 'INVALID_INVENTORY',
    });
  }
  return data;
}

export async function createConversation(
  workspaceId,
  { title = 'New chat', conversation_id, selected_document_ids } = {},
  options = {},
) {
  const ws = encodeURIComponent(workspaceId);
  const payload = {
    title: typeof title === 'string' && title.trim() ? title.trim() : 'New chat',
  };
  if (conversation_id) {
    payload.conversation_id = conversation_id;
  }
  if (Array.isArray(selected_document_ids)) {
    payload.selected_document_ids = selected_document_ids;
  }
  const { data } = await requestJson(`/api/workspaces/${ws}/conversations`, {
    ...options,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: JSON.stringify(payload),
  });
  return data;
}

export async function getConversation(workspaceId, conversationId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const cid = encodeURIComponent(conversationId);
  const { data } = await requestJson(`/api/workspaces/${ws}/conversations/${cid}`, options);
  if (!data || typeof data !== 'object' || !data.conversation || !Array.isArray(data.messages)) {
    throw new ChatRequestError('The server returned an invalid conversation payload.', {
      code: 'INVALID_INVENTORY',
    });
  }
  return data;
}

export async function updateConversation(
  workspaceId,
  conversationId,
  { title, selected_document_ids } = {},
  options = {},
) {
  const ws = encodeURIComponent(workspaceId);
  const cid = encodeURIComponent(conversationId);
  const payload = {};
  if (typeof title === 'string') {
    const trimmed = title.trim();
    if (!trimmed) {
      throw new ChatRequestError('Enter a conversation title.', { code: 'INVALID_INPUT' });
    }
    payload.title = trimmed;
  }
  if (Array.isArray(selected_document_ids)) {
    payload.selected_document_ids = selected_document_ids;
  }
  const { data } = await requestJson(`/api/workspaces/${ws}/conversations/${cid}`, {
    ...options,
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: JSON.stringify(payload),
  });
  return data;
}

export async function deleteConversation(workspaceId, conversationId, options = {}) {
  const ws = encodeURIComponent(workspaceId);
  const cid = encodeURIComponent(conversationId);
  const { data } = await requestJson(`/api/workspaces/${ws}/conversations/${cid}`, {
    ...options,
    method: 'DELETE',
  });
  return data;
}
