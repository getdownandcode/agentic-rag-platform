import { normalizeCitations, normalizeTools } from './citations.js';
import { MAX_QUESTION_LENGTH } from './constants.js';

const CONTROL_CHAR_RE = /[\u0000-\u001F\u007F]/;
const CONVERSATION_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const MAX_HISTORY_TURNS = 6;
const MAX_HISTORY_ANSWER_LENGTH = 1500;

export class ChatRequestError extends Error {
  /**
   * @param {string} message
   * @param {{ status?: number, code?: string }} [options]
   */
  constructor(message, options = {}) {
    super(message);
    this.name = 'ChatRequestError';
    this.status = options.status ?? null;
    this.code = options.code ?? 'REQUEST_ERROR';
  }
}

/**
 * Safely read VITE_API_BASE in Vite without breaking Node test imports.
 * @returns {string}
 */
export function getConfiguredApiBase() {
  try {
    if (typeof import.meta !== 'undefined' && import.meta.env && typeof import.meta.env.VITE_API_BASE === 'string') {
      return import.meta.env.VITE_API_BASE;
    }
  } catch {
    // Ignore environments without import.meta.env.
  }
  return '';
}

/**
 * Resolve an API endpoint path against an optional API base URL.
 * Empty base defaults to same-origin path.
 *
 * @param {string | undefined | null} apiBase
 * @param {string} path
 * @returns {string}
 */
export function resolveApiEndpoint(apiBase, path) {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  if (apiBase === undefined || apiBase === null) {
    return normalizedPath;
  }
  if (typeof apiBase !== 'string') {
    throw new ChatRequestError('Invalid API base URL configuration.', { code: 'INVALID_API_BASE' });
  }
  if (CONTROL_CHAR_RE.test(apiBase) || apiBase.includes('\\')) {
    throw new ChatRequestError('Invalid API base URL configuration.', { code: 'INVALID_API_BASE' });
  }

  const trimmed = apiBase.trim();
  if (!trimmed) {
    return normalizedPath;
  }
  if (trimmed.startsWith('//')) {
    throw new ChatRequestError('Protocol-relative API base URLs are not allowed.', {
      code: 'INVALID_API_BASE',
    });
  }

  if (trimmed.startsWith('/')) {
    const cleanBase = trimmed.replace(/\/+$/, '');
    return `${cleanBase}${normalizedPath}`;
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new ChatRequestError('Invalid API base URL configuration.', { code: 'INVALID_API_BASE' });
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ChatRequestError('API base URL must use http or https.', { code: 'INVALID_API_BASE' });
  }
  if (parsed.username || parsed.password) {
    throw new ChatRequestError('API base URL must not contain credentials.', {
      code: 'INVALID_API_BASE',
    });
  }

  const qIndex = normalizedPath.indexOf('?');
  const pathPart = qIndex === -1 ? normalizedPath : normalizedPath.slice(0, qIndex);
  const queryPart = qIndex === -1 ? '' : normalizedPath.slice(qIndex);

  const cleanPathname = parsed.pathname.replace(/\/+$/, '');
  parsed.pathname = `${cleanPathname}${pathPart}`;
  parsed.search = queryPart;
  parsed.hash = '';
  return parsed.toString();
}

/**
 * Resolve the POST /api/chat endpoint from an optional API base.
 * Empty base defaults to same-origin "/api/chat".
 *
 * @param {string | undefined | null} apiBase
 * @returns {string}
 */
export function resolveChatEndpoint(apiBase) {
  return resolveApiEndpoint(apiBase, '/api/chat');
}

/**
 * Create a stateful, chunk-boundary-safe SSE parser supporting LF, CRLF, and bare CR.
 *
 * @param {(event: { event: string, data: string, id: string | null }) => void} onEvent
 */
export function createSseParser(onEvent) {
  let lineBuffer = '';
  let pendingCR = false;
  let sawFirstChunk = false;
  let eventType = '';
  let dataLines = [];
  let hasData = false;
  let lastEventId = null;

  const dispatch = () => {
    if (hasData) {
      const event = {
        event: eventType || 'message',
        data: dataLines.join('\n'),
        id: lastEventId,
      };
      eventType = '';
      dataLines = [];
      hasData = false;
      onEvent(event);
      return;
    }
    eventType = '';
    dataLines = [];
    hasData = false;
  };

  const processLine = (line) => {
    if (line === '') {
      dispatch();
      return;
    }
    if (line.startsWith(':')) {
      return;
    }

    const colonIndex = line.indexOf(':');
    let field;
    let value;
    if (colonIndex === -1) {
      field = line;
      value = '';
    } else {
      field = line.slice(0, colonIndex);
      value = line.slice(colonIndex + 1);
      if (value.startsWith(' ')) {
        value = value.slice(1);
      }
    }

    if (field === 'event') {
      eventType = value;
    } else if (field === 'data') {
      dataLines.push(value);
      hasData = true;
    } else if (field === 'id') {
      if (!value.includes('\0')) {
        lastEventId = value;
      }
    }
  };

  return {
    /**
     * @param {string} chunk
     */
    feed(chunk) {
      if (typeof chunk !== 'string' || chunk.length === 0) {
        return;
      }

      let index = 0;
      if (!sawFirstChunk) {
        sawFirstChunk = true;
        if (chunk.charCodeAt(0) === 0xfeff) {
          index = 1;
        }
      }

      if (pendingCR && index < chunk.length) {
        pendingCR = false;
        if (chunk.charCodeAt(index) === 0x0a) {
          index += 1;
        }
      }

      let segmentStart = index;
      while (index < chunk.length) {
        const code = chunk.charCodeAt(index);
        if (code === 0x0d || code === 0x0a) {
          lineBuffer += chunk.slice(segmentStart, index);
          processLine(lineBuffer);
          lineBuffer = '';

          if (code === 0x0d) {
            if (index + 1 < chunk.length) {
              if (chunk.charCodeAt(index + 1) === 0x0a) {
                index += 1;
              }
            } else {
              pendingCR = true;
            }
          }

          index += 1;
          segmentStart = index;
        } else {
          index += 1;
        }
      }

      if (segmentStart < chunk.length) {
        lineBuffer += chunk.slice(segmentStart);
      }
    },

    flush() {
      pendingCR = false;
      if (lineBuffer.length > 0) {
        processLine(lineBuffer);
        lineBuffer = '';
      }
      if (hasData) {
        dispatch();
      }
    },
  };
}

function capMessage(text, maxLength = 400) {
  const trimmed = text.trim();
  if (!trimmed) {
    return '';
  }
  return trimmed.length > maxLength ? `${trimmed.slice(0, maxLength - 1)}…` : trimmed;
}

/**
 * Parse a framed SSE event into a typed chat event or null if ignorable.
 *
 * @param {{ event?: string, data?: string }} rawEvent
 * @returns
 *   | { type: 'status', message: string, kind?: 'provider', phase?: 'trying'|'failed'|'responded'|'fallback' }
 *   | { type: 'answer', answer: string, answerModel: string | null, answerProvider: string | null, answerMode: 'llm'|'extractive'|null, citations: Array<any>, tools: Array<any> }
 *   | { type: 'error', message: string, code?: string }
 *   | null
 */
export function parseChatSseEvent(rawEvent) {
  if (!rawEvent || typeof rawEvent.data !== 'string') {
    return null;
  }

  const eventName = typeof rawEvent.event === 'string' ? rawEvent.event.trim().toLowerCase() : 'message';
  if (eventName !== 'status' && eventName !== 'answer' && eventName !== 'error') {
    return null;
  }

  const trimmedData = rawEvent.data.trim();
  if (!trimmedData) {
    return null;
  }

  let payload;
  try {
    payload = JSON.parse(trimmedData);
  } catch {
    if (eventName === 'error') {
      const fallback = capMessage(trimmedData, 300);
      if (fallback && !fallback.startsWith('{') && !fallback.startsWith('[')) {
        return { type: 'error', message: fallback, code: 'SERVER_ERROR' };
      }
    }
    return {
      type: 'error',
      message: `Received a malformed ${eventName} event from the server.`,
      code: 'MALFORMED_EVENT',
    };
  }

  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return {
      type: 'error',
      message: `Received an unexpected ${eventName} event payload.`,
      code: 'INVALID_EVENT_PAYLOAD',
    };
  }

  if (eventName === 'status') {
    if (typeof payload.message !== 'string') {
      return null;
    }
    const message = capMessage(payload.message, 240);
    if (!message) return null;
    if (payload.kind === 'provider' && ['trying', 'failed', 'responded', 'fallback'].includes(payload.phase)) {
      return { type: 'status', message, kind: 'provider', phase: payload.phase };
    }
    return { type: 'status', message };
  }

  if (eventName === 'answer') {
    if (typeof payload.answer !== 'string' || !payload.answer.trim()) {
      return {
        type: 'error',
        message: 'The server returned an answer event without answer text.',
        code: 'INVALID_ANSWER_PAYLOAD',
      };
    }
    return {
      type: 'answer',
      answer: payload.answer,
      answerModel: typeof payload.answer_model === 'string'
        ? capMessage(payload.answer_model, 160) || null
        : null,
      answerProvider: typeof payload.answer_provider === 'string'
        ? capMessage(payload.answer_provider, 80) || null
        : null,
      answerMode: ['llm', 'extractive'].includes(payload.answer_mode) ? payload.answer_mode : null,
      conversationId: typeof payload.conversation_id === 'string'
        ? capMessage(payload.conversation_id, 64) || null
        : null,
      citations: normalizeCitations(payload.citations),
      tools: normalizeTools(payload.tools),
    };
  }

  const message =
    typeof payload.message === 'string' && payload.message.trim()
      ? capMessage(payload.message, 400)
      : 'The server reported an error while answering this question.';
  return { type: 'error', message, code: 'SERVER_ERROR' };
}

function defaultMessageForStatus(status) {
  if (status === 400) {
    return 'The request could not be processed. Check the question and filters, then try again.';
  }
  if (status === 404) {
    return 'The chat endpoint (/api/chat) was not found. Check backend routing or VITE_API_BASE.';
  }
  if (status === 413) {
    return 'The question exceeded the server size limit. Shorten it and try again.';
  }
  if (status === 422) {
    return 'The server rejected the question format or filters. Adjust the inputs and try again.';
  }
  if (status === 429) {
    return 'Too many requests were sent in a short time. Wait a moment and try again.';
  }
  if (status >= 500) {
    return `The server encountered an error (HTTP ${status}). Try again shortly.`;
  }
  return `Request failed with HTTP ${status}.`;
}

/**
 * Extract a concise, safe user-facing message from an HTTP error response body.
 *
 * @param {number} status
 * @param {string | null} contentType
 * @param {string} rawBody
 * @returns {string}
 */
export function extractHttpErrorMessage(status, contentType, rawBody) {
  const mime = typeof contentType === 'string' ? contentType.toLowerCase() : '';
  const body = typeof rawBody === 'string' ? rawBody.trim() : '';

  if (body && (mime.includes('json') || body.startsWith('{'))) {
    try {
      const parsed = JSON.parse(body);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        if (typeof parsed.message === 'string' && parsed.message.trim()) {
          return capMessage(parsed.message);
        }
        if (typeof parsed.error === 'string' && parsed.error.trim()) {
          return capMessage(parsed.error);
        }
        if (typeof parsed.detail === 'string' && parsed.detail.trim()) {
          return capMessage(parsed.detail);
        }
        if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
          const items = parsed.detail
            .map((item) => {
              if (!item || typeof item !== 'object') {
                return null;
              }
              const msg = typeof item.msg === 'string' ? item.msg.trim() : '';
              if (!msg) {
                return null;
              }
              const loc = Array.isArray(item.loc)
                ? item.loc.filter((part) => part !== 'body').join('.')
                : '';
              return loc ? `${loc}: ${msg}` : msg;
            })
            .filter(Boolean);
          if (items.length > 0) {
            return capMessage(items.join('; '));
          }
        }
      }
    } catch {
      // Fall through to status default when JSON cannot be parsed.
    }
  }

  return defaultMessageForStatus(status);
}

export function normalizeDocumentIds(documentIds) {
  if (!Array.isArray(documentIds)) return [];
  return [...new Set(documentIds.map((rawId) =>
    typeof rawId === 'string' ? rawId.trim() : typeof rawId === 'number' ? String(rawId) : ''
  ).filter(Boolean))];
}

export function sameDocumentIds(left, right) {
  const a = normalizeDocumentIds(left).sort();
  const b = normalizeDocumentIds(right).sort();
  return a.length === b.length && a.every((id, index) => id === b[index]);
}

/**
 * Validate and build the POST /api/chat request body.
 * Omits empty optional workspace_id, document_ids, company, and year fields.
 *
 * @param {{
 *   question: string,
 *   workspaceId?: string,
 *   documentIds?: string[],
 *   company?: string,
 *   year?: string,
 *   previousContext?: {question: string, workspaceId: string, documentIds: string[]},
 *   conversationId?: string,
 *   history?: Array<{question: string, answer?: string | null, workspaceId?: string, workspace_id?: string, documentIds?: string[], document_ids?: string[]}>,
 * }} input
 */
export function buildChatPayload({
  question,
  workspaceId,
  documentIds,
  company,
  year,
  previousContext,
  conversationId,
  history,
}) {
  const trimmedQuestion = typeof question === 'string' ? question.trim() : '';
  if (!trimmedQuestion) {
    throw new ChatRequestError('Enter a question before sending.', { code: 'EMPTY_QUESTION' });
  }
  if (trimmedQuestion.length > MAX_QUESTION_LENGTH) {
    throw new ChatRequestError(
      `Questions must be ${MAX_QUESTION_LENGTH} characters or fewer.`,
      { code: 'QUESTION_TOO_LONG' },
    );
  }

  const payload = { question: trimmedQuestion };
  if (typeof workspaceId === 'string' && workspaceId.trim()) {
    payload.workspace_id = workspaceId.trim();
  }
  const cleaned = normalizeDocumentIds(documentIds);
  if (cleaned.length > 0) payload.document_ids = cleaned;
  const trimmedConversationId = typeof conversationId === 'string' ? conversationId.trim() : '';
  if (CONVERSATION_ID_RE.test(trimmedConversationId)) {
    payload.conversation_id = trimmedConversationId;
  }
  const previousQuestion = typeof previousContext?.question === 'string' ? previousContext.question.trim() : '';
  if (previousQuestion && previousQuestion.length <= MAX_QUESTION_LENGTH
      && payload.workspace_id && previousContext.workspaceId === payload.workspace_id
      && cleaned.length > 0 && sameDocumentIds(cleaned, previousContext.documentIds)) {
    payload.previous_context = {
      question: previousQuestion,
      workspace_id: payload.workspace_id,
      document_ids: cleaned,
    };
  }
  if (Array.isArray(history) && payload.workspace_id && cleaned.length > 0) {
    const scopedHistory = [];
    for (const turn of history) {
      if (!turn || typeof turn !== 'object') {
        continue;
      }
      const turnWorkspaceId = typeof turn.workspaceId === 'string'
        ? turn.workspaceId.trim()
        : (typeof turn.workspace_id === 'string' ? turn.workspace_id.trim() : '');
      const turnDocIds = turn.documentIds ?? turn.document_ids;
      if (turnWorkspaceId !== payload.workspace_id || !sameDocumentIds(cleaned, turnDocIds)) {
        continue;
      }
      const turnQuestion = typeof turn.question === 'string'
        ? turn.question.trim().slice(0, MAX_QUESTION_LENGTH).trim()
        : '';
      if (!turnQuestion) {
        continue;
      }
      const turnAnswer = typeof turn.answer === 'string'
        ? turn.answer.trim().slice(0, MAX_HISTORY_ANSWER_LENGTH).trim()
        : '';
      const entry = {
        question: turnQuestion,
        workspace_id: payload.workspace_id,
        document_ids: cleaned,
      };
      if (turnAnswer) {
        entry.answer = turnAnswer;
      }
      scopedHistory.push(entry);
    }
    if (scopedHistory.length > 0) {
      payload.history = scopedHistory.slice(-MAX_HISTORY_TURNS);
    }
  }
  if (typeof company === 'string' && company.trim()) {
    payload.company = company.trim();
  }
  if (typeof year === 'string' && year.trim()) {
    payload.year = year.trim();
  }
  return payload;
}

function isAbortError(error, signal) {
  if (signal?.aborted) {
    return true;
  }
  return Boolean(error && typeof error === 'object' && error.name === 'AbortError');
}

/**
 * Send a chat question to POST /api/chat and consume SSE status, answer, and error events.
 *
 * @param {{
 *   question: string,
 *   workspaceId?: string,
 *   documentIds?: string[],
 *   company?: string,
 *   year?: string,
 *   previousContext?: {question: string, workspaceId: string, documentIds: string[]},
 *   conversationId?: string,
 *   history?: Array<{question: string, answer?: string | null, workspaceId?: string, workspace_id?: string, documentIds?: string[], document_ids?: string[]}>,
 *   apiBase?: string,
 *   signal?: AbortSignal,
 *   fetchImpl?: typeof fetch,
 *   onStatus?: (message: string, routing?: { phase: 'trying'|'failed'|'responded'|'fallback' }) => void,
 *   onAnswer?: (payload: { answer: string, answerModel: string | null, answerProvider: string | null, answerMode: 'llm'|'extractive'|null, conversationId: string | null, citations: Array<any>, tools: Array<any> }) => void,
 *   onError?: (payload: { message: string, code?: string }) => void,
 * }} options
 * @returns {Promise<{ outcome: 'answer' | 'error' | 'aborted' }>}
 */
export async function streamChat({
  question,
  workspaceId,
  documentIds,
  company,
  year,
  previousContext,
  conversationId,
  history,
  apiBase = getConfiguredApiBase(),
  signal,
  fetchImpl = globalThis.fetch,
  onStatus,
  onAnswer,
  onError,
}) {
  const payload = buildChatPayload({
    question,
    workspaceId,
    documentIds,
    company,
    year,
    previousContext,
    conversationId,
    history,
  });
  const endpoint = resolveChatEndpoint(apiBase);

  if (typeof fetchImpl !== 'function') {
    throw new ChatRequestError('Fetch API is not available in this environment.', {
      code: 'NO_FETCH',
    });
  }

  if (signal?.aborted) {
    return { outcome: 'aborted' };
  }

  let response;
  try {
    response = await fetchImpl(endpoint, {
      method: 'POST',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if (isAbortError(error, signal)) {
      return { outcome: 'aborted' };
    }
    throw new ChatRequestError(
      'Unable to reach the server. Check your connection or backend availability and try again.',
      { code: 'NETWORK_ERROR' },
    );
  }

  const contentType = response.headers?.get?.('content-type') ?? '';

  if (!response.ok) {
    let rawBody = '';
    try {
      rawBody = await response.text();
    } catch (error) {
      if (isAbortError(error, signal)) {
        return { outcome: 'aborted' };
      }
      rawBody = '';
    }
    throw new ChatRequestError(
      extractHttpErrorMessage(response.status, contentType, rawBody),
      { status: response.status, code: 'HTTP_ERROR' },
    );
  }

  const lowerType = contentType.toLowerCase();
  if (lowerType.includes('text/html')) {
    throw new ChatRequestError(
      'Received an HTML page instead of an event stream. Check that /api/chat routes to the backend or set VITE_API_BASE.',
      { status: response.status, code: 'INVALID_CONTENT_TYPE' },
    );
  }
  if (lowerType.includes('application/json')) {
    let rawBody = '';
    try {
      rawBody = await response.text();
    } catch (error) {
      if (isAbortError(error, signal)) {
        return { outcome: 'aborted' };
      }
      rawBody = '';
    }
    const detail = extractHttpErrorMessage(response.status, contentType, rawBody);
    const message =
      detail !== defaultMessageForStatus(response.status)
        ? detail
        : 'Expected a text/event-stream response from /api/chat, but received JSON.';
    throw new ChatRequestError(message, {
      status: response.status,
      code: 'INVALID_CONTENT_TYPE',
    });
  }

  let outcome = null;

  const handleRawEvent = (rawEvent) => {
    const parsed = parseChatSseEvent(rawEvent);
    if (!parsed || outcome || signal?.aborted) {
      return;
    }
    if (parsed.type === 'status') {
      onStatus?.(parsed.message, parsed.kind === 'provider' ? { phase: parsed.phase } : undefined);
    } else if (parsed.type === 'answer') {
      outcome = 'answer';
      onAnswer?.({
        answer: parsed.answer,
        answerModel: parsed.answerModel,
        answerProvider: parsed.answerProvider,
        answerMode: parsed.answerMode,
        conversationId: parsed.conversationId,
        citations: parsed.citations,
        tools: parsed.tools,
      });
    } else if (parsed.type === 'error') {
      outcome = 'error';
      onError?.({ message: parsed.message, code: parsed.code });
    }
  };

  const parser = createSseParser(handleRawEvent);

  if (!response.body || typeof response.body.getReader !== 'function') {
    let text = '';
    try {
      text = await response.text();
    } catch (error) {
      if (isAbortError(error, signal)) {
        return { outcome: 'aborted' };
      }
      throw new ChatRequestError('Failed while reading the response stream.', {
        code: 'STREAM_READ_ERROR',
      });
    }
    if (signal?.aborted) {
      return { outcome: 'aborted' };
    }
    parser.feed(text);
    parser.flush();
  } else {
    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let readerClosed = false;

    const cancelReader = () => {
      if (!readerClosed) {
        readerClosed = true;
        return reader.cancel().catch(() => {});
      }
      return Promise.resolve();
    };

    const onAbort = () => {
      void cancelReader();
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    try {
      while (true) {
        if (signal?.aborted) {
          void cancelReader();
          return { outcome: 'aborted' };
        }
        const { value, done } = await reader.read();
        if (signal?.aborted) {
          void cancelReader();
          return { outcome: 'aborted' };
        }
        if (done) {
          readerClosed = true;
          break;
        }
        if (value) {
          const decoded = typeof value === 'string' ? value : decoder.decode(value, { stream: true });
          parser.feed(decoded);
          if (outcome) {
            // A terminal event completes the protocol even if the transport never closes.
            void cancelReader();
            break;
          }
        }
      }
      if (!outcome) {
        const trailing = decoder.decode();
        if (trailing) parser.feed(trailing);
        parser.flush();
      }
    } catch (error) {
      if (isAbortError(error, signal)) {
        return { outcome: 'aborted' };
      }
      throw new ChatRequestError(
        'The response stream was interrupted before completion. Try asking again.',
        { code: 'STREAM_READ_ERROR' },
      );
    } finally {
      signal?.removeEventListener('abort', onAbort);
      try {
        reader.releaseLock?.();
      } catch {
        // Ignore lock release errors after cancellation.
      }
    }
  }

  if (signal?.aborted && !outcome) {
    return { outcome: 'aborted' };
  }

  if (!outcome) {
    onError?.({
      message: 'The response stream ended before an answer arrived. Try asking again.',
      code: 'INCOMPLETE_STREAM',
    });
    return { outcome: 'error' };
  }

  return { outcome };
}
