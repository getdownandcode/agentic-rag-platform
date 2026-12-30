import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { resetSandbox } from '../src/lib/api.js';
import {
  formatCitationKind,
  formatCitationLocation,
  normalizeCitation,
  normalizeCitations,
  sanitizeCitationUrl,
  summarizeTool,
} from '../src/lib/citations.js';
import {
  omitDuplicateSourceList,
  parseAnswerBlocks,
  parseInlineTokens,
  splitHighlightSegments,
} from '../src/lib/renderText.js';
import {
  ChatRequestError,
  buildChatPayload,
  createSseParser,
  extractHttpErrorMessage,
  parseChatSseEvent,
  resolveApiEndpoint,
  resolveChatEndpoint,
  streamChat,
} from '../src/lib/sse.js';

/**
 * Helper to create a ReadableStream from arbitrary string or Uint8Array chunks.
 * @param {Array<string | Uint8Array>} chunks
 * @param {{ contentType?: string, status?: number }} [options]
 */
function makeSseResponse(chunks, options = {}) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(typeof chunk === 'string' ? encoder.encode(chunk) : chunk);
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: options.status ?? 200,
    headers: {
      'content-type': options.contentType ?? 'text/event-stream; charset=utf-8',
    },
  });
}

describe('resolveChatEndpoint', () => {
  it('defaults to same-origin /api/chat when VITE_API_BASE is absent or blank', () => {
    assert.equal(resolveChatEndpoint(undefined), '/api/chat');
    assert.equal(resolveChatEndpoint(null), '/api/chat');
    assert.equal(resolveChatEndpoint(''), '/api/chat');
    assert.equal(resolveChatEndpoint('   '), '/api/chat');
  });

  it('normalizes trailing slashes for relative and absolute bases', () => {
    assert.equal(resolveChatEndpoint('/proxy/'), '/proxy/api/chat');
    assert.equal(resolveChatEndpoint('https://api.example.com'), 'https://api.example.com/api/chat');
    assert.equal(resolveChatEndpoint('https://api.example.com/v1///'), 'https://api.example.com/v1/api/chat');
    assert.equal(resolveChatEndpoint('http://localhost:8000'), 'http://localhost:8000/api/chat');
    assert.equal(
      resolveApiEndpoint('https://api.example.com/v1/', '/api/workspaces?limit=10'),
      'https://api.example.com/v1/api/workspaces?limit=10',
    );
  });

  it('rejects unsafe API bases', () => {
    assert.throws(() => resolveChatEndpoint('//evil.example'), ChatRequestError);
    assert.throws(() => resolveChatEndpoint('javascript:alert(1)'), ChatRequestError);
    assert.throws(() => resolveChatEndpoint('https://user:pass@api.example.com'), ChatRequestError);
    assert.throws(() => resolveChatEndpoint('https://api.example.com\n/x'), ChatRequestError);
    assert.throws(() => resolveChatEndpoint('https://api.example.com\\x'), ChatRequestError);
  });
});

describe('buildChatPayload', () => {
  it('omits empty optional company and year fields', () => {
    assert.deepEqual(buildChatPayload({ question: '  FY25 revenue?  ', company: '', year: '  ' }), {
      question: 'FY25 revenue?',
    });
    assert.deepEqual(
      buildChatPayload({
        question: 'FY25 revenue?',
        company: 'Northstar Components',
        year: 'FY25',
      }),
      {
        question: 'FY25 revenue?',
        company: 'Northstar Components',
        year: 'FY25',
      },
    );
  });

  it('includes workspace_id and deduplicated document_ids when provided', () => {
    assert.deepEqual(
      buildChatPayload({
        question: 'Summarize Q3 metrics',
        workspaceId: '  ws-123  ',
        documentIds: ['doc-a', ' doc-b ', 'doc-a', ''],
      }),
      {
        question: 'Summarize Q3 metrics',
        workspace_id: 'ws-123',
        document_ids: ['doc-a', 'doc-b'],
      },
    );
    assert.deepEqual(
      buildChatPayload({
        question: 'Summarize Q3 metrics',
        workspaceId: '   ',
        documentIds: [],
      }),
      {
        question: 'Summarize Q3 metrics',
      },
    );
  });

  it('includes only the previous question for an exact nonempty workspace/doc scope', () => {
    const previousContext = { question: 'What does Enterprise cost?', workspaceId: 'sample', documentIds: ['a', 'b'], answer: 'Do not send this' };
    const input = { question: 'What is the entire cost?', workspaceId: 'sample', documentIds: ['b', 'a', 'a'], previousContext };
    assert.deepEqual(buildChatPayload(input).previous_context, {
      question: 'What does Enterprise cost?', workspace_id: 'sample', document_ids: ['b', 'a'],
    });
    for (const modified of [
      { workspaceId: 'private' }, { documentIds: ['a'] }, { documentIds: [] }, { documentIds: undefined },
      { previousContext: { ...previousContext, question: 'x'.repeat(1001) } },
    ]) {
      assert.equal(buildChatPayload({ ...input, ...modified }).previous_context, undefined);
    }
  });

  it('rejects empty questions and inputs over 1000 characters', () => {
    assert.throws(() => buildChatPayload({ question: '   ' }), /Enter a question/);
    assert.throws(() => buildChatPayload({ question: 'a'.repeat(1001) }), /1000/);
    assert.equal(buildChatPayload({ question: 'a'.repeat(1000) }).question.length, 1000);
  });

  it('includes conversation_id and bounded scoped history while preserving previous_context', () => {
    const turns = Array.from({ length: 8 }, (_, index) => ({
      question: `  Question ${index + 1} ${'q'.repeat(1100)}  `,
      answer: `  Answer ${index + 1} ${'a'.repeat(1600)}  `,
      workspaceId: 'sample',
      documentIds: ['b', 'a'],
    }));
    turns.splice(
      3,
      0,
      {
        question: 'Wrong workspace turn',
        answer: 'Should be dropped',
        workspaceId: 'private',
        documentIds: ['a', 'b'],
      },
      {
        question: 'Wrong document scope turn',
        answer: 'Should be dropped',
        workspaceId: 'sample',
        documentIds: ['a'],
      },
    );

    const payload = buildChatPayload({
      question: 'And what about local taxes?',
      workspaceId: 'sample',
      documentIds: ['a', 'b', 'a'],
      conversationId: '  conv_123-abc  ',
      previousContext: {
        question: 'Question 8',
        workspaceId: 'sample',
        documentIds: ['b', 'a'],
      },
      history: turns,
    });

    assert.equal(payload.conversation_id, 'conv_123-abc');
    assert.deepEqual(payload.previous_context, {
      question: 'Question 8',
      workspace_id: 'sample',
      document_ids: ['a', 'b'],
    });
    assert.equal(payload.history.length, 6);
    assert.ok(payload.history[0].question.startsWith('Question 3 '));
    assert.ok(payload.history[5].question.startsWith('Question 8 '));
    for (const entry of payload.history) {
      assert.equal(entry.workspace_id, 'sample');
      assert.deepEqual(entry.document_ids, ['a', 'b']);
      assert.equal(entry.question.length, 1000);
      assert.equal(entry.answer.length, 1500);
    }

    const withoutAnswer = buildChatPayload({
      question: 'Follow up?',
      workspaceId: 'sample',
      documentIds: ['a'],
      conversationId: '   ',
      history: [
        { question: 'Extractive turn', workspaceId: 'sample', documentIds: ['a'] },
        { question: 'Blank answer turn', answer: '   ', workspaceId: 'sample', documentIds: ['a'] },
      ],
    });
    assert.equal(withoutAnswer.conversation_id, undefined);
    assert.deepEqual(withoutAnswer.history, [
      { question: 'Extractive turn', workspace_id: 'sample', document_ids: ['a'] },
      { question: 'Blank answer turn', workspace_id: 'sample', document_ids: ['a'] },
    ]);
  });

  it('passes conversation_id through onAnswer in streamChat', async () => {
    let received = null;
    const result = await streamChat({
      question: 'What is the limit?',
      conversationId: 'conv-42',
      fetchImpl: async () =>
        makeSseResponse([
          'event: answer\ndata: {"answer":"$220 per night [1].","conversation_id":"conv-42","citations":[],"tools":[]}\n\n',
        ]),
      onAnswer: (payload) => {
        received = payload;
      },
    });
    assert.equal(result.outcome, 'answer');
    assert.equal(received.conversationId, 'conv-42');
  });
});

describe('createSseParser', () => {
  it('handles events split across arbitrary single-byte and mid-line chunk boundaries', () => {
    const events = [];
    const parser = createSseParser((event) => events.push(event));

    const wire =
      'event: status\n' +
      'data: {"message":"Searching filings"}\n\n' +
      'event: answer\n' +
      'data: {"answer":"Revenue was $482M [1].",\n' +
      'data: "citations":[{"id":1,"kind":"pdf","title":"FY25 Report","excerpt":"$482M","page":14}],"tools":[]}\n\n';

    for (let i = 0; i < wire.length; i += 3) {
      parser.feed(wire.slice(i, i + 3));
    }
    parser.flush();

    assert.equal(events.length, 2);
    assert.equal(events[0].event, 'status');
    assert.equal(events[0].data, '{"message":"Searching filings"}');
    assert.equal(events[1].event, 'answer');
    const parsedAnswer = JSON.parse(events[1].data);
    assert.equal(parsedAnswer.answer, 'Revenue was $482M [1].');
    assert.equal(parsedAnswer.citations[0].page, 14);
  });

  it('handles CRLF split across chunk boundaries without emitting phantom events', () => {
    const events = [];
    const parser = createSseParser((event) => events.push(event));

    parser.feed('event: status\r');
    parser.feed('\ndata: {"message":"Step 1"}\r');
    assert.equal(events.length, 0);
    parser.feed('\n');
    assert.equal(events.length, 0);
    parser.feed('\r');
    assert.equal(events.length, 1);
    assert.equal(events[0].event, 'status');
    assert.equal(events[0].data, '{"message":"Step 1"}');
    parser.feed('\n');
    assert.equal(events.length, 1);

    // Bare CR line endings and comment heartbeats.
    parser.feed(': keepalive\r\revent: error\rdata: {"message":"Timeout"}\r\r');
    assert.equal(events.length, 2);
    assert.equal(events[1].event, 'error');
    assert.equal(events[1].data, '{"message":"Timeout"}');
  });

  it('strips UTF-8 BOM, strips only one leading space after colon, and ignores comments', () => {
    const events = [];
    const parser = createSseParser((event) => events.push(event));

    parser.feed('\uFEFF: ping\n\n');
    parser.feed('id: 42\n');
    parser.feed('event: status\n');
    parser.feed('data:  leading space preserved\n\n');
    parser.flush();

    assert.equal(events.length, 1);
    assert.equal(events[0].id, '42');
    assert.equal(events[0].data, ' leading space preserved');
  });

  it('does not emit unterminated events until flush() is called', () => {
    const events = [];
    const parser = createSseParser((event) => events.push(event));

    parser.feed('event: status\ndata: {"message":"Partial"}');
    assert.equal(events.length, 0);
    parser.flush();
    assert.equal(events.length, 1);
    assert.equal(events[0].data, '{"message":"Partial"}');
    // Second flush does not duplicate.
    parser.flush();
    assert.equal(events.length, 1);
  });

  it('handles multi-byte UTF-8 characters split across network chunks via streamChat', async () => {
    const encoder = new TextEncoder();
    const raw =
      'event: status\n' +
      'data: {"message":"Checking Northstar — FY25…"}\n\n' +
      'event: answer\n' +
      'data: {"answer":"Revenue rose 9.5% — €42M equivalent [1].","answer_model":"openai/gpt-oss-120b","answer_provider":"groq","citations":[{"id":1,"kind":"row","title":"Summary","excerpt":"Revenue €42M"}],"tools":[]}\n\n';
    const bytes = encoder.encode(raw);

    const chunks = [];
    for (let i = 0; i < bytes.length; i += 5) {
      chunks.push(bytes.subarray(i, i + 5));
    }

    const statuses = [];
    let answerEvent = null;

    const result = await streamChat({
      question: 'FY25 revenue?',
      apiBase: '',
      fetchImpl: async () => makeSseResponse(chunks),
      onStatus: (msg) => statuses.push(msg),
      onAnswer: (payload) => {
        answerEvent = payload;
      },
    });

    assert.equal(result.outcome, 'answer');
    assert.deepEqual(statuses, ['Checking Northstar — FY25…']);
    assert.equal(answerEvent.answer, 'Revenue rose 9.5% — €42M equivalent [1].');
    assert.equal(answerEvent.answerModel, 'openai/gpt-oss-120b');
    assert.equal(answerEvent.answerProvider, 'groq');
    assert.equal(answerEvent.answerMode, null);
    assert.equal(answerEvent.citations[0].excerpt, 'Revenue €42M');
  });
});

describe('parseChatSseEvent', () => {
  it('parses status, answer, and error events and ignores unknown events', () => {
    assert.deepEqual(
      parseChatSseEvent({ event: 'status', data: '{"message":"Retrieving rows"}' }),
      { type: 'status', message: 'Retrieving rows' },
    );

    const answer = parseChatSseEvent({
      event: 'answer',
      data: JSON.stringify({
        answer: 'FY25 margin expanded [1].',
        citations: [
          {
            id: 1,
            kind: 'pdf',
            title: 'Northstar FY25',
            excerpt: 'Operating margin was 18.2%.',
            url: '/docs/northstar-fy25.pdf',
            company: 'Northstar Components',
            year: 'FY25',
            page: 22,
          },
        ],
        tools: [{ name: 'search_filings', query: 'margin', status: 'ok' }, 'lookup_table'],
      }),
    });
    assert.equal(answer.type, 'answer');
    assert.equal(answer.citations[0].id, '1');
    assert.equal(answer.citations[0].url, '/docs/northstar-fy25.pdf#page=22');
    assert.equal(answer.tools.length, 2);
    assert.equal(answer.tools[0].label, 'search_filings');
    assert.equal(answer.tools[1].label, 'lookup_table');

    assert.deepEqual(
      parseChatSseEvent({ event: 'error', data: '{"message":"Rate limited"}' }),
      { type: 'error', message: 'Rate limited', code: 'SERVER_ERROR' },
    );

    assert.deepEqual(parseChatSseEvent({
      event: 'status',
      data: JSON.stringify({ kind: 'provider', phase: 'failed', message: 'Gemini rate limited.' }),
    }), { type: 'status', kind: 'provider', phase: 'failed', message: 'Gemini rate limited.' });
    assert.equal(parseChatSseEvent({ event: 'ping', data: '{}' }), null);
    assert.equal(parseChatSseEvent({ event: 'message', data: '[DONE]' }), null);
  });

  it('reports malformed JSON and missing answer text cleanly', () => {
    const badJson = parseChatSseEvent({ event: 'answer', data: '{"answer":' });
    assert.equal(badJson.type, 'error');
    assert.equal(badJson.code, 'MALFORMED_EVENT');

    const missingAnswer = parseChatSseEvent({ event: 'answer', data: '{"citations":[]}' });
    assert.equal(missingAnswer.type, 'error');
    assert.equal(missingAnswer.code, 'INVALID_ANSWER_PAYLOAD');
    assert.equal(parseChatSseEvent({ event: 'answer', data: '{"answer":"  "}' }).type, 'error');
  });
});

describe('streamChat HTTP errors, incomplete EOF, and abort', () => {
  it('extracts structured HTTP error details cleanly', () => {
    assert.equal(
      extractHttpErrorMessage(
        422,
        'application/json',
        JSON.stringify({
          detail: [{ loc: ['body', 'question'], msg: 'String should have at most 1000 characters' }],
        }),
      ),
      'question: String should have at most 1000 characters',
    );
    assert.equal(
      extractHttpErrorMessage(500, 'application/json', JSON.stringify({ message: 'Index unavailable' })),
      'Index unavailable',
    );
    assert.match(extractHttpErrorMessage(404, 'text/plain', 'not found'), /\/api\/chat/);
  });

  it('throws ChatRequestError on non-OK HTTP responses and HTML SPA fallbacks', async () => {
    await assert.rejects(
      () =>
        streamChat({
          question: 'FY25 revenue?',
          fetchImpl: async () =>
            new Response(JSON.stringify({ detail: 'Backend busy' }), {
              status: 503,
              headers: { 'content-type': 'application/json' },
            }),
        }),
      (error) => error instanceof ChatRequestError && error.status === 503 && error.message === 'Backend busy',
    );

    await assert.rejects(
      () =>
        streamChat({
          question: 'FY25 revenue?',
          fetchImpl: async () =>
            new Response('<!doctype html><html></html>', {
              status: 200,
              headers: { 'content-type': 'text/html' },
            }),
        }),
      (error) => error instanceof ChatRequestError && error.code === 'INVALID_CONTENT_TYPE',
    );
  });

  it('accepts explicit cited source fallback after exhausted model attempts without crediting a model', async () => {
    const statuses = [];
    const answers = [];
    const errors = [];
    const result = await streamChat({
      question: 'How much did courier services cost?',
      fetchImpl: async () => makeSseResponse([
        'event: status\ndata: {"kind":"provider","phase":"failed","message":"OpenRouter unavailable"}\n\n',
        'event: status\ndata: {"kind":"provider","phase":"fallback","message":"All live models unavailable; using local source fallback."}\n\n',
        'event: answer\ndata: {"answer":"Courier costs were 37 dollars [1].","answer_mode":"extractive","answer_provider":"extractive","answer_model":null,"citations":[{"id":1,"title":"Ledger","excerpt":"Courier costs were 37 dollars"}]}\n\n',
      ]),
      onStatus: (message, routing) => statuses.push([message, routing?.phase]),
      onAnswer: (answer) => answers.push(answer),
      onError: (error) => errors.push(error),
    });
    assert.equal(result.outcome, 'answer');
    assert.equal(errors.length, 0);
    assert.equal(answers[0].answerMode, 'extractive');
    assert.equal(answers[0].answerModel, null);
    assert.equal(answers[0].answerProvider, 'extractive');
    assert.equal(answers[0].citations[0].excerpt, 'Courier costs were 37 dollars');
    assert.equal(statuses.at(-1)[1], 'fallback');
    assert.equal(parseChatSseEvent({event:'answer',data:'{"answer":" ","answer_mode":"extractive"}'}).type,'error');
  });

  it('returns at a terminal event even when the HTTP stream never closes', async () => {
    for (const kind of ['answer', 'error']) {
      let cancelled = false;
      const content = kind === 'answer' ? { answer: 'Ready.' } : { message: 'Unavailable.' };
      const body = new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(`event: ${kind}\ndata: ${JSON.stringify(content)}\n\n`));
        },
        cancel() { cancelled = true; return new Promise(() => {}); },
      });
      let timer;
      try {
        const result = await Promise.race([
          streamChat({ question: 'Question', fetchImpl: async () =>
            new Response(body, { headers: { 'content-type': 'text/event-stream' } }) }),
          new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Awaited transport EOF after terminal event')), 500); }),
        ]);
        assert.equal(result.outcome, kind);
        assert.equal(cancelled, true);
      } finally { clearTimeout(timer); }
    }
  });

  it('ignores a terminal event delivered after the user aborts from a status callback', async () => {
    const controller = new AbortController();
    const answers = [];
    const result = await streamChat({
      question: 'Question',
      signal: controller.signal,
      fetchImpl: async () => makeSseResponse([
        'event: status\ndata: {"message":"Thinking"}\n\nevent: answer\ndata: {"answer":"Late answer"}\n\n',
      ]),
      onStatus: () => controller.abort(),
      onAnswer: (answer) => answers.push(answer),
    });
    assert.equal(result.outcome, 'aborted');
    assert.deepEqual(answers, []);
  });

  it('delivers routing attempts in order before a terminal provider failure', async () => {
    const updates = [];
    await streamChat({
      question: 'What were the expenses?',
      fetchImpl: async () => makeSseResponse([
        'event: status\ndata: {"kind":"provider","phase":"trying","message":"Trying Gemini"}\n\n',
        'event: status\ndata: {"kind":"provider","phase":"failed","message":"Gemini rate limited"}\n\n',
        'event: status\ndata: {"kind":"provider","phase":"trying","message":"Trying Groq"}\n\n',
        'event: error\ndata: {"message":"All answer providers unavailable"}\n\n',
      ]),
      onStatus: (message, routing) => updates.push([message, routing?.phase]),
    });
    assert.deepEqual(updates, [
      ['Trying Gemini', 'trying'],
      ['Gemini rate limited', 'failed'],
      ['Trying Groq', 'trying'],
    ]);
  });

  it('keeps exhausted-provider errors terminal and does not accept a late static answer', async () => {
    const errors = [];
    const answers = [];
    const result = await streamChat({
      question: 'What were the expenses?',
      fetchImpl: async () => makeSseResponse([
        'event: error\ndata: {"message":"All answer providers are unavailable. Try again later."}\n\n',
        'event: answer\ndata: {"answer":"static excerpt"}\n\n',
      ]),
      onError: e => errors.push(e.message),
      onAnswer: a => answers.push(a),
    });
    assert.equal(result.outcome, 'error');
    assert.deepEqual(errors, ['All answer providers are unavailable. Try again later.']);
    assert.deepEqual(answers, []);
  });

  it('emits an error if stream closes before answer or error event arrives', async () => {
    const errors = [];
    const result = await streamChat({
      question: 'FY25 revenue?',
      fetchImpl: async () => makeSseResponse(['event: status\ndata: {"message":"Working"}\n\n']),
      onError: (err) => errors.push(err),
    });

    assert.equal(result.outcome, 'error');
    assert.equal(errors.length, 1);
    assert.equal(errors[0].code, 'INCOMPLETE_STREAM');
  });

  it('aborts cleanly mid-stream without emitting errors', async () => {
    const controller = new AbortController();
    const statuses = [];
    const errors = [];
    const encoder = new TextEncoder();

    const stream = new ReadableStream({
      start(streamController) {
        streamController.enqueue(encoder.encode('event: status\ndata: {"message":"Started"}\n\n'));
      },
      cancel() {},
    });

    const promise = streamChat({
      question: 'FY25 margin?',
      signal: controller.signal,
      fetchImpl: async () =>
        new Response(stream, {
          status: 200,
          headers: { 'content-type': 'text/event-stream' },
        }),
      onStatus: (msg) => {
        statuses.push(msg);
        controller.abort();
      },
      onError: (err) => errors.push(err),
    });

    const result = await promise;
    assert.equal(result.outcome, 'aborted');
    assert.deepEqual(statuses, ['Started']);
    assert.equal(errors.length, 0);
  });

  it('sends POST JSON with workspace_id, document_ids, and optional filters', async () => {
    let capturedUrl = '';
    let capturedInit = null;

    const result = await streamChat({
      question: 'FY25 revenue?',
      workspaceId: 'ws-default',
      documentIds: ['doc-1', 'doc-2'],
      company: 'Northstar Components',
      year: '',
      apiBase: 'https://api.example.com/',
      fetchImpl: async (url, init) => {
        capturedUrl = url;
        capturedInit = init;
        return makeSseResponse([
          'event: answer\ndata: {"answer":"$482M","citations":[],"tools":[]}\n\n',
        ]);
      },
      onAnswer: () => {},
    });

    assert.equal(result.outcome, 'answer');
    assert.equal(capturedUrl, 'https://api.example.com/api/chat');
    assert.equal(capturedInit.method, 'POST');
    assert.equal(capturedInit.credentials, 'same-origin');
    assert.equal(capturedInit.headers['Content-Type'], 'application/json');
    assert.equal(capturedInit.headers.Accept, 'text/event-stream');
    assert.deepEqual(JSON.parse(capturedInit.body), {
      question: 'FY25 revenue?',
      workspace_id: 'ws-default',
      document_ids: ['doc-1', 'doc-2'],
      company: 'Northstar Components',
    });
  });

  it('handles pre-aborted signals without invoking fetch', async () => {
    const controller = new AbortController();
    controller.abort();
    let fetchCalled = false;

    const result = await streamChat({
      question: 'FY25 revenue?',
      signal: controller.signal,
      fetchImpl: async () => {
        fetchCalled = true;
        return makeSseResponse([]);
      },
    });

    assert.equal(result.outcome, 'aborted');
    assert.equal(fetchCalled, false);
  });

  it('calls POST /api/sandbox/reset with same-origin credentials', async () => {
    let capturedUrl = '';
    let capturedInit = null;

    const data = await resetSandbox({
      apiBase: '',
      fetchImpl: async (url, init) => {
        capturedUrl = url;
        capturedInit = init;
        return new Response(
          JSON.stringify({ reset: true, workspace_id: 'sb-123' }),
          {
            status: 200,
            headers: { 'content-type': 'application/json' },
          },
        );
      },
    });

    assert.equal(capturedUrl, '/api/sandbox/reset');
    assert.equal(capturedInit.method, 'POST');
    assert.equal(capturedInit.credentials, 'same-origin');
    assert.deepEqual(data, { reset: true, workspace_id: 'sb-123' });
  });
});

describe('citation URL safety and normalization', () => {
  it('allows safe same-origin paths and http/https URLs and appends PDF page fragments', () => {
    assert.deepEqual(sanitizeCitationUrl('/docs/fy25.pdf', 14), {
      url: '/docs/fy25.pdf#page=14',
      rejected: false,
    });
    assert.deepEqual(sanitizeCitationUrl('/docs/fy25.pdf#page=9', 14), {
      url: '/docs/fy25.pdf#page=9',
      rejected: false,
    });
    assert.deepEqual(sanitizeCitationUrl('https://reports.example.com/fy25.pdf', '7'), {
      url: 'https://reports.example.com/fy25.pdf#page=7',
      rejected: false,
    });
    assert.deepEqual(sanitizeCitationUrl('http://localhost:8000/rows?id=3', null), {
      url: 'http://localhost:8000/rows?id=3',
      rejected: false,
    });
    assert.deepEqual(sanitizeCitationUrl(undefined, null), { url: null, rejected: false });
    assert.deepEqual(sanitizeCitationUrl('   ', null), { url: null, rejected: false });
  });

  it('rejects dangerous and ambiguous URL schemes', () => {
    const unsafe = [
      'javascript:alert(1)',
      'JAVASCRIPT:alert(1)',
      'java\tscript:alert(1)',
      'vbscript:msgbox(1)',
      'data:text/html,<script>alert(1)</script>',
      'blob:https://example.com/id',
      'file:///etc/passwd',
      '//evil.example/report.pdf',
      '/\\evil.example/report.pdf',
      'https://user:pass@evil.example/report.pdf',
      '#local-only',
      'relative/no-leading-slash.pdf',
    ];
    for (const candidate of unsafe) {
      assert.deepEqual(sanitizeCitationUrl(candidate, 2), { url: null, rejected: true }, candidate);
    }
  });

  it('keeps citation metadata while withholding unsafe URLs', () => {
    const normalized = normalizeCitation(
      {
        id: 2,
        kind: 'pdf',
        title: 'Northstar FY25',
        excerpt: 'Gross margin rose 140 bps.',
        url: 'javascript:alert(1)',
        page: 11,
      },
      1,
    );
    assert.equal(normalized.id, '2');
    assert.equal(normalized.url, null);
    assert.equal(normalized.urlRejected, true);
    assert.equal(normalized.kindLabel, 'PDF page');
    assert.equal(normalizeCitations([null, 'bad']).length, 0);
    assert.equal(summarizeTool({ name: 'search', query: 'FY25' }, 0).detail, 'FY25');
  });

  it('preserves domain-agnostic document location fields and formats labels', () => {
    const csvCitation = normalizeCitation(
      {
        id: 3,
        kind: 'table',
        title: 'Q3 Sales',
        document_id: 'doc-csv-1',
        filename: 'sales_q3.csv',
        format: '.CSV',
        row_start: 2,
        row_end: 9,
        excerpt: 'North region total: $42,100',
      },
      2,
    );
    assert.equal(csvCitation.document_id, 'doc-csv-1');
    assert.equal(csvCitation.filename, 'sales_q3.csv');
    assert.equal(csvCitation.format, 'csv');
    assert.equal(csvCitation.row_start, 2);
    assert.equal(csvCitation.row_end, 9);
    assert.equal(csvCitation.kindLabel, 'Table');
    assert.equal(formatCitationLocation(csvCitation), 'Rows 2-9');

    const sectionCitation = normalizeCitation(
      {
        id: 4,
        kind: 'calculation',
        document_id: 'doc-md-1',
        filename: 'handbook.md',
        section: 'Leave Policy',
        format: 'md',
        excerpt: '20 PTO days accrued annually.',
      },
      3,
    );
    assert.equal(sectionCitation.kindLabel, 'Calculation');
    assert.equal(formatCitationKind('section', null), 'Document section');
    assert.equal(formatCitationLocation(sectionCitation), 'Section: Leave Policy');
  });
});

describe('omitDuplicateSourceList', () => {
  const citations = [
    { id: '1', title: 'Pricing guide', filename: 'pricing.pdf', page: 1,
      excerpt: 'The price is 180 dollars per seat.' },
    { id: '2', title: 'Terms', filename: 'terms.md', section: 'Minimum seats',
      excerpt: 'Teams require 100 seats.' },
  ];
  const body = 'The price is 180 dollars and the minimum is 100 seats [1, 2].';

  it('hides a duplicate trailing source index while preserving clickable inline references', () => {
    const raw = body + '\n\n**Sources:**\n- [1] Pricing guide (p. 1): "The price is 180 dollars per seat."\n- [2] terms.md, Section: Minimum seats';
    assert.equal(omitDuplicateSourceList(raw, citations), body);
    assert.equal(parseInlineTokens(body, new Set(['1', '2'])).filter(t => t.type === 'citation').length, 2);
  });

  it('retains substantive sections, unreferenced citations, and requested source details', () => {
    for (const raw of [
      body + '\n\n## Sources\n- [1] A new nonduplicated fact is 42 dollars.',
      'The price is 180 dollars [1].\n\nSources:\n- [2] terms.md',
      'The price is 180 dollars.\n\nSources:\n- [1] pricing.pdf',
      body + '\n\n## Sources\n- [1] pricing.pdf\n\n## More details\nImportant caveat.',
      '## Sources\n- [1] pricing.pdf',
    ]) {
      assert.equal(omitDuplicateSourceList(raw, citations), raw);
    }
    const raw = body + '\n\nSources:\n- [1] pricing.pdf';
    assert.equal(omitDuplicateSourceList(raw, citations, 'List the sources'), raw);
  });
});

describe('renderText safe block and inline parsing', () => {
  it('parses headings, paragraphs, unordered bullets, and ordered lists', () => {
    const blocks = parseAnswerBlocks(
      '## Summary\n\nNorthstar FY25 revenue rose.\n- Gross margin: 41.2% [1]\n- Operating margin: 18.0% [2]\n\n1. Higher utilization\n2. Lower resin cost',
    );
    assert.equal(blocks.length, 4);
    assert.deepEqual(blocks[0], { type: 'heading', text: 'Summary' });
    assert.equal(blocks[1].type, 'paragraph');
    assert.equal(blocks[2].type, 'list');
    assert.equal(blocks[2].ordered, false);
    assert.equal(blocks[2].items.length, 2);
    assert.equal(blocks[3].type, 'list');
    assert.equal(blocks[3].ordered, true);
    assert.equal(blocks[3].items.length, 2);
  });

  it('parses GitHub-style Markdown tables and Discrepancy callouts safely', () => {
    const md = [
      '### Calculation inputs',
      '',
      '| Item | Value | Notes |',
      '| :--- | ---: | :---: |',
      '| Base fee | $120 | Monthly |',
      '| Overage | $30 | Per seat |',
      '',
      'Discrepancy: Policy A states 15 days while Policy B states 20 days [1, 2].',
      'Review the updated addendum for precedence.',
    ].join('\n');

    const blocks = parseAnswerBlocks(md);
    assert.equal(blocks.length, 3);
    assert.deepEqual(blocks[0], { type: 'heading', text: 'Calculation inputs' });
    assert.deepEqual(blocks[1], {
      type: 'table',
      headers: ['Item', 'Value', 'Notes'],
      alignments: ['left', 'right', 'center'],
      rows: [
        ['Base fee', '$120', 'Monthly'],
        ['Overage', '$30', 'Per seat'],
      ],
    });
    assert.deepEqual(blocks[2], {
      type: 'callout',
      variant: 'discrepancy',
      lines: [
        'Policy A states 15 days while Policy B states 20 days [1, 2].',
        'Review the updated addendum for precedence.',
      ],
    });
  });

  it('tokenizes known citation markers and leaves unknown markers and HTML as plain text', () => {
    const tokens = parseInlineTokens(
      'Revenue was **$482M [1]** and [2, 99] <img src=x onerror=alert(1)> [FY25].',
      new Set(['1', '2']),
    );
    assert.deepEqual(tokens, [
      { type: 'text', value: 'Revenue was ' },
      {
        type: 'strong',
        tokens: [
          { type: 'text', value: '$482M ' },
          { type: 'citation', id: '1', label: '[1]' },
        ],
      },
      { type: 'text', value: ' and ' },
      { type: 'citation', id: '2', label: '[2]' },
      { type: 'text', value: ' [99] <img src=x onerror=alert(1)> [FY25].' },
    ]);
  });

  it('parses inline code spans alongside bold text and citations', () => {
    const tokens = parseInlineTokens('See `sales_q3.csv` **total** [1].', new Set(['1']));
    assert.deepEqual(tokens, [
      { type: 'text', value: 'See ' },
      { type: 'code', value: 'sales_q3.csv' },
      { type: 'text', value: ' ' },
      { type: 'strong', tokens: [{ type: 'text', value: 'total' }] },
      { type: 'text', value: ' ' },
      { type: 'citation', id: '1', label: '[1]' },
      { type: 'text', value: '.' },
    ]);
  });

  it('handles multiple bold spans and unbalanced asterisks without looping', () => {
    const tokens = parseInlineTokens(
      '**Gross margin:** 41.2% [1] and **Operating:** 18% * 2 **unclosed',
      new Set(['1']),
    );
    assert.equal(tokens[0].type, 'strong');
    assert.equal(tokens[1].type, 'text');
    assert.equal(tokens[2].type, 'citation');
    assert.equal(tokens[3].type, 'text');
    assert.equal(tokens[4].type, 'strong');
    assert.deepEqual(tokens[5], { type: 'text', value: ' 18% * 2 **unclosed' });
  });

  it('splits safe highlight segments without generating HTML', () => {
    assert.deepEqual(
      splitHighlightSegments('Annual leave is 20 PTO days per year.', '20 PTO days'),
      [
        { text: 'Annual leave is ', match: false },
        { text: '20 PTO days', match: true },
        { text: ' per year.', match: false },
      ],
    );
  });
});
