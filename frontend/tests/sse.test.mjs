import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  normalizeCitation,
  normalizeCitations,
  sanitizeCitationUrl,
  summarizeTool,
} from '../src/lib/citations.js';
import { parseAnswerBlocks, parseInlineTokens } from '../src/lib/renderText.js';
import {
  ChatRequestError,
  buildChatPayload,
  createSseParser,
  extractHttpErrorMessage,
  parseChatSseEvent,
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

  it('rejects empty questions and inputs over 1000 characters', () => {
    assert.throws(() => buildChatPayload({ question: '   ' }), /Enter a question/);
    assert.throws(() => buildChatPayload({ question: 'a'.repeat(1001) }), /1000/);
    assert.equal(buildChatPayload({ question: 'a'.repeat(1000) }).question.length, 1000);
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
      'data: {"answer":"Revenue rose 9.5% — €42M equivalent [1].","citations":[{"id":1,"kind":"row","title":"Summary","excerpt":"Revenue €42M"}],"tools":[]}\n\n';
    const bytes = encoder.encode(raw);

    // Slice into 5-byte chunks so multi-byte em-dash, ellipsis, and euro sign split mid-codepoint.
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
  });
});

describe('streamChat HTTP errors, incomplete EOF, and abort', () => {
  it('extracts structured HTTP error details cleanly', () => {
    assert.equal(
      extractHttpErrorMessage(422, 'application/json', JSON.stringify({
        detail: [{ loc: ['body', 'question'], msg: 'String should have at most 1000 characters' }],
      })),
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

  it('emits an error if stream closes before answer or error event arrives', async () => {
    const errors = [];
    const result = await streamChat({
      question: 'FY25 revenue?',
      fetchImpl: async () =>
        makeSseResponse(['event: status\ndata: {"message":"Working"}\n\n']),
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
      cancel() {
        // Stream cancelled cleanly on abort.
      },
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

  it('sends POST JSON with optional filters omitted when blank and respects apiBase', async () => {
    let capturedUrl = '';
    let capturedInit = null;

    const result = await streamChat({
      question: 'FY25 revenue?',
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
    assert.equal(capturedInit.headers['Content-Type'], 'application/json');
    assert.equal(capturedInit.headers.Accept, 'text/event-stream');
    assert.deepEqual(JSON.parse(capturedInit.body), {
      question: 'FY25 revenue?',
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

  it('handles multiple bold spans and unbalanced asterisks without looping', () => {
    const tokens = parseInlineTokens('**Gross margin:** 41.2% [1] and **Operating:** 18% * 2 **unclosed', new Set(['1']));
    assert.equal(tokens[0].type, 'strong');
    assert.equal(tokens[1].type, 'text');
    assert.equal(tokens[2].type, 'citation');
    assert.equal(tokens[3].type, 'text');
    assert.equal(tokens[4].type, 'strong');
    assert.deepEqual(tokens[5], { type: 'text', value: ' 18% * 2 **unclosed' });
  });
});
