import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { buildPromptSuggestions } from '../src/lib/constants.js';
import {
  DEFAULT_LIBRARY_WIDTH,
  DEFAULT_VIEWER_WIDTH,
  MAX_LIBRARY_WIDTH,
  MAX_VIEWER_WIDTH,
  MIN_LIBRARY_WIDTH,
  MIN_VIEWER_WIDTH,
  clampPaneWidth,
  filterSupportedUploadFiles,
  formatProviderBadge,
  formatProviderRouting,
  canAskWorkspace,
  updateWorkspaceDraft,
  workspaceDraft,
  formatTimeRemaining,
  getNextOptionIndex,
  hasSampleCollection,
  readStoredBoolean,
  readStoredWidth,
  writeStoredValue,
} from '../src/lib/layout.js';

function createMemoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => {
      map.set(key, String(value));
    },
  };
}

describe('clampPaneWidth', () => {
  it('clamps numeric and string values within bounds and rounds decimals', () => {
    assert.equal(clampPaneWidth(180, MIN_LIBRARY_WIDTH, MAX_LIBRARY_WIDTH, DEFAULT_LIBRARY_WIDTH), 260);
    assert.equal(clampPaneWidth(590, MIN_LIBRARY_WIDTH, MAX_LIBRARY_WIDTH, DEFAULT_LIBRARY_WIDTH), 480);
    assert.equal(clampPaneWidth('345.6', MIN_LIBRARY_WIDTH, MAX_LIBRARY_WIDTH, DEFAULT_LIBRARY_WIDTH), 346);
    assert.equal(clampPaneWidth(100, MIN_VIEWER_WIDTH, MAX_VIEWER_WIDTH, DEFAULT_VIEWER_WIDTH), 300);
    assert.equal(clampPaneWidth(900, MIN_VIEWER_WIDTH, MAX_VIEWER_WIDTH, DEFAULT_VIEWER_WIDTH), 640);
  });

  it('falls back when value is missing or non-finite', () => {
    assert.equal(clampPaneWidth(null, 260, 480, 320), 320);
    assert.equal(clampPaneWidth('', 260, 480, 320), 320);
    assert.equal(clampPaneWidth('abc', 260, 480, 320), 320);
    assert.equal(clampPaneWidth(Number.NaN, 300, 640, 420), 420);
    assert.equal(clampPaneWidth(Number.POSITIVE_INFINITY, 300, 640, 420), 420);
  });
});

describe('storage helpers', () => {
  it('reads and writes booleans and clamped widths safely', () => {
    const storage = createMemoryStorage({ open: 'true', width: '999', invalid: 'nope' });
    assert.equal(readStoredBoolean(storage, 'open', false), true);
    assert.equal(readStoredBoolean(storage, 'missing', false), false);
    assert.equal(readStoredWidth(storage, 'width', 300, 640, 420), 640);
    assert.equal(readStoredWidth(storage, 'invalid', 300, 640, 420), 420);
    assert.equal(readStoredWidth(storage, 'missing', 260, 480, 320), 320);

    writeStoredValue(storage, 'open', false);
    assert.equal(readStoredBoolean(storage, 'open', true), false);
  });

  it('handles null or throwing storage gracefully', () => {
    const throwingStorage = {
      getItem() {
        throw new Error('blocked');
      },
      setItem() {
        throw new Error('blocked');
      },
    };
    assert.equal(readStoredBoolean(null, 'k', true), true);
    assert.equal(readStoredBoolean(throwingStorage, 'k', false), false);
    assert.equal(readStoredWidth(throwingStorage, 'k', 260, 480, 320), 320);
    assert.doesNotThrow(() => writeStoredValue(throwingStorage, 'k', 300));
  });
});

describe('getNextOptionIndex', () => {
  it('cycles through listbox options with ArrowDown, ArrowUp, Home, and End', () => {
    assert.equal(getNextOptionIndex(0, 'ArrowDown', 3), 1);
    assert.equal(getNextOptionIndex(2, 'ArrowDown', 3), 0);
    assert.equal(getNextOptionIndex(0, 'ArrowUp', 3), 2);
    assert.equal(getNextOptionIndex(1, 'ArrowUp', 3), 0);
    assert.equal(getNextOptionIndex(2, 'Home', 3), 0);
    assert.equal(getNextOptionIndex(0, 'End', 3), 2);
    assert.equal(getNextOptionIndex(0, 'ArrowDown', 0), -1);
  });
});

describe('formatProviderBadge', () => {
  it('formats provider and model names cleanly without demo labels', () => {
    assert.deepEqual(
      formatProviderBadge({ provider: 'groq', model: 'openai/gpt-oss-120b' }),
      {
        providerLabel: 'Groq',
        modelLabel: 'openai/gpt-oss-120b',
        fullLabel: 'Groq · openai/gpt-oss-120b',
      },
    );
    assert.deepEqual(
      formatProviderBadge({ provider: 'gemini', model: 'gemini-3.5-flash-lite' }),
      {
        providerLabel: 'Gemini',
        modelLabel: 'gemini-3.5-flash-lite',
        fullLabel: 'Gemini · gemini-3.5-flash-lite',
      },
    );
    assert.deepEqual(formatProviderBadge({ provider: 'extractive' }), {
      providerLabel: 'Source excerpts',
      modelLabel: null,
      fullLabel: 'Source excerpts',
    });
    assert.deepEqual(formatProviderBadge({}), {
      providerLabel: 'Not configured',
      modelLabel: null,
      fullLabel: 'Not configured',
    });
  });
});

describe('workspace draft isolation and chat readiness', () => {
  it('keeps unfinished text in its own workspace and clears only the requested draft', () => {
    let drafts = updateWorkspaceDraft({}, 'sandbox', 'Private draft');
    assert.equal(workspaceDraft(drafts, 'sample'), '');
    drafts = updateWorkspaceDraft(drafts, 'sample', 'Public draft');
    assert.equal(workspaceDraft(drafts, 'sandbox'), 'Private draft');
    drafts = updateWorkspaceDraft(drafts, 'sandbox', '');
    assert.equal(workspaceDraft(drafts, 'sandbox'), '');
    assert.equal(workspaceDraft(drafts, 'sample'), 'Public draft');
    assert.equal(workspaceDraft({}, 'constructor'), '');
  });

  it('cannot ask while loading, resetting, empty, or showing stale workspace inventory', () => {
    const state = { workspaceId: 'sample', inventoryWorkspaceId: 'sample', readyCount: 2, loading: false, resetting: false };
    assert.equal(canAskWorkspace(state), true);
    for (const override of [
      { workspaceId: '' }, { inventoryWorkspaceId: 'sandbox' }, { readyCount: 0 },
      { loading: true }, { resetting: true },
    ]) assert.equal(canAskWorkspace({ ...state, ...override }), false);
  });
});

describe('formatProviderRouting', () => {
  it('labels automatic routing, orders configured failovers, and separates actual answer provenance', () => {
    const route = formatProviderRouting({
      provider_mode: 'auto', provider: 'gemini', model: 'gemini-flash',
      fallback_providers: ['groq', 'openrouter'],
    });
    assert.equal(route.modeLabel, 'Auto');
    assert.equal(route.primarySummary, 'Gemini first · gemini-flash');
    assert.deepEqual(route.routeLabels, ['Gemini · gemini-flash', 'Groq', 'OpenRouter']);
    assert.match(route.description, /Gemini.*→ Groq → OpenRouter/);
    assert.deepEqual(formatProviderRouting({ provider_mode: 'auto', provider: 'unconfigured' }).routeLabels, []);
    assert.deepEqual(formatProviderRouting({
      provider_mode: 'auto', provider: 'gemini', model: 'gemini-flash',
      provider_profiles: [
        { provider: 'gemini', slot: 1 }, { provider: 'gemini', slot: 2 },
        { provider: 'groq', slot: 1 }, { provider: 'openrouter', slot: null },
      ],
    }).routeLabels, ['Gemini · slot 1 · gemini-flash', 'Gemini · slot 2', 'Groq · slot 1', 'OpenRouter']);
  });
});

describe('filterSupportedUploadFiles', () => {
  it('keeps supported document extensions including .markdown and counts skipped files', () => {
    const input = [
      { name: 'report.PDF' },
      { name: 'notes.md' },
      { name: 'readme.markdown' },
      { name: 'sheet.csv' },
      { name: 'memo.docx' },
      { name: 'log.txt' },
      { name: '.DS_Store' },
      { name: 'photo.png' },
      { name: 'archive.zip' },
    ];
    const result = filterSupportedUploadFiles(input, ['.pdf', '.docx', '.txt', '.md', '.csv']);
    assert.equal(result.supported.length, 6);
    assert.equal(result.skippedCount, 3);
    assert.deepEqual(
      result.supported.map((f) => f.name),
      ['report.PDF', 'notes.md', 'readme.markdown', 'sheet.csv', 'memo.docx', 'log.txt'],
    );
  });
});

describe('hasSampleCollection', () => {
  it('returns true when the workspace is marked is_sample or contains HarborDesk metadata', () => {
    assert.equal(hasSampleCollection({ id: 'sample', is_sample: true }, []), true);
    assert.equal(hasSampleCollection({ id: 'legacy-sample', is_sample: true }, []), false);
    assert.equal(
      hasSampleCollection({ id: '2', is_sample: false }, [
        { id: 'd1', metadata: { sample_collection: 'harbordesk' } },
      ]),
      true,
    );
    assert.equal(
      hasSampleCollection({ id: '3', is_sample: false }, [{ id: 'd2', metadata: {} }]),
      false,
    );
    assert.equal(hasSampleCollection(null, []), false);
  });
});

describe('buildPromptSuggestions', () => {
  it('offers cross-document sample questions only when both files are in scope and ready', () => {
    const pricing = { filename: 'harbordesk-pricing-sla-2026.pdf', status: 'ready' };
    const addendum = { filename: 'harbordesk-enterprise-addendum.docx', status: 'ready' };

    assert.deepEqual(buildPromptSuggestions([pricing, addendum]).map(({ id }) => id), [
      'harbordesk-enterprise-pricing',
      'harbordesk-cancellation',
    ]);
    assert.deepEqual(buildPromptSuggestions([pricing, { ...addendum, status: 'queued' }]).map(({ id }) => id), [
      'harbordesk-enterprise-pricing',
    ]);
    assert.deepEqual(buildPromptSuggestions([pricing]).map(({ id }) => id), ['harbordesk-enterprise-pricing']);
    assert.equal(buildPromptSuggestions([{ filename: 'team-policy.md', status: 'ready' }])[0].id, 'summarize-primary');
  });
});

describe('formatTimeRemaining', () => {
  it('formats remaining minutes, under one minute, expired, and invalid values', () => {
    const baseMs = Date.parse('2026-12-29T21:00:00.000Z');
    assert.equal(formatTimeRemaining('2026-12-29T21:14:30.000Z', baseMs), '14m left');
    assert.equal(formatTimeRemaining('2026-12-29T21:01:00.000Z', baseMs), '1m left');
    assert.equal(formatTimeRemaining('2026-12-29T21:00:59.000Z', baseMs), '<1m left');
    assert.equal(formatTimeRemaining('2026-12-29T21:00:00.000Z', baseMs), 'Expired');
    assert.equal(formatTimeRemaining('2026-12-29T20:55:00.000Z', baseMs), 'Expired');
    assert.equal(formatTimeRemaining('', baseMs), '');
    assert.equal(formatTimeRemaining('not-a-date', baseMs), '');
    assert.equal(formatTimeRemaining(null, baseMs), '');
  });
});
