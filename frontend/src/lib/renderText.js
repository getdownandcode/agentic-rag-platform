import { formatCitationLocation } from './citations.js';

const BLANK_LINE_RE = /^\s*$/;
const HEADING_RE = /^#{1,4}\s+(.+?)\s*$/;
const UNORDERED_ITEM_RE = /^\s*[-*•]\s+(.+)$/;
const ORDERED_ITEM_RE = /^\s*\d+[.)]\s+(.+)$/;
const CONTINUATION_RE = /^\s{2,}(.+)$/;
const TABLE_SEPARATOR_CELL_RE = /^:?-{2,}:?$/;
const DISCREPANCY_RE = /^(?:>\s*)?(?:\*\*)?discrepancy(?:\s*note)?\s*:(?:\*\*)?\s*(.*)$/i;
const INLINE_TOKEN_PATTERN =
  '`([^`\\n]+?)`|\\*\\*([^*\\n]+?)\\*\\*|\\[(\\d+(?:\\s*[,;]\\s*\\d+)*)\\]|\\[([A-Za-z0-9_-]{1,16})\\]';

function splitTableRow(line) {
  const trimmed = line.trim();
  if (!trimmed.includes('|')) {
    return null;
  }
  let inner = trimmed;
  if (inner.startsWith('|')) {
    inner = inner.slice(1);
  }
  if (inner.endsWith('|') && !inner.endsWith('\\|')) {
    inner = inner.slice(0, -1);
  }
  const cells = [];
  let current = '';
  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i];
    if (ch === '\\' && i + 1 < inner.length && inner[i + 1] === '|') {
      current += '|';
      i += 1;
      continue;
    }
    if (ch === '|') {
      cells.push(current.trim());
      current = '';
      continue;
    }
    current += ch;
  }
  cells.push(current.trim());
  return cells;
}

function parseTableAlignmentRow(line, expectedColumns) {
  const cells = splitTableRow(line);
  if (!cells || cells.length === 0) {
    return null;
  }
  if (expectedColumns && cells.length !== expectedColumns) {
    return null;
  }
  const alignments = [];
  for (let i = 0; i < cells.length; i += 1) {
    const cell = cells[i].replace(/\s+/g, '');
    if (!TABLE_SEPARATOR_CELL_RE.test(cell)) {
      return null;
    }
    if (cell.startsWith(':') && cell.endsWith(':')) {
      alignments.push('center');
    } else if (cell.endsWith(':')) {
      alignments.push('right');
    } else {
      alignments.push('left');
    }
  }
  return alignments;
}

function normalizeRowCells(cells, columnCount) {
  if (cells.length === columnCount) {
    return cells;
  }
  if (cells.length > columnCount) {
    return cells.slice(0, columnCount);
  }
  return [...cells, ...Array(columnCount - cells.length).fill('')];
}

// Only hide an explicitly labeled, trailing bibliography that repeats the structured
// citations. Never remove prose, a substantive section, or the only inline reference.
const SOURCE_HEADING_RE = /^(?:#{1,4}\s+)?(?:\*\*)?(?:sources|citations|references)\s*:?\s*(?:\*\*)?\s*:?$/i;
const SOURCE_ITEM_RE = /^(?:[-*•]\s+)?(?:\[([\w-]{1,16})\]|(\d+)[.)])\s*(.*)$/;

function sourceTextKey(value) {
  return String(value ?? '').toLocaleLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
}

function isRepeatedSourceItem(text, citation) {
  let rest = sourceTextKey(text);
  const metadata = [
    citation.title, citation.filename, citation.excerpt,
    formatCitationLocation(citation),
    citation.page ? `Page ${citation.page}` : '',
    citation.page ? `p. ${citation.page}` : '',
    citation.section,
  ].map(sourceTextKey).filter(Boolean);
  const labels = ['source', 'quote', 'excerpt', 'evidence', 'section'];
  const pieces = [...metadata, ...labels].sort((a, b) => b.length - a.length);
  let matchedMetadata = false;
  while (rest) {
    const piece = pieces.find((item) => rest === item || rest.startsWith(`${item} `));
    if (!piece) return false;
    matchedMetadata ||= metadata.includes(piece);
    rest = rest.slice(piece.length).trimStart();
  }
  return matchedMetadata;
}

export function omitDuplicateSourceList(text, citations, question = '') {
  if (typeof text !== 'string' || !citations?.length ||
      /\b(?:sources?|references?|citations?|bibliograph\w*|quotes?|quote|excerpts?)\b/i.test(question)) {
    return text;
  }
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const heading = lines.findLastIndex((line) => SOURCE_HEADING_RE.test(line.trim()));
  if (heading <= 0) return text;
  const answer = lines.slice(0, heading).join('\n').trimEnd();
  const sourceLines = lines.slice(heading + 1).map((line) => line.trim()).filter(Boolean);
  if (!answer || sourceLines.length === 0) return text;
  const lookup = new Map(citations.map((citation) => [citation.id, citation]));
  const referenced = new Set();
  function collect(tokens) {
    for (const token of tokens) {
      if (token.type === 'citation') referenced.add(token.id);
      if (token.type === 'strong') collect(token.tokens);
    }
  }
  collect(parseInlineTokens(answer, new Set(lookup.keys())));
  const allRepeated = sourceLines.every((line) => {
    const match = line.match(SOURCE_ITEM_RE);
    const id = match?.[1] ?? match?.[2];
    return referenced.has(id) && lookup.has(id) && isRepeatedSourceItem(match[3], lookup.get(id));
  });
  return allRepeated ? answer : text;
}

/**
 * Parse plain answer text into safe structural blocks (paragraphs, headings, lists,
 * GitHub-style Markdown tables, and discrepancy callouts). Does not produce HTML.
 *
 * @param {string} text
 * @returns {Array<
 *   | { type: 'heading', text: string }
 *   | { type: 'paragraph', lines: string[] }
 *   | { type: 'list', ordered: boolean, items: string[] }
 *   | { type: 'table', headers: string[], alignments: Array<'left'|'center'|'right'>, rows: string[][] }
 *   | { type: 'callout', variant: 'discrepancy', lines: string[] }
 * >}
 */
export function parseAnswerBlocks(text) {
  if (typeof text !== 'string' || !text.trim()) {
    return [];
  }

  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const blocks = [];
  let currentParagraph = null;
  let currentList = null;
  let currentCallout = null;

  const flushParagraph = () => {
    if (currentParagraph && currentParagraph.lines.length > 0) {
      blocks.push(currentParagraph);
    }
    currentParagraph = null;
  };

  const flushList = () => {
    if (currentList && currentList.items.length > 0) {
      blocks.push(currentList);
    }
    currentList = null;
  };

  const flushCallout = () => {
    if (currentCallout && currentCallout.lines.length > 0) {
      blocks.push(currentCallout);
    }
    currentCallout = null;
  };

  const flushAll = () => {
    flushParagraph();
    flushList();
    flushCallout();
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];

    if (BLANK_LINE_RE.test(line)) {
      flushAll();
      continue;
    }

    // Check for GitHub-style Markdown table starting at line i.
    if (line.includes('|') && i + 1 < lines.length) {
      const headerCells = splitTableRow(line);
      const alignments = headerCells
        ? parseTableAlignmentRow(lines[i + 1], headerCells.length)
        : null;
      if (headerCells && headerCells.length > 0 && alignments) {
        flushAll();
        const rows = [];
        let rowIdx = i + 2;
        while (rowIdx < lines.length && !BLANK_LINE_RE.test(lines[rowIdx]) && lines[rowIdx].includes('|')) {
          const rowCells = splitTableRow(lines[rowIdx]);
          if (!rowCells || rowCells.length === 0) {
            break;
          }
          rows.push(normalizeRowCells(rowCells, headerCells.length));
          rowIdx += 1;
        }
        blocks.push({
          type: 'table',
          headers: headerCells,
          alignments,
          rows,
        });
        i = rowIdx - 1;
        continue;
      }
    }

    const headingMatch = line.match(HEADING_RE);
    if (headingMatch) {
      flushAll();
      blocks.push({ type: 'heading', text: headingMatch[1] });
      continue;
    }

    const discrepancyMatch = line.trim().match(DISCREPANCY_RE);
    if (discrepancyMatch) {
      flushAll();
      const firstLine = discrepancyMatch[1] ? discrepancyMatch[1].trim() : '';
      currentCallout = {
        type: 'callout',
        variant: 'discrepancy',
        lines: firstLine ? [firstLine] : [],
      };
      continue;
    }

    if (currentCallout) {
      const cleaned = line.trim().replace(/^>\s?/, '');
      if (cleaned) {
        currentCallout.lines.push(cleaned);
        continue;
      }
      flushCallout();
    }

    const unorderedMatch = line.match(UNORDERED_ITEM_RE);
    if (unorderedMatch) {
      flushParagraph();
      flushCallout();
      if (!currentList || currentList.ordered) {
        flushList();
        currentList = { type: 'list', ordered: false, items: [] };
      }
      currentList.items.push(unorderedMatch[1]);
      continue;
    }

    const orderedMatch = line.match(ORDERED_ITEM_RE);
    if (orderedMatch) {
      flushParagraph();
      flushCallout();
      if (!currentList || !currentList.ordered) {
        flushList();
        currentList = { type: 'list', ordered: true, items: [] };
      }
      currentList.items.push(orderedMatch[1]);
      continue;
    }

    if (currentList) {
      const continuationMatch = line.match(CONTINUATION_RE);
      if (continuationMatch && currentList.items.length > 0) {
        const lastIndex = currentList.items.length - 1;
        currentList.items[lastIndex] = `${currentList.items[lastIndex]} ${continuationMatch[1]}`;
        continue;
      }
      flushList();
    }

    if (!currentParagraph) {
      currentParagraph = { type: 'paragraph', lines: [] };
    }
    currentParagraph.lines.push(line);
  }

  flushAll();

  return blocks;
}

/**
 * Parse inline safe tokens: inline `code`, balanced **strong** segments,
 * and clickable [id] citation markers. Unknown citation IDs stay plain text.
 *
 * @param {string} text
 * @param {Set<string>} citationIds
 * @returns {Array<
 *   | { type: 'text', value: string }
 *   | { type: 'code', value: string }
 *   | { type: 'citation', id: string, label: string }
 *   | { type: 'strong', tokens: Array<any> }
 * >}
 */
export function parseInlineTokens(text, citationIds = new Set()) {
  if (typeof text !== 'string' || text.length === 0) {
    return [];
  }

  const tokens = [];
  const pushText = (value) => {
    if (!value) {
      return;
    }
    const prev = tokens[tokens.length - 1];
    if (prev && prev.type === 'text') {
      prev.value += value;
    } else {
      tokens.push({ type: 'text', value });
    }
  };

  let lastIndex = 0;
  const regex = new RegExp(INLINE_TOKEN_PATTERN, 'g');
  let match;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      pushText(text.slice(lastIndex, match.index));
    }

    const [fullMatch, codeContent, strongContent, numericList, alphaId] = match;

    if (codeContent !== undefined) {
      tokens.push({ type: 'code', value: codeContent });
    } else if (strongContent !== undefined) {
      tokens.push({
        type: 'strong',
        tokens: parseInlineTokens(strongContent, citationIds),
      });
    } else if (numericList !== undefined) {
      const ids = numericList.split(/[,;]/).map((part) => part.trim()).filter(Boolean);
      const hasKnown = ids.some((id) => citationIds.has(id));
      if (!hasKnown) {
        pushText(fullMatch);
      } else {
        for (let i = 0; i < ids.length; i += 1) {
          const id = ids[i];
          if (i > 0) {
            pushText(' ');
          }
          if (citationIds.has(id)) {
            tokens.push({ type: 'citation', id, label: `[${id}]` });
          } else {
            pushText(`[${id}]`);
          }
        }
      }
    } else if (alphaId !== undefined && citationIds.has(alphaId)) {
      tokens.push({ type: 'citation', id: alphaId, label: `[${alphaId}]` });
    } else {
      pushText(fullMatch);
    }

    lastIndex = match.index + fullMatch.length;
  }

  if (lastIndex < text.length) {
    pushText(text.slice(lastIndex));
  }

  return tokens;
}

/**
 * Split text into safe segments marking occurrences of a highlighted excerpt
 * (case-insensitive substring match). Never produces HTML.
 *
 * @param {string} text
 * @param {string | null | undefined} needle
 * @returns {Array<{ text: string, match: boolean }>}
 */
export function splitHighlightSegments(text, needle) {
  if (typeof text !== 'string' || !text) {
    return [];
  }
  const cleanNeedle = typeof needle === 'string' ? needle.trim() : '';
  if (!cleanNeedle || cleanNeedle.length < 3) {
    return [{ text, match: false }];
  }

  const lowerText = text.toLowerCase();
  const lowerNeedle = cleanNeedle.toLowerCase();
  const index = lowerText.indexOf(lowerNeedle);
  if (index === -1) {
    // Fall back to a whitespace-normalized probe of the first 60 chars.
    const collapsedNeedle = lowerNeedle.replace(/\s+/g, ' ');
    const probe = collapsedNeedle.slice(0, Math.min(60, collapsedNeedle.length)).trim();
    if (probe.length >= 12) {
      const probeIndex = lowerText.indexOf(probe);
      if (probeIndex !== -1) {
        const end = Math.min(text.length, probeIndex + probe.length);
        const parts = [];
        if (probeIndex > 0) parts.push({ text: text.slice(0, probeIndex), match: false });
        parts.push({ text: text.slice(probeIndex, end), match: true });
        if (end < text.length) parts.push({ text: text.slice(end), match: false });
        return parts;
      }
    }
    return [{ text, match: false }];
  }

  const parts = [];
  if (index > 0) {
    parts.push({ text: text.slice(0, index), match: false });
  }
  const end = index + cleanNeedle.length;
  parts.push({ text: text.slice(index, end), match: true });
  if (end < text.length) {
    parts.push({ text: text.slice(end), match: false });
  }
  return parts;
}
