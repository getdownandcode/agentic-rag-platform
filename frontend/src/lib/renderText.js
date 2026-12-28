const BLANK_LINE_RE = /^\s*$/;
const HEADING_RE = /^#{1,4}\s+(.+?)\s*$/;
const UNORDERED_ITEM_RE = /^\s*[-*•]\s+(.+)$/;
const ORDERED_ITEM_RE = /^\s*\d+[.)]\s+(.+)$/;
const CONTINUATION_RE = /^\s{2,}(.+)$/;
const INLINE_TOKEN_PATTERN =
  '\\*\\*([^*\\n]+?)\\*\\*|\\[(\\d+(?:\\s*[,;]\\s*\\d+)*)\\]|\\[([A-Za-z0-9_-]{1,16})\\]';

/**
 * Parse plain answer text into safe structural blocks (paragraphs, headings, lists).
 * Does not produce HTML.
 *
 * @param {string} text
 * @returns {Array<
 *   | { type: 'heading', text: string }
 *   | { type: 'paragraph', lines: string[] }
 *   | { type: 'list', ordered: boolean, items: string[] }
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

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];

    if (BLANK_LINE_RE.test(line)) {
      flushParagraph();
      flushList();
      continue;
    }

    const headingMatch = line.match(HEADING_RE);
    if (headingMatch) {
      flushParagraph();
      flushList();
      blocks.push({ type: 'heading', text: headingMatch[1] });
      continue;
    }

    const unorderedMatch = line.match(UNORDERED_ITEM_RE);
    if (unorderedMatch) {
      flushParagraph();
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

  flushParagraph();
  flushList();

  return blocks;
}

/**
 * Parse inline safe tokens: balanced **strong** segments and clickable [id] citation markers.
 * Unknown citation IDs stay plain text.
 *
 * @param {string} text
 * @param {Set<string>} citationIds
 * @returns {Array<
 *   | { type: 'text', value: string }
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
  // Fresh RegExp instance per call keeps recursive **strong** parsing re-entrant.
  const regex = new RegExp(INLINE_TOKEN_PATTERN, 'g');
  let match;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      pushText(text.slice(lastIndex, match.index));
    }

    const [fullMatch, strongContent, numericList, alphaId] = match;

    if (strongContent !== undefined) {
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
