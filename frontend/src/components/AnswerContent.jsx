import { Fragment, useMemo } from 'react';
import { parseAnswerBlocks, parseInlineTokens } from '../lib/renderText.js';

function renderInline(tokens, citationMap, activeCitationId, onSelectCitation, keyPrefix) {
  return tokens.map((token, index) => {
    const key = `${keyPrefix}-${index}`;
    if (token.type === 'text') {
      return <Fragment key={key}>{token.value}</Fragment>;
    }
    if (token.type === 'strong') {
      return (
        <strong key={key}>
          {renderInline(token.tokens, citationMap, activeCitationId, onSelectCitation, key)}
        </strong>
      );
    }
    if (token.type === 'citation') {
      const citation = citationMap.get(token.id);
      const isActive = activeCitationId === token.id;
      const ariaLabel = citation
        ? `Jump to citation ${token.id}: ${citation.title}${citation.page ? `, page ${citation.page}` : ''}`
        : `Jump to citation ${token.id}`;
      return (
        <button
          key={key}
          type="button"
          className={isActive ? 'citation-ref citation-ref-active' : 'citation-ref'}
          aria-label={ariaLabel}
          aria-pressed={isActive}
          onClick={(event) => onSelectCitation(token.id, event.currentTarget)}
        >
          {token.label}
        </button>
      );
    }
    return null;
  });
}

export function AnswerContent({ text, citations, activeCitationId, onSelectCitation }) {
  const { citationIds, citationMap } = useMemo(() => {
    const map = new Map();
    const ids = new Set();
    for (let i = 0; i < citations.length; i += 1) {
      const item = citations[i];
      ids.add(item.id);
      if (!map.has(item.id)) {
        map.set(item.id, item);
      }
    }
    return { citationIds: ids, citationMap: map };
  }, [citations]);

  const blocks = useMemo(() => parseAnswerBlocks(text), [text]);

  if (blocks.length === 0) {
    return null;
  }

  return (
    <div className="answer-content">
      {blocks.map((block, blockIndex) => {
        const blockKey = `block-${blockIndex}`;

        if (block.type === 'heading') {
          const tokens = parseInlineTokens(block.text, citationIds);
          return (
            <h4 key={blockKey} className="answer-heading">
              {renderInline(tokens, citationMap, activeCitationId, onSelectCitation, blockKey)}
            </h4>
          );
        }

        if (block.type === 'list') {
          const ListTag = block.ordered ? 'ol' : 'ul';
          return (
            <ListTag key={blockKey} className="answer-list">
              {block.items.map((item, itemIndex) => {
                const itemKey = `${blockKey}-item-${itemIndex}`;
                const tokens = parseInlineTokens(item, citationIds);
                return (
                  <li key={itemKey}>
                    {renderInline(tokens, citationMap, activeCitationId, onSelectCitation, itemKey)}
                  </li>
                );
              })}
            </ListTag>
          );
        }

        return (
          <p key={blockKey} className="answer-paragraph">
            {block.lines.map((line, lineIndex) => {
              const lineKey = `${blockKey}-line-${lineIndex}`;
              const tokens = parseInlineTokens(line, citationIds);
              return (
                <Fragment key={lineKey}>
                  {lineIndex > 0 ? <br /> : null}
                  {renderInline(tokens, citationMap, activeCitationId, onSelectCitation, lineKey)}
                </Fragment>
              );
            })}
          </p>
        );
      })}
    </div>
  );
}
