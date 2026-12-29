import { Fragment, useMemo } from 'react';
import { formatCitationLocation } from '../lib/citations.js';
import { isNumericValue } from '../lib/format.js';
import { omitDuplicateSourceList, parseAnswerBlocks, parseInlineTokens } from '../lib/renderText.js';

function renderInline(tokens, citationMap, activeCitationId, onSelectCitation, keyPrefix) {
  return tokens.map((token, index) => {
    const key = `${keyPrefix}-${index}`;
    if (token.type === 'text') {
      return <Fragment key={key}>{token.value}</Fragment>;
    }
    if (token.type === 'code') {
      return (
        <code key={key} className="inline-code">
          {token.value}
        </code>
      );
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
      const locationLabel = citation ? formatCitationLocation(citation) : null;
      const ariaLabel = citation
        ? `Inspect citation ${token.id}: ${citation.title}${locationLabel ? `, ${locationLabel}` : ''}`
        : `Inspect citation ${token.id}`;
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

export function AnswerContent({ text, question, citations, activeCitationId, onSelectCitation }) {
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

  const blocks = useMemo(
    () => parseAnswerBlocks(omitDuplicateSourceList(text, citations, question)),
    [text, citations, question],
  );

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

        if (block.type === 'callout') {
          return (
            <div key={blockKey} className="discrepancy-callout" role="note">
              <div className="discrepancy-label">Discrepancy</div>
              <div className="discrepancy-body">
                {block.lines.map((line, lineIndex) => {
                  const lineKey = `${blockKey}-line-${lineIndex}`;
                  const tokens = parseInlineTokens(line, citationIds);
                  return (
                    <p key={lineKey}>
                      {renderInline(tokens, citationMap, activeCitationId, onSelectCitation, lineKey)}
                    </p>
                  );
                })}
              </div>
            </div>
          );
        }

        if (block.type === 'table') {
          return (
            <div key={blockKey} className="answer-table-wrap">
              <table className="kumo-table answer-table">
                <thead>
                  <tr>
                    {block.headers.map((header, colIndex) => {
                      const align = block.alignments[colIndex] || 'left';
                      const cellKey = `${blockKey}-th-${colIndex}`;
                      const tokens = parseInlineTokens(header, citationIds);
                      return (
                        <th key={cellKey} className={`align-${align}`}>
                          {renderInline(
                            tokens,
                            citationMap,
                            activeCitationId,
                            onSelectCitation,
                            cellKey,
                          )}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, rowIndex) => (
                    <tr key={`${blockKey}-tr-${rowIndex}`}>
                      {row.map((cell, colIndex) => {
                        const cellKey = `${blockKey}-td-${rowIndex}-${colIndex}`;
                        const explicitAlign = block.alignments[colIndex] || 'left';
                        const numeric = isNumericValue(cell);
                        const align =
                          explicitAlign !== 'left' ? explicitAlign : numeric ? 'right' : 'left';
                        const tokens = parseInlineTokens(cell, citationIds);
                        return (
                          <td
                            key={cellKey}
                            className={`align-${align}${numeric ? ' is-numeric' : ''}`}
                          >
                            {renderInline(
                              tokens,
                              citationMap,
                              activeCitationId,
                              onSelectCitation,
                              cellKey,
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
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
