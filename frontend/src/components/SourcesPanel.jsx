import { Fragment, useEffect, useMemo, useRef, useState } from 'react';
import { getDocumentPreview } from '../lib/api.js';
import { formatCitationLocation } from '../lib/citations.js';
import { getFormatBadgeLabel, normalizeFormat } from '../lib/constants.js';
import { isNumericValue } from '../lib/format.js';
import {
  DEFAULT_VIEWER_WIDTH,
  MAX_VIEWER_WIDTH,
  MIN_VIEWER_WIDTH,
} from '../lib/layout.js';
import { splitHighlightSegments } from '../lib/renderText.js';
import { ResizeHandle } from './ResizeHandle.jsx';

function HighlightedText({ text, highlight }) {
  const parts = useMemo(() => splitHighlightSegments(text, highlight), [text, highlight]);
  return (
    <>
      {parts.map((part, index) =>
        part.match ? (
          <mark key={index} className="preview-mark">
            {part.text}
          </mark>
        ) : (
          <Fragment key={index}>{part.text}</Fragment>
        ),
      )}
    </>
  );
}

function PreviewTable({ table, rowStart, rowEnd, firstCitedRef }) {
  const headers = Array.isArray(table?.headers)
    ? table.headers
    : Array.isArray(table?.columns)
      ? table.columns
      : [];
  const rows = Array.isArray(table?.rows) ? table.rows : [];
  if (headers.length === 0 && rows.length === 0) {
    return null;
  }

  const startNum = typeof rowStart === 'number' ? rowStart : null;
  const endNum = typeof rowEnd === 'number' ? rowEnd : startNum;

  const rowNumbers = rows.map((rowEntry, idx) => {
    const isObj = rowEntry && typeof rowEntry === 'object' && !Array.isArray(rowEntry);
    return isObj && typeof rowEntry.row_number === 'number'
      ? rowEntry.row_number
      : isObj && typeof rowEntry.row === 'number'
        ? rowEntry.row
        : Array.isArray(table?.row_numbers) && typeof table.row_numbers[idx] === 'number'
          ? table.row_numbers[idx]
          : idx + 1;
  });

  const firstCitedIndex =
    startNum !== null
      ? rowNumbers.findIndex((rowNum) => rowNum >= startNum && rowNum <= (endNum ?? startNum))
      : -1;

  return (
    <div className="preview-table-wrap">
      <table className="kumo-table preview-table">
        <thead>
          <tr>
            <th className="row-num-col">Row</th>
            {headers.map((header, idx) => (
              <th key={idx}>{String(header ?? '')}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((rowEntry, idx) => {
            const isObj = rowEntry && typeof rowEntry === 'object' && !Array.isArray(rowEntry);
            const rowNumber = rowNumbers[idx];
            const cells = Array.isArray(rowEntry)
              ? rowEntry
              : isObj && Array.isArray(rowEntry.cells)
                ? rowEntry.cells
                : isObj && Array.isArray(rowEntry.values)
                  ? rowEntry.values
                  : headers.map((h) => (isObj ? rowEntry[h] : ''));
            const isCited =
              startNum !== null &&
              rowNumber >= startNum &&
              rowNumber <= (endNum ?? startNum);

            return (
              <tr
                key={idx}
                ref={idx === firstCitedIndex ? firstCitedRef : undefined}
                className={isCited ? 'preview-row-cited' : undefined}
              >
                <td className="row-num-col is-numeric">{rowNumber}</td>
                {cells.map((cell, cellIdx) => {
                  const text = cell === null || cell === undefined ? '' : String(cell);
                  const numeric = isNumericValue(text);
                  return (
                    <td
                      key={cellIdx}
                      className={numeric ? 'is-numeric align-right' : undefined}
                    >
                      {text}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function LocationPreview({ workspaceId, citation, onUnauthorized }) {
  const [state, setState] = useState({ key: '', status: 'idle', data: null, error: '' });
  const [retryToken, setRetryToken] = useState(0);
  const cacheRef = useRef(new Map());
  const firstCitedRef = useRef(null);

  const cacheKey = useMemo(() => {
    if (!workspaceId || !citation?.document_id) {
      return '';
    }
    return JSON.stringify([
      workspaceId,
      citation.document_id,
      citation.page ?? null,
      citation.section ?? null,
      citation.row_start ?? null,
      citation.row_end ?? null,
      citation.excerpt ? citation.excerpt.slice(0, 300) : '',
    ]);
  }, [workspaceId, citation]);
  // Never paint a previous citation's preview under a new citation's filename.
  const view = state.key === cacheKey ? state : { status: 'loading', data: null, error: '' };

  useEffect(() => {
    if (!cacheKey || !citation?.document_id) {
      setState({ key: cacheKey, status: 'idle', data: null, error: '' });
      return undefined;
    }

    const cached = cacheRef.current.get(cacheKey);
    if (cached) {
      setState({ key: cacheKey, status: 'ready', data: cached, error: '' });
      return undefined;
    }

    const controller = new AbortController();
    setState({ key: cacheKey, status: 'loading', data: null, error: '' });

    getDocumentPreview(
      workspaceId,
      citation.document_id,
      {
        page: citation.page ?? undefined,
        section: citation.section ?? undefined,
        row: citation.row_start ?? undefined,
        row_end: citation.row_end ?? undefined,
        excerpt: citation.excerpt ?? undefined,
      },
      { signal: controller.signal },
    )
      .then((data) => {
        if (controller.signal.aborted) {
          return;
        }
        cacheRef.current.set(cacheKey, data);
        setState({ key: cacheKey, status: 'ready', data, error: '' });
      })
      .catch((error) => {
        if (controller.signal.aborted) {
          return;
        }
        if (error?.status === 401) {
          onUnauthorized?.();
          return;
        }
        setState({
          key: cacheKey,
          status: 'error',
          data: null,
          error: error?.message || 'Unable to load location preview.',
        });
      });

    return () => controller.abort();
  }, [cacheKey, workspaceId, citation, retryToken, onUnauthorized]);

  useEffect(() => {
    if (view.status !== 'ready' || !view.data) {
      return;
    }
    const target = firstCitedRef.current;
    if (!target || typeof target.scrollIntoView !== 'function') {
      return;
    }
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    target.scrollIntoView({
      block: 'center',
      behavior: prefersReduced ? 'auto' : 'smooth',
    });
  }, [view.status, view.data, cacheKey]);

  if (!citation?.document_id) {
    return null;
  }

  const preview = view.data;
  const format = normalizeFormat(preview?.format ?? citation.format, citation.filename || citation.title);
  const formatBadge = getFormatBadgeLabel(format, citation.filename || citation.title);
  const resolvedRowStart = preview?.row_start ?? citation.row_start;
  const resolvedRowEnd = preview?.row_end ?? citation.row_end;
  const hasRowRange =
    typeof resolvedRowStart === 'number' &&
    typeof resolvedRowEnd === 'number' &&
    resolvedRowEnd > resolvedRowStart;
  const locationLabel = hasRowRange
    ? `Rows ${resolvedRowStart}–${resolvedRowEnd}`
    : preview?.location_label || formatCitationLocation(citation);
  const highlight = preview?.highlight_excerpt || citation.excerpt;
  const contentUrl = preview?.content_url || citation.url;
  const pageNum = preview?.page ?? citation.page;
  const openLabel =
    format === 'pdf' && pageNum ? `Open PDF (p. ${pageNum})` : 'Open file';
  const blocks = Array.isArray(preview?.blocks) ? preview.blocks : [];
  const firstHighlightedBlockIndex = blocks.findIndex(
    (block) => block && typeof block === 'object' && Boolean(block.highlighted),
  );

  return (
    <section className="location-preview" aria-label="Source location preview">
      <div className="preview-header">
        <div className="preview-heading-row">
          <span className="preview-label">Location Preview</span>
          <span className="format-badge">{formatBadge}</span>
        </div>
        <div className="preview-subrow">
          <span className="preview-filename" title={preview?.document?.filename || citation.filename || citation.title}>
            {preview?.document?.filename || citation.filename || citation.title}
          </span>
          {locationLabel ? <span className="location-chip">{locationLabel}</span> : null}
        </div>
      </div>

      {view.status === 'loading' ? (
        <div className="preview-state">
          <span className="status-spinner" aria-hidden="true" />
          <span>Loading source preview…</span>
        </div>
      ) : view.status === 'error' ? (
        <div className="preview-state preview-state-error" role="alert">
          <p>{view.error}</p>
          <button type="button" className="kumo-btn kumo-btn-secondary kumo-btn-sm"
            onClick={() => setRetryToken((token) => token + 1)}>Retry source preview</button>
        </div>
      ) : preview ? (
        <div className="preview-body">
          {preview.table ? (
            <PreviewTable
              table={preview.table}
              rowStart={resolvedRowStart}
              rowEnd={resolvedRowEnd}
              firstCitedRef={firstCitedRef}
            />
          ) : blocks.length > 0 ? (
            <div className="preview-blocks">
              {blocks.map((block, index) => {
                const isObj = block && typeof block === 'object';
                const text = typeof block === 'string' ? block : block?.text ?? '';
                const heading = isObj ? block.heading || block.section : null;
                const lineRange =
                  isObj && block.line_start
                    ? block.line_end && block.line_end !== block.line_start
                      ? `Lines ${block.line_start}-${block.line_end}`
                      : `Line ${block.line_start}`
                    : null;
                if (!text && !heading) return null;
                const isCited = Boolean(isObj && block.highlighted);
                return (
                  <div
                    key={index}
                    ref={index === firstHighlightedBlockIndex ? firstCitedRef : undefined}
                    className={
                      isCited
                        ? 'preview-block preview-block-highlighted preview-block-cited'
                        : 'preview-block'
                    }
                  >
                    {heading || lineRange ? (
                      <div className="preview-block-meta">
                        {heading ? <span className="preview-block-heading">{heading}</span> : null}
                        {lineRange ? <span className="preview-line-range">{lineRange}</span> : null}
                      </div>
                    ) : null}
                    {text ? (
                      <p className="preview-block-text">
                        <HighlightedText text={text} highlight={highlight} />
                      </p>
                    ) : null}
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="preview-empty">No preview snippet available for this location.</p>
          )}

          {contentUrl ? (
            <div className="preview-footer">
              <a
                href={contentUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="citation-link"
              >
                {openLabel}
                <span className="sr-only"> (opens in new tab)</span>
              </a>
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

function SourcesBody({
  workspaceId,
  turn,
  turnNumber,
  activeCitationId,
  focusRequestToken,
  onSelectCitationCard,
  onJumpBack,
  onClose,
  onUnauthorized,
  closeButtonRef,
  showCloseButton,
  canJumpBack,
}) {
  const cardRefs = useRef(new Map());

  useEffect(() => {
    if (!activeCitationId || !focusRequestToken) {
      return;
    }
    const target = cardRefs.current.get(activeCitationId);
    if (!target) {
      return;
    }
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    target.scrollIntoView({
      block: 'nearest',
      behavior: prefersReduced ? 'auto' : 'smooth',
    });
    target.focus({ preventScroll: true });
  }, [activeCitationId, focusRequestToken, turn?.id]);

  const activeCitation = useMemo(() => {
    if (!turn || !activeCitationId) {
      return null;
    }
    return turn.citations.find((item) => item.id === activeCitationId) ?? null;
  }, [turn, activeCitationId]);

  let subtitle = 'Select an answer to inspect citations';
  if (turn) {
    const count = turn.citations.length;
    subtitle = `Question ${turnNumber} (${count} ${count === 1 ? 'source' : 'sources'})`;
  }

  return (
    <>
      <div className="rail-header">
        <div className="sources-heading-group">
          <h2 id="sources-panel-title" className="rail-title">
            Citation Viewer
          </h2>
          <p className="sources-subtitle">{subtitle}</p>
        </div>

        <div className="sources-header-actions">
          {canJumpBack ? (
            <button type="button" className="kumo-btn kumo-btn-ghost kumo-btn-sm" onClick={onJumpBack}>
              Back
            </button>
          ) : null}
          {showCloseButton ? (
            <button
              ref={closeButtonRef}
              type="button"
              className="kumo-btn kumo-btn-ghost kumo-btn-sm rail-close-btn"
              aria-label="Close citation viewer"
              onClick={onClose}
            >
              Close
            </button>
          ) : null}
        </div>
      </div>

      <div className="sources-body">
        {!turn ? (
          <p className="sources-empty">
            Numbered citations for the active answer appear here. Click any inline citation to
            inspect its excerpt and source location preview.
          </p>
        ) : turn.status === 'streaming' && turn.citations.length === 0 ? (
          <p className="sources-empty">Waiting for cited sources…</p>
        ) : turn.citations.length === 0 ? (
          <p className="sources-empty">
            No sources were cited for this answer. Verify that the relevant documents are uploaded
            and ready in this workspace.
          </p>
        ) : (
          <>
            {activeCitation && activeCitation.document_id ? (
              <LocationPreview
                workspaceId={workspaceId}
                citation={activeCitation}
                onUnauthorized={onUnauthorized}
              />
            ) : null}

            <ol className="citation-list">
              {turn.citations.map((citation) => {
                const isActive = activeCitationId === citation.id;
                const locationLabel = formatCitationLocation(citation);
                const formatBadge =
                  citation.format || citation.filename
                    ? getFormatBadgeLabel(citation.format, citation.filename || citation.title)
                    : null;
                const linkLabel = citation.page
                  ? `Open ${citation.kindLabel === 'PDF page' ? 'PDF' : 'source'} (p. ${citation.page})`
                  : 'Open source';

                return (
                  <li key={`${turn.id}-${citation.id}`}>
                    <article
                      className={
                        isActive ? 'citation-card citation-card-active' : 'citation-card'
                      }
                      aria-labelledby={`citation-title-${turn.id}-${citation.id}`}
                      onClick={() => onSelectCitationCard(citation.id)}
                    >
                      <div className="citation-top">
                        <span className="citation-number">[{citation.id}]</span>
                        <span className="citation-kind">{citation.kindLabel}</span>
                        {formatBadge ? <span className="format-badge">{formatBadge}</span> : null}
                        {locationLabel ? <span className="location-chip">{locationLabel}</span> : null}
                      </div>

                      <h3
                        id={`citation-title-${turn.id}-${citation.id}`}
                        className="citation-title"
                      >
                        <button
                          ref={(node) => {
                            if (node) cardRefs.current.set(citation.id, node);
                            else cardRefs.current.delete(citation.id);
                          }}
                          type="button"
                          className="citation-card-select"
                          aria-pressed={isActive}
                          aria-label={`Preview citation ${citation.id}: ${citation.filename || citation.title}`}
                          onClick={(event) => {
                            event.stopPropagation();
                            onSelectCitationCard(citation.id);
                          }}
                        >
                          {citation.filename || citation.title}
                        </button>
                      </h3>

                      {citation.company || citation.year ? (
                        <p className="citation-meta">
                          {citation.company ? (
                            <span translate="no">{citation.company}</span>
                          ) : null}
                          {citation.year ? <span translate="no">{citation.year}</span> : null}
                        </p>
                      ) : null}

                      {citation.excerpt ? (
                        <blockquote className="citation-excerpt">{citation.excerpt}</blockquote>
                      ) : (
                        <p className="citation-excerpt-empty">No excerpt provided.</p>
                      )}

                      {citation.url ? (
                        <div className="citation-link-row">
                          <a
                            href={citation.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="citation-link"
                            onClick={(event) => event.stopPropagation()}
                          >
                            {linkLabel}
                            <span className="sr-only"> (opens in new tab)</span>
                          </a>
                        </div>
                      ) : citation.urlRejected ? (
                        <p className="citation-link-warning">
                          Link withheld because the source URL uses an unsupported scheme or format.
                        </p>
                      ) : null}
                    </article>
                  </li>
                );
              })}
            </ol>
          </>
        )}
      </div>
    </>
  );
}

export function SourcesPanel({
  workspaceId,
  isDesktop,
  isOpen,
  width = DEFAULT_VIEWER_WIDTH,
  onResize,
  turn,
  turnNumber,
  activeCitationId,
  focusRequestToken,
  canJumpBack,
  onSelectCitationCard,
  onJumpBack,
  onClose,
  onUnauthorized,
}) {
  const closeButtonRef = useRef(null);
  const drawerRef = useRef(null);

  useEffect(() => {
    if (isDesktop || !isOpen) {
      return undefined;
    }
    // Inline citations focus their preview button; toolbar-opened dialogs must also
    // acquire focus when they already have an active citation.
    if (!drawerRef.current?.contains(document.activeElement)) closeButtonRef.current?.focus();
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key === 'Tab' && drawerRef.current) {
        const focusable = [...drawerRef.current.querySelectorAll(
          'a[href], button:not([disabled]), [tabindex="0"], input:not([disabled]), select:not([disabled]), textarea:not([disabled])',
        )].filter((element) => element.getClientRects().length > 0);
        if (focusable.length === 0) {
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (
          event.shiftKey &&
          (document.activeElement === first || !drawerRef.current.contains(document.activeElement))
        ) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && (document.activeElement === last
            || !drawerRef.current.contains(document.activeElement))) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isDesktop, isOpen, activeCitationId, onClose]);

  if (!isOpen) {
    return null;
  }

  if (isDesktop) {
    return (
      <aside
        className="sources-rail"
        style={{ width: `${width}px`, flexBasis: `${width}px` }}
        aria-labelledby="sources-panel-title"
      >
        <ResizeHandle
          side="right"
          label="Resize citation viewer"
          value={width}
          min={MIN_VIEWER_WIDTH}
          max={MAX_VIEWER_WIDTH}
          defaultValue={DEFAULT_VIEWER_WIDTH}
          onChange={onResize}
        />
        <SourcesBody
          workspaceId={workspaceId}
          turn={turn}
          turnNumber={turnNumber}
          activeCitationId={activeCitationId}
          focusRequestToken={focusRequestToken}
          onSelectCitationCard={onSelectCitationCard}
          canJumpBack={canJumpBack}
          onJumpBack={onJumpBack}
          onClose={onClose}
          onUnauthorized={onUnauthorized}
          showCloseButton
        />
      </aside>
    );
  }

  return (
    <div
      className="drawer-backdrop drawer-backdrop-right"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={drawerRef}
        className="sources-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="sources-panel-title"
      >
        <SourcesBody
          workspaceId={workspaceId}
          turn={turn}
          turnNumber={turnNumber}
          activeCitationId={activeCitationId}
          focusRequestToken={focusRequestToken}
          onSelectCitationCard={onSelectCitationCard}
          canJumpBack={canJumpBack}
          onJumpBack={onJumpBack}
          onClose={onClose}
          onUnauthorized={onUnauthorized}
          closeButtonRef={closeButtonRef}
          showCloseButton
        />
      </div>
    </div>
  );
}
