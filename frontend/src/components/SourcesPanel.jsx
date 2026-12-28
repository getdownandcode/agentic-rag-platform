import { useEffect, useRef } from 'react';

function SourcesBody({
  turn,
  turnNumber,
  activeCitationId,
  focusRequestToken,
  onJumpBack,
  onClose,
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

  let subtitle = 'Select an answer to inspect citations';
  if (turn) {
    const count = turn.citations.length;
    subtitle = `Question ${turnNumber} (${count} ${count === 1 ? 'source' : 'sources'})`;
  }

  return (
    <>
      <div className="sources-header">
        <div className="sources-heading-group">
          <h2 id="sources-panel-title" className="sources-title">
            Sources
          </h2>
          <p className="sources-subtitle">{subtitle}</p>
        </div>

        <div className="sources-header-actions">
          {canJumpBack ? (
            <button type="button" className="text-button" onClick={onJumpBack}>
              Back to answer
            </button>
          ) : null}
          {showCloseButton ? (
            <button
              ref={closeButtonRef}
              type="button"
              className="text-button"
              aria-label="Close sources panel"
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
            Citations for the active answer appear here, with linked PDF pages or row excerpts.
          </p>
        ) : turn.status === 'streaming' && turn.citations.length === 0 ? (
          <p className="sources-empty">Waiting for cited sources…</p>
        ) : turn.citations.length === 0 ? (
          <p className="sources-empty">
            No sources were cited for this answer. Verify whether the requested period is within
            the indexed FY24 and FY25 filings.
          </p>
        ) : (
          <ol className="citation-list">
            {turn.citations.map((citation) => {
              const isActive = activeCitationId === citation.id;
              const linkLabel = citation.page
                ? `Open ${citation.kindLabel === 'PDF page' ? 'PDF' : 'source'} (p. ${citation.page})`
                : 'Open source';

              return (
                <li key={`${turn.id}-${citation.id}`}>
                  <article
                    ref={(node) => {
                      if (node) {
                        cardRefs.current.set(citation.id, node);
                      } else {
                        cardRefs.current.delete(citation.id);
                      }
                    }}
                    tabIndex={-1}
                    className={
                      isActive ? 'citation-card citation-card-active' : 'citation-card'
                    }
                    aria-labelledby={`citation-title-${turn.id}-${citation.id}`}
                  >
                    <div className="citation-top">
                      <span className="citation-number">[{citation.id}]</span>
                      <span className="citation-kind">{citation.kindLabel}</span>
                    </div>

                    <h3
                      id={`citation-title-${turn.id}-${citation.id}`}
                      className="citation-title"
                    >
                      {citation.title}
                    </h3>

                    {citation.company || citation.year || citation.page ? (
                      <p className="citation-meta">
                        {citation.company ? (
                          <span translate="no">{citation.company}</span>
                        ) : null}
                        {citation.year ? <span translate="no">{citation.year}</span> : null}
                        {citation.page ? <span>p. {citation.page}</span> : null}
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
        )}
      </div>
    </>
  );
}

export function SourcesPanel({
  isDesktop,
  isOpen,
  turn,
  turnNumber,
  activeCitationId,
  focusRequestToken,
  canJumpBack,
  onJumpBack,
  onClose,
}) {
  const closeButtonRef = useRef(null);
  const drawerRef = useRef(null);

  useEffect(() => {
    if (isDesktop || !isOpen) {
      return undefined;
    }
    if (!activeCitationId) {
      closeButtonRef.current?.focus();
    }
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key === 'Tab' && drawerRef.current) {
        const focusable = drawerRef.current.querySelectorAll(
          'a[href], button:not([disabled]), [tabindex="0"], input:not([disabled]), select:not([disabled]), textarea:not([disabled])',
        );
        if (focusable.length === 0) {
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && (document.activeElement === first || !drawerRef.current.contains(document.activeElement))) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isDesktop, isOpen, activeCitationId, onClose]);

  if (isDesktop) {
    return (
      <aside className="sources-rail" aria-labelledby="sources-panel-title">
        <SourcesBody
          turn={turn}
          turnNumber={turnNumber}
          activeCitationId={activeCitationId}
          focusRequestToken={focusRequestToken}
          canJumpBack={canJumpBack}
          onJumpBack={onJumpBack}
          onClose={onClose}
          showCloseButton={false}
        />
      </aside>
    );
  }

  if (!isOpen) {
    return null;
  }

  return (
    <div
      className="sources-backdrop"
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
          turn={turn}
          turnNumber={turnNumber}
          activeCitationId={activeCitationId}
          focusRequestToken={focusRequestToken}
          canJumpBack={canJumpBack}
          onJumpBack={onJumpBack}
          onClose={onClose}
          closeButtonRef={closeButtonRef}
          showCloseButton
        />
      </div>
    </div>
  );
}
