import { AnswerContent } from './AnswerContent.jsx';

export function MessageTurn({
  turn,
  isSelectedTurn,
  activeCitationId,
  onSelectCitation,
  onOpenSources,
  onRetry,
  isDesktop,
  sourcesOpen,
}) {
  const citationCount = turn.citations.length;
  const toolCount = turn.tools.length;
  const providerUpdates = turn.providerUpdates ?? [];
  const attemptCount = providerUpdates.filter((update) => update.phase === 'trying').length;
  const isSourceFallback = turn.answerMode === 'extractive';
  const activeIdForTurn = isSelectedTurn ? activeCitationId : null;
  const scopedLabels = Array.isArray(turn.documentLabels) ? turn.documentLabels : [];
  const hasScope = scopedLabels.length > 0 || turn.company || turn.year;
  const isShowingInViewer = isSelectedTurn && isDesktop && sourcesOpen;

  return (
    <article
      className="turn"
      aria-labelledby={`turn-question-${turn.id}`}
      data-turn-id={turn.id}
    >
      <div className="question-block">
        {hasScope ? (
          <div className="turn-meta-row">
            {scopedLabels.length > 0 ? (
              <span className="filter-tag">
                {scopedLabels.length === 1
                  ? scopedLabels[0]
                  : `${scopedLabels.length} selected docs`}
              </span>
            ) : null}
            {turn.company ? (
              <span className="filter-tag" translate="no">
                {turn.company}
              </span>
            ) : null}
            {turn.year ? (
              <span className="filter-tag" translate="no">
                {turn.year}
              </span>
            ) : null}
          </div>
        ) : null}
        <h3 id={`turn-question-${turn.id}`} className="question-text">
          {turn.question}
        </h3>
      </div>

      <div className="answer-block">
        {turn.status === 'streaming' ? (
          <div className="status-line" role="status" aria-live="polite" aria-atomic="true">
            <span className="status-spinner" aria-hidden="true" />
            <span>{turn.statusMessage || 'Connecting…'}</span>
          </div>
        ) : null}

        {turn.answer ? (
          <AnswerContent
            text={turn.answer}
            question={turn.question}
            citations={turn.citations}
            activeCitationId={activeIdForTurn}
            onSelectCitation={(citationId, triggerEl) =>
              onSelectCitation(turn.id, citationId, triggerEl)
            }
          />
        ) : turn.status === 'complete' && !turn.error ? (
          <p className="stopped-note">No answer text was returned.</p>
        ) : null}

        {turn.status === 'aborted' && !turn.answer ? (
          <p className="stopped-note">Stopped before completion.</p>
        ) : null}

        {turn.error ? (
          <div
            className={turn.answer ? 'error-box error-box-secondary' : 'error-box'}
            role="alert"
          >
            <p>{turn.error}</p>
          </div>
        ) : null}

        {turn.status !== 'streaming' &&
        (citationCount > 0 || turn.answer || turn.error || turn.status === 'aborted') ? (
          <div className="turn-footer">
            {citationCount > 0 ? (
              <button
                type="button"
                className={
                  isShowingInViewer
                    ? 'kumo-btn kumo-btn-secondary kumo-btn-sm action-sources-active'
                    : 'kumo-btn kumo-btn-secondary kumo-btn-sm'
                }
                aria-current={isShowingInViewer ? 'true' : undefined}
                onClick={(event) => onOpenSources(turn.id, event.currentTarget)}
              >
                {isShowingInViewer
                  ? `Showing ${citationCount} ${citationCount === 1 ? 'source' : 'sources'}`
                  : `Sources (${citationCount})`}
              </button>
            ) : null}

            {turn.error || turn.status === 'aborted' ? (
              <button
                type="button"
                className="kumo-btn kumo-btn-secondary kumo-btn-sm"
                onClick={() => onRetry(turn)}
              >
                Retry
              </button>
            ) : null}

            {turn.answer ? (
              <span className={isSourceFallback ? 'answer-model answer-fallback' : 'answer-model'}>
                {isSourceFallback ? (
                  <span title="Deterministic local source excerpts. No AI model generated this response.">
                    Source excerpts · offline fallback (all models unavailable)
                  </span>
                ) : turn.answerModel ? (
                  <>Answered by {turn.answerProvider ? <>{turn.answerProvider} · </> : null}<code translate="no">{turn.answerModel}</code></>
                ) : 'Answer model not reported'}
              </span>
            ) : null}
          </div>
        ) : null}

        {providerUpdates.length > 0 ? (
          <details className="provider-activity" open={turn.status === 'streaming' || turn.status === 'error' || isSourceFallback}>
            <summary>
              Model routing · {attemptCount} {attemptCount === 1 ? 'attempt' : 'attempts'}
            </summary>
            <ol>
              {providerUpdates.map((update, index) => (
                <li key={index}>{update.message}</li>
              ))}
            </ol>
          </details>
        ) : null}

        {toolCount > 0 ? (
          <details className="tools-details">
            <summary className="tools-summary">
              <svg
                className="tools-chevron"
                viewBox="0 0 12 12"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M4.5 2.5L8 6L4.5 9.5"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>Tools used ({toolCount})</span>
            </summary>
            <ul className="tools-list">
              {turn.tools.map((tool) => (
                <li key={tool.id} className="tool-item">
                  <div className="tool-header">
                    <span className="tool-name" translate="no">
                      {tool.label}
                    </span>
                    {tool.status ? <span className="tool-status">{tool.status}</span> : null}
                  </div>
                  {tool.detail ? <p className="tool-detail">{tool.detail}</p> : null}
                </li>
              ))}
            </ul>
          </details>
        ) : null}
      </div>
    </article>
  );
}
