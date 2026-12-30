import { useEffect } from 'react';
import { MAX_QUESTION_LENGTH } from '../lib/constants.js';

export function Composer({
  value,
  error,
  isStreaming,
  canAsk = true,
  draftEnabled = true,
  blockedReason,
  readyDocCount,
  selectedDocCount,
  inputRef,
  onChange,
  onSubmit,
  onStop,
}) {
  const length = value.length;
  const nearLimit = length >= MAX_QUESTION_LENGTH - 80;
  const describedBy = error
    ? 'composer-hint composer-count composer-error'
    : 'composer-hint composer-count';

  // Auto-grow textarea smoothly up to 140px max-height while staying compact on 1 line.
  useEffect(() => {
    const el = inputRef?.current;
    if (!el) return;
    el.style.height = 'auto';
    const nextHeight = Math.min(140, Math.max(44, el.scrollHeight));
    el.style.height = `${nextHeight}px`;
  }, [value, inputRef]);

  const placeholder =
    readyDocCount === 0
      ? 'Open Documents to upload and index files…'
      : selectedDocCount > 0
        ? `Ask about ${selectedDocCount} selected ${selectedDocCount === 1 ? 'document' : 'documents'}…`
        : `Ask across ${readyDocCount} ready ${readyDocCount === 1 ? 'document' : 'documents'}…`;

  const handleKeyDown = (event) => {
    if (event.key === 'Escape' && isStreaming) {
      event.preventDefault();
      onStop();
      return;
    }
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (!isStreaming && canAsk) {
        onSubmit();
      }
    }
  };

  const handleFormSubmit = (event) => {
    event.preventDefault();
    if (!isStreaming && canAsk) {
      onSubmit();
    }
  };

  return (
    <div className="composer-dock">
      <form
        className="composer-form"
        aria-label="Ask a question about your documents"
        onSubmit={handleFormSubmit}
        noValidate
      >
        <div className={error ? 'composer-box composer-box-invalid' : 'composer-box'}>
          <label htmlFor="question-input" className="sr-only">
            Question about workspace documents
          </label>
          <textarea
            ref={inputRef}
            id="question-input"
            name="question"
            className="composer-textarea"
            rows={1}
            maxLength={MAX_QUESTION_LENGTH}
            autoComplete="off"
            disabled={!draftEnabled}
            placeholder={placeholder}
            value={value}
            aria-invalid={Boolean(error)}
            aria-describedby={describedBy}
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={handleKeyDown}
          />

          <div className="composer-bar">
            <div className="composer-meta">
              <span id="composer-hint" className="composer-hint">
                {isStreaming
                  ? 'Press Escape or Stop to cancel'
                  : canAsk ? 'Enter to send · Shift+Enter for new line' : blockedReason || 'A ready document is required to ask'}
              </span>
              <span
                id="composer-count"
                className={nearLimit ? 'char-count char-count-warn' : 'char-count'}
              >
                {length} / {MAX_QUESTION_LENGTH}
              </span>
            </div>

            <div className="composer-actions">
              {isStreaming ? (
                <button
                  type="button"
                  className="kumo-btn kumo-btn-secondary stop-button"
                  aria-label="Stop generating answer"
                  onClick={onStop}
                >
                  <span className="stop-square" aria-hidden="true" />
                  <span>Stop</span>
                </button>
              ) : (
                <button type="submit" className="kumo-btn kumo-btn-primary submit-button" disabled={!canAsk}>
                  Ask
                </button>
              )}
            </div>
          </div>
        </div>

        {error ? (
          <p id="composer-error" className="composer-error" role="alert">
            {error}
          </p>
        ) : null}
      </form>
    </div>
  );
}
