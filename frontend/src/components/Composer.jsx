import { MAX_QUESTION_LENGTH } from '../lib/constants.js';

export function Composer({
  value,
  error,
  isStreaming,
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

  const placeholder =
    readyDocCount === 0
      ? 'Upload and index a document to start asking questions…'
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
      if (!isStreaming) {
        onSubmit();
      }
    }
  };

  const handleFormSubmit = (event) => {
    event.preventDefault();
    if (!isStreaming) {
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
            rows={2}
            maxLength={MAX_QUESTION_LENGTH}
            autoComplete="off"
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
                  : 'Enter to send, Shift+Enter for new line'}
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
                <button type="submit" className="kumo-btn kumo-btn-primary submit-button">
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
