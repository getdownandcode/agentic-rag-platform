import { buildPromptSuggestions } from '../lib/constants.js';

export function EmptyState({
  documents,
  uploadsEnabled,
  sampleEnabled,
  isLoadingSample,
  onSelectExample,
  onLoadSample,
  onOpenLibrary,
  libraryOpen,
  isLoading,
  loadError,
}) {
  const ready = documents.some((doc) => doc.status === 'ready');
  const indexing = documents.some((doc) => doc.status === 'queued' || doc.status === 'indexing');

  if (!ready) {
    const heading = isLoading
      ? 'Loading documents…'
      : loadError
        ? 'Could not load the library'
        : indexing
          ? 'Indexing documents…'
          : documents.length > 0
            ? 'Check your documents'
            : 'Start with a document';
    const description = isLoading
      ? null
      : loadError
        ? 'Reload the page to try again.'
        : indexing
          ? 'You can ask a question as soon as a document is ready.'
          : documents.length > 0
            ? 'Open the library to see what failed and retry indexing.'
            : 'Add files to this workspace, then ask questions and open citations to check the evidence.';

    return (
      <section className="empty-state" aria-labelledby="empty-state-heading">
        <h2 id="empty-state-heading" className="empty-heading">{heading}</h2>
        {description ? <p className="empty-description">{description}</p> : null}
        {!isLoading && !indexing ? (
          <div className="empty-actions">
            {loadError ? (
              <button type="button" className="kumo-btn kumo-btn-primary" onClick={() => window.location.reload()}>
                Reload workspace
              </button>
            ) : !libraryOpen && uploadsEnabled ? (
              <button type="button" className="kumo-btn kumo-btn-primary" onClick={onOpenLibrary}>
                Open library
              </button>
            ) : null}
            {!loadError && sampleEnabled ? (
              <button
                type="button"
                className="kumo-btn kumo-btn-secondary"
                disabled={isLoadingSample}
                onClick={onLoadSample}
              >
                {isLoadingSample ? 'Loading sample…' : 'Load sample collection'}
              </button>
            ) : null}
          </div>
        ) : null}
      </section>
    );
  }

  return (
    <section className="empty-state" aria-labelledby="empty-state-heading">
      <h2 id="empty-state-heading" className="empty-heading">Ask your documents</h2>
      <p className="empty-description">Get answers with sources you can open and check.</p>
      <ul className="suggestions-list" aria-label="Suggested questions">
        {buildPromptSuggestions(documents).map((example) => (
          <li key={example.id}>
            <button
              type="button"
              className="suggestion-card"
              onClick={() => onSelectExample(example.prompt)}
            >
              <span className="suggestion-label">{example.label}</span>
              <span className="suggestion-arrow" aria-hidden="true">↗</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
