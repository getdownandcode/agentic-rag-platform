import { buildPromptSuggestions } from '../lib/constants.js';

export function EmptyState({
  documents,
  scopedDocuments,
  hasHarborDeskSample,
  isSandboxWorkspace,
  uploadsEnabled,
  sampleActionLabel,
  isLoadingSample,
  onSelectExample,
  onLoadSample,
  onOpenSandbox,
  onOpenLibrary,
  libraryOpen,
  isLoading,
  loadError,
  onRetryLoad,
  retryLoadLabel,
}) {
  const ready = documents.some((doc) => doc.status === 'ready');
  const indexing = documents.some((doc) => doc.status === 'queued' || doc.status === 'indexing');

  if (!ready || loadError || isLoading) {
    const heading = isLoading
      ? 'Loading documents…'
      : loadError
        ? 'Could not load the library'
        : indexing
          ? 'Indexing documents…'
          : documents.length > 0
            ? 'Check your documents'
            : isSandboxWorkspace
              ? 'Ask about your own files'
              : 'Start with a document';
    const description = isLoading
      ? null
      : loadError
        ? loadError
        : indexing
          ? 'You can ask a question as soon as a document is ready.'
          : documents.length > 0
            ? 'Open the library to see what failed and retry indexing.'
            : isSandboxWorkspace
              ? 'Upload files to your temporary sandbox. Once they’re ready, ask a question and open the citations to check the answer.'
              : sampleActionLabel && uploadsEnabled
                ? 'Try the five HarborDesk sample files or upload your own from the document library.'
                : 'Once documents are ready, you can ask questions and open the citations to check the answers.';

    return (
      <section className="empty-state" aria-labelledby="empty-state-heading">
        <h2 id="empty-state-heading" className="empty-heading">{heading}</h2>
        {description ? <p className="empty-description" role={loadError ? 'alert' : undefined}>{description}</p> : null}
        {!isLoading && (!indexing || loadError) ? (
          <div className="empty-actions">
            {loadError ? (
              <button type="button" className="kumo-btn kumo-btn-primary" onClick={onRetryLoad}>
                {retryLoadLabel}
              </button>
            ) : onOpenSandbox ? (
              <button type="button" className="kumo-btn kumo-btn-secondary" onClick={onOpenSandbox}>
                Use my files in the sandbox
              </button>
            ) : !libraryOpen && uploadsEnabled ? (
              <button type="button" className="kumo-btn kumo-btn-primary" onClick={onOpenLibrary}>
                Open document library
              </button>
            ) : null}
            {!loadError && sampleActionLabel ? (
              <button
                type="button"
                className="kumo-btn kumo-btn-secondary"
                disabled={isLoadingSample}
                onClick={onLoadSample}
              >
                {isLoadingSample ? 'Loading HarborDesk sample…' : sampleActionLabel}
              </button>
            ) : null}
          </div>
        ) : null}
      </section>
    );
  }

  return (
    <section className="empty-state" aria-labelledby="empty-state-heading">
      <h2 id="empty-state-heading" className="empty-heading">
        {hasHarborDeskSample ? 'Explore the HarborDesk sample' : 'Ask your documents'}
      </h2>
      <p className="empty-description">
        {hasHarborDeskSample
          ? 'Ask about a fictional cloud provider’s pricing, service agreements, security policies, or cloud spend. Open a citation to check the answer.'
          : 'Get answers with sources you can open and check.'}
      </p>
      <ul className="suggestions-list" aria-label="Suggested questions">
        {buildPromptSuggestions(scopedDocuments).map((example) => (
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
      {onOpenSandbox ? (
        <div className="empty-actions empty-actions-followup">
          <button type="button" className="kumo-btn kumo-btn-secondary" onClick={onOpenSandbox}>
            Use my files in the sandbox
          </button>
        </div>
      ) : null}
    </section>
  );
}
