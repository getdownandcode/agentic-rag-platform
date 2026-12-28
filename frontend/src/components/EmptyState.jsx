import { useMemo } from 'react';
import { buildPromptSuggestions } from '../lib/constants.js';

export function EmptyState({
  documents,
  uploadsEnabled,
  sampleEnabled,
  isLoadingSample,
  onSelectExample,
  onLoadSample,
  onOpenLibrary,
  isDesktop,
  libraryOpen,
}) {
  const readyCount = documents.filter((doc) => doc.status === 'ready').length;
  const indexingCount = documents.filter(
    (doc) => doc.status === 'queued' || doc.status === 'indexing',
  ).length;
  const suggestions = useMemo(() => buildPromptSuggestions(documents), [documents]);

  if (documents.length === 0) {
    return (
      <section className="empty-state" aria-labelledby="empty-state-heading">
        <div className="empty-card">
          <div className="empty-icon-box" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 20 20" fill="none">
              <path
                d="M4.5 3.5H11.2L15.5 7.8V16.5C15.5 17.0523 15.0523 17.5 14.5 17.5H4.5C3.94772 17.5 3.5 17.0523 3.5 16.5V4.5C3.5 3.94772 3.94772 3.5 4.5 3.5Z"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
              <path d="M11 3.5V8H15.5" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
              <path d="M6.5 11.5H12.5M6.5 14.2H10.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </div>
          <h2 id="empty-state-heading" className="empty-heading">
            Add documents to start querying
          </h2>
          <p className="empty-description">
            Upload a PDF, DOCX, Markdown, TXT, or CSV file to index it into this workspace.
            Answers cite exact pages, sections, or spreadsheet rows with inline source previews.
          </p>

          <div className="empty-formats-row" aria-label="Supported file formats">
            <span className="format-badge">PDF</span>
            <span className="format-badge">DOCX</span>
            <span className="format-badge">MD</span>
            <span className="format-badge">TXT</span>
            <span className="format-badge">CSV</span>
          </div>

          <div className="empty-actions">
            {uploadsEnabled ? (
              isDesktop && libraryOpen ? (
                <label htmlFor="library-file-input" className="kumo-btn kumo-btn-primary">
                  Upload documents
                </label>
              ) : (
                <button
                  type="button"
                  className="kumo-btn kumo-btn-primary"
                  onClick={onOpenLibrary}
                >
                  Upload documents
                </button>
              )
            ) : (
              <button
                type="button"
                className="kumo-btn kumo-btn-secondary"
                onClick={onOpenLibrary}
              >
                Documents ({documents.length})
              </button>
            )}

            {sampleEnabled ? (
              <button
                type="button"
                className="kumo-btn kumo-btn-secondary"
                disabled={isLoadingSample}
                onClick={onLoadSample}
              >
                {isLoadingSample ? 'Loading sample…' : 'Load Microsoft 10-K sample'}
              </button>
            ) : null}
          </div>
        </div>
      </section>
    );
  }

  if (readyCount === 0 && indexingCount > 0) {
    return (
      <section className="empty-state" aria-labelledby="empty-state-heading">
        <div className="empty-card">
          <div className="status-line">
            <span className="status-spinner" aria-hidden="true" />
            <span className="empty-status-text">
              Indexing {indexingCount} {indexingCount === 1 ? 'document' : 'documents'}…
            </span>
          </div>
          <h2 id="empty-state-heading" className="empty-heading">
            Preparing your workspace
          </h2>
          <p className="empty-description">
            Documents are being parsed, chunked, and indexed. You can ask questions as soon as
            at least one document reaches Ready status.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className="empty-state" aria-labelledby="empty-state-heading">
      <h2 id="empty-state-heading" className="empty-heading">
        Ask questions across your documents
      </h2>
      <p className="empty-description">
        Query {readyCount} ready {readyCount === 1 ? 'document' : 'documents'} in this workspace.
        Open the Documents rail to narrow retrieval, or click any inline citation to inspect its
        exact location.
      </p>

      {suggestions.length > 0 ? (
        <div className="suggestions-section">
          <h3 className="suggestions-heading">Suggested prompts</h3>
          <div className="suggestions-grid">
            {suggestions.map((example) => (
              <button
                key={example.id}
                type="button"
                className="suggestion-card"
                onClick={() => onSelectExample(example.prompt)}
              >
                <span className="suggestion-label">{example.label}</span>
                <span className="suggestion-prompt">{example.prompt}</span>
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
