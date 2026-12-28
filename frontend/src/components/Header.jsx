import { useEffect, useRef, useState } from 'react';

function CloudMark() {
  return (
    <svg
      className="brand-mark"
      width="24"
      height="16"
      viewBox="0 0 24 16"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M18.6 13.5H6.2C3.9 13.5 2 11.7 2 9.4C2 7.4 3.4 5.7 5.3 5.4C6 3.1 8.1 1.5 10.6 1.5C13.6 1.5 16.1 3.9 16.2 6.9C16.5 6.8 16.8 6.8 17.2 6.8C19.6 6.8 21.5 8.3 21.5 10.2C21.5 12 20.2 13.5 18.6 13.5Z"
        fill="#f6821f"
      />
      <rect x="6" y="12.2" width="12.8" height="1.3" rx="0.65" fill="#e57210" />
    </svg>
  );
}

export function Header({
  workspaces,
  activeWorkspaceId,
  onSelectWorkspace,
  onCreateWorkspace,
  isCreatingWorkspace,
  config,
  readyDocCount,
  selectedDocCount,
  isDesktop,
  libraryOpen,
  sourcesOpen,
  onToggleLibrary,
  onToggleSources,
  activeSourcesCount,
}) {
  const [showNewForm, setShowNewForm] = useState(false);
  const [newName, setNewName] = useState('');
  const [formError, setFormError] = useState('');
  const nameInputRef = useRef(null);

  useEffect(() => {
    if (showNewForm) {
      nameInputRef.current?.focus();
    }
  }, [showNewForm]);

  const handleSubmitNew = async (event) => {
    event.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed) {
      setFormError('Enter a name.');
      nameInputRef.current?.focus();
      return;
    }
    setFormError('');
    const created = await onCreateWorkspace(trimmed);
    if (created) {
      setNewName('');
      setShowNewForm(false);
    } else {
      setFormError('Could not create workspace.');
    }
  };

  const modeLabel = config?.uploads_enabled === false ? 'Read-only demo' : 'Local';
  const providerLabel =
    typeof config?.provider === 'string' && config.provider.trim()
      ? config.provider.trim()
      : null;

  return (
    <header className="site-header">
      <div className="header-left">
        {!isDesktop ? (
          <button
            type="button"
            className="kumo-icon-button"
            aria-label={libraryOpen ? 'Close document library' : 'Open document library'}
            aria-expanded={libraryOpen}
            onClick={onToggleLibrary}
          >
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path
                d="M2.5 4H13.5M2.5 8H13.5M2.5 12H9.5"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
          </button>
        ) : null}

        <div className="brand-group">
          <CloudMark />
          <h1 className="site-title">Agentic RAG Platform</h1>
        </div>

        <span className="header-divider" aria-hidden="true" />

        <div className="workspace-switcher">
          <label htmlFor="workspace-select" className="sr-only">
            Active workspace
          </label>
          <select
            id="workspace-select"
            className="kumo-select workspace-select"
            value={activeWorkspaceId}
            onChange={(event) => onSelectWorkspace(event.target.value)}
            disabled={workspaces.length === 0}
          >
            {workspaces.length === 0 ? (
              <option value="">Default workspace</option>
            ) : (
              workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  {ws.name}
                  {typeof ws.document_count === 'number' ? ` (${ws.document_count})` : ''}
                </option>
              ))
            )}
          </select>

          {showNewForm ? (
            <form className="new-workspace-form" onSubmit={handleSubmitNew}>
              <label htmlFor="new-workspace-input" className="sr-only">
                New workspace name
              </label>
              <input
                ref={nameInputRef}
                id="new-workspace-input"
                type="text"
                className="kumo-input new-workspace-input"
                placeholder="Workspace name"
                maxLength={60}
                value={newName}
                onChange={(event) => {
                  setNewName(event.target.value);
                  if (formError) setFormError('');
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Escape') {
                    setShowNewForm(false);
                    setNewName('');
                    setFormError('');
                  }
                }}
              />
              <button
                type="submit"
                className="kumo-btn kumo-btn-primary kumo-btn-sm"
                disabled={isCreatingWorkspace}
              >
                {isCreatingWorkspace ? 'Creating…' : 'Create'}
              </button>
              <button
                type="button"
                className="kumo-btn kumo-btn-ghost kumo-btn-sm"
                onClick={() => {
                  setShowNewForm(false);
                  setNewName('');
                  setFormError('');
                }}
              >
                Cancel
              </button>
              {formError ? (
                <span className="new-workspace-error" role="alert">
                  {formError}
                </span>
              ) : null}
            </form>
          ) : (
            <button
              type="button"
              className="kumo-btn kumo-btn-secondary kumo-btn-sm"
              onClick={() => setShowNewForm(true)}
            >
              + New workspace
            </button>
          )}
        </div>
      </div>

      <div className="header-right">
        <span
          className={
            config?.uploads_enabled === false
              ? 'kumo-pill kumo-pill-warning'
              : 'kumo-pill kumo-pill-neutral'
          }
          title={providerLabel ? `Provider: ${providerLabel}` : undefined}
        >
          <span className="pill-dot" aria-hidden="true" />
          <span>{modeLabel}</span>
          {providerLabel && providerLabel.toLowerCase() !== modeLabel.toLowerCase() ? (
            <span className="pill-sub">{providerLabel}</span>
          ) : null}
        </span>

        {!isDesktop ? (
          <button
            type="button"
            className="kumo-btn kumo-btn-secondary kumo-btn-sm"
            aria-label={sourcesOpen ? 'Close citation viewer' : 'Open citation viewer'}
            aria-expanded={sourcesOpen}
            onClick={onToggleSources}
          >
            <span>Sources</span>
            {activeSourcesCount > 0 ? (
              <span className="count-badge">{activeSourcesCount}</span>
            ) : null}
          </button>
        ) : (
          <span className="header-doc-summary" aria-live="polite">
            {selectedDocCount > 0
              ? `${selectedDocCount} scoped`
              : `${readyDocCount} ready`}
          </span>
        )}
      </div>
    </header>
  );
}
