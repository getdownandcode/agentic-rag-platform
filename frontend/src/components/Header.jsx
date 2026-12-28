import { useEffect, useId, useRef, useState } from 'react';
import { formatProviderBadge, getNextOptionIndex } from '../lib/layout.js';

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

function ChevronDownIcon({ open }) {
  return (
    <svg
      className={open ? 'dropdown-chevron dropdown-chevron-open' : 'dropdown-chevron'}
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M4 6L8 10L12 6"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M3.5 8.5L6.5 11.5L12.5 4.5"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function DocsIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M3.5 2.5H9.2L12.5 5.8V13.5C12.5 13.9142 12.1642 14.25 11.75 14.25H3.5C3.08579 14.25 2.75 13.9142 2.75 13.5V3.25C2.75 2.83579 3.08579 2.5 3.5 2.5Z"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinejoin="round"
      />
      <path d="M9 2.5V6H12.5" stroke="currentColor" strokeWidth="1.35" strokeLinejoin="round" />
      <path d="M5.25 8.75H10M5.25 11.25H8.5" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
    </svg>
  );
}

function SourcesIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2.5" y="2.5" width="11" height="11" rx="2" stroke="currentColor" strokeWidth="1.35" />
      <path d="M9.5 2.5V13.5" stroke="currentColor" strokeWidth="1.35" />
      <path d="M5 6H7.25M5 8.75H7.25" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
    </svg>
  );
}

function WorkspaceDropdown({ workspaces, activeWorkspaceId, onSelectWorkspace }) {
  const [open, setOpen] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState(0);
  const containerRef = useRef(null);
  const triggerRef = useRef(null);
  const listRef = useRef(null);
  const listboxId = useId();
  const labelId = useId();

  const activeIndex = workspaces.findIndex((ws) => ws.id === activeWorkspaceId);
  const activeWorkspace = activeIndex >= 0 ? workspaces[activeIndex] : workspaces[0] ?? null;

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    const handlePointerDown = (event) => {
      if (containerRef.current && !containerRef.current.contains(event.target)) {
        setOpen(false);
      }
    };
    document.addEventListener('pointerdown', handlePointerDown);
    return () => document.removeEventListener('pointerdown', handlePointerDown);
  }, [open]);

  useEffect(() => {
    if (!open || !listRef.current) {
      return;
    }
    const optionEl = listRef.current.querySelector(`[data-option-index="${highlightedIndex}"]`);
    if (optionEl && typeof optionEl.scrollIntoView === 'function') {
      optionEl.scrollIntoView({ block: 'nearest' });
    }
  }, [open, highlightedIndex]);

  const openMenu = (preferredIndex) => {
    if (workspaces.length === 0) return;
    const initial =
      typeof preferredIndex === 'number'
        ? preferredIndex
        : activeIndex >= 0
          ? activeIndex
          : 0;
    setHighlightedIndex(initial);
    setOpen(true);
    requestAnimationFrame(() => listRef.current?.focus());
  };

  const closeMenu = (restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) {
      requestAnimationFrame(() => triggerRef.current?.focus());
    }
  };

  const selectIndex = (index) => {
    const target = workspaces[index];
    if (target) {
      onSelectWorkspace(target.id);
    }
    closeMenu(true);
  };

  const handleTriggerKeyDown = (event) => {
    if (workspaces.length === 0) return;
    if (event.key === 'ArrowDown' || event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      if (open) {
        closeMenu(true);
      } else {
        openMenu(activeIndex >= 0 ? activeIndex : 0);
      }
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      openMenu(activeIndex >= 0 ? activeIndex : workspaces.length - 1);
    } else if (event.key === 'Escape' && open) {
      event.preventDefault();
      closeMenu(true);
    }
  };

  const handleListKeyDown = (event) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      closeMenu(true);
      return;
    }
    if (event.key === 'Tab') {
      closeMenu(false);
      return;
    }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      selectIndex(highlightedIndex);
      return;
    }
    if (
      event.key === 'ArrowDown' ||
      event.key === 'ArrowUp' ||
      event.key === 'Home' ||
      event.key === 'End'
    ) {
      event.preventDefault();
      setHighlightedIndex((current) =>
        getNextOptionIndex(current, event.key, workspaces.length),
      );
    }
  };

  const activeName = activeWorkspace ? activeWorkspace.name : 'Default workspace';
  const activeCount =
    activeWorkspace && typeof activeWorkspace.document_count === 'number'
      ? activeWorkspace.document_count
      : null;

  return (
    <div className="workspace-dropdown" ref={containerRef}>
      <span id={labelId} className="sr-only">
        Active workspace
      </span>
      <button
        ref={triggerRef}
        type="button"
        id="workspace-select"
        className={open ? 'workspace-trigger workspace-trigger-open' : 'workspace-trigger'}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listboxId}
        aria-labelledby={labelId}
        disabled={workspaces.length === 0}
        onClick={() => {
          if (open) {
            closeMenu(false);
          } else {
            openMenu();
          }
        }}
        onKeyDown={handleTriggerKeyDown}
      >
        <span className="workspace-trigger-name">{activeName}</span>
        {activeCount !== null ? (
          <span className="workspace-trigger-count">{activeCount}</span>
        ) : null}
        <ChevronDownIcon open={open} />
      </button>

      {open ? (
        <ul
          ref={listRef}
          id={listboxId}
          role="listbox"
          tabIndex={-1}
          aria-labelledby={labelId}
          aria-activedescendant={`${listboxId}-opt-${highlightedIndex}`}
          className="workspace-menu"
          onKeyDown={handleListKeyDown}
        >
          {workspaces.map((ws, idx) => {
            const isSelected = ws.id === activeWorkspaceId;
            const isHighlighted = idx === highlightedIndex;
            return (
              <li
                key={ws.id}
                id={`${listboxId}-opt-${idx}`}
                data-option-index={idx}
                role="option"
                aria-selected={isSelected}
                className={[
                  'workspace-option',
                  isSelected ? 'workspace-option-selected' : '',
                  isHighlighted ? 'workspace-option-highlighted' : '',
                ]
                  .filter(Boolean)
                  .join(' ')}
                onMouseEnter={() => setHighlightedIndex(idx)}
                onClick={() => selectIndex(idx)}
              >
                <span className="workspace-option-name">{ws.name}</span>
                <span className="workspace-option-right">
                  {typeof ws.document_count === 'number' ? (
                    <span className="workspace-option-count">{ws.document_count}</span>
                  ) : null}
                  <span className="workspace-option-check" aria-hidden="true">
                    {isSelected ? <CheckIcon /> : null}
                  </span>
                </span>
              </li>
            );
          })}
        </ul>
      ) : null}
    </div>
  );
}

export function Header({
  workspaces,
  activeWorkspaceId,
  onSelectWorkspace,
  onCreateWorkspace,
  isCreatingWorkspace,
  config,
  totalDocCount,
  selectedDocCount,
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

  const providerBadge = formatProviderBadge(config);

  return (
    <header className="site-header">
      <div className="header-left">
        <div className="brand-group">
          <CloudMark />
          <h1 className="site-title">Agentic RAG Platform</h1>
        </div>

        <span className="header-divider" aria-hidden="true" />

        <div className="workspace-switcher">
          <WorkspaceDropdown
            workspaces={workspaces}
            activeWorkspaceId={activeWorkspaceId}
            onSelectWorkspace={onSelectWorkspace}
          />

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
        <button
          type="button"
          className={
            libraryOpen
              ? 'kumo-btn kumo-btn-secondary kumo-btn-sm header-toggle-btn header-toggle-active'
              : 'kumo-btn kumo-btn-secondary kumo-btn-sm header-toggle-btn'
          }
          aria-label={libraryOpen ? 'Collapse document library' : 'Open document library'}
          aria-expanded={libraryOpen}
          onClick={onToggleLibrary}
        >
          <DocsIcon />
          <span>Documents</span>
          <span className="count-badge">
            {selectedDocCount > 0 ? `${selectedDocCount}/${totalDocCount}` : totalDocCount}
          </span>
        </button>

        <button
          type="button"
          className={
            sourcesOpen
              ? 'kumo-btn kumo-btn-secondary kumo-btn-sm header-toggle-btn header-toggle-active'
              : 'kumo-btn kumo-btn-secondary kumo-btn-sm header-toggle-btn'
          }
          aria-label={sourcesOpen ? 'Close citation viewer' : 'Open citation viewer'}
          aria-expanded={sourcesOpen}
          onClick={onToggleSources}
        >
          <SourcesIcon />
          <span>Sources</span>
          {activeSourcesCount > 0 ? (
            <span className="count-badge">{activeSourcesCount}</span>
          ) : null}
        </button>

        <span
          className="kumo-pill kumo-pill-neutral header-provider-pill"
          title={providerBadge.fullLabel}
        >
          <span className="pill-dot" aria-hidden="true" />
          <span className="pill-provider">{providerBadge.providerLabel}</span>
          {providerBadge.modelLabel ? (
            <span className="pill-sub pill-model">{providerBadge.modelLabel}</span>
          ) : null}
        </span>
      </div>
    </header>
  );
}
