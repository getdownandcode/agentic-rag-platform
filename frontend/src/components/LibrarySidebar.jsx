import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ACCEPTED_INPUT_ATTR,
  STATUS_META,
  getFormatBadgeLabel,
} from '../lib/constants.js';
import { formatDocumentMeta, isIndexingStatus } from '../lib/format.js';

function LibraryBody({
  documents,
  selectedDocIds,
  onToggleDoc,
  onSelectAllReady,
  onClearSelection,
  onUploadFiles,
  isUploading,
  uploadMessage,
  onDismissUploadMessage,
  onRetryDoc,
  onDeleteDoc,
  onLoadSample,
  isLoadingSample,
  config,
  isLoadingDocs,
  docsError,
  showCloseButton,
  onClose,
  closeButtonRef,
}) {
  const [searchQuery, setSearchQuery] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [busyDocId, setBusyDocId] = useState(null);
  const fileInputRef = useRef(null);

  const uploadsEnabled = config?.uploads_enabled !== false;
  const sampleEnabled = config?.sample_enabled !== false;
  const acceptedFormats = Array.isArray(config?.accepted_formats) && config.accepted_formats.length > 0
    ? config.accepted_formats.join(',')
    : ACCEPTED_INPUT_ATTR;

  const readyDocs = useMemo(
    () => documents.filter((doc) => doc.status === 'ready'),
    [documents],
  );

  const filteredDocs = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    if (!query) {
      return documents;
    }
    return documents.filter((doc) => {
      const name = (doc.filename || doc.title || '').toLowerCase();
      const format = getFormatBadgeLabel(doc.format, doc.filename).toLowerCase();
      return name.includes(query) || format.includes(query);
    });
  }, [documents, searchQuery]);

  const selectedSet = useMemo(() => new Set(selectedDocIds), [selectedDocIds]);

  const handleFiles = async (fileList) => {
    if (!uploadsEnabled || !fileList || fileList.length === 0) {
      return;
    }
    const files = Array.from(fileList);
    await onUploadFiles(files);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    if (!uploadsEnabled) {
      return;
    }
    void handleFiles(event.dataTransfer?.files);
  };

  const handleRetry = async (docId) => {
    setBusyDocId(docId);
    try {
      await onRetryDoc(docId);
    } finally {
      setBusyDocId((current) => (current === docId ? null : current));
    }
  };

  const handleConfirmDelete = async (docId) => {
    setBusyDocId(docId);
    try {
      await onDeleteDoc(docId);
      setConfirmDeleteId(null);
    } finally {
      setBusyDocId((current) => (current === docId ? null : current));
    }
  };

  return (
    <>
      <div className="rail-header">
        <div className="rail-title-group">
          <h2 id="library-panel-title" className="rail-title">
            Document Library
          </h2>
          <span className="rail-count">{documents.length}</span>
        </div>

        {showCloseButton ? (
          <button
            ref={closeButtonRef}
            type="button"
            className="kumo-btn kumo-btn-ghost kumo-btn-sm"
            aria-label="Close document library"
            onClick={onClose}
          >
            Close
          </button>
        ) : null}
      </div>

      <div className="library-controls">
        {uploadsEnabled ? (
          <div
            className={isDragging ? 'upload-zone upload-zone-active' : 'upload-zone'}
            onDragEnter={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragOver={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={(event) => {
              event.preventDefault();
              if (!event.currentTarget.contains(event.relatedTarget)) {
                setIsDragging(false);
              }
            }}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              id="library-file-input"
              type="file"
              className="sr-only"
              multiple
              accept={acceptedFormats}
              disabled={isUploading}
              onChange={(event) => {
                void handleFiles(event.target.files);
              }}
            />
            <svg
              className="upload-icon"
              width="18"
              height="18"
              viewBox="0 0 18 18"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M9 12V3.5M9 3.5L5.75 6.75M9 3.5L12.25 6.75M3 12.25V13.5C3 14.3284 3.67157 15 4.5 15H13.5C14.3284 15 15 14.3284 15 13.5V12.25"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <p className="upload-title">
              {isUploading ? 'Uploading files…' : 'Drop files here or browse'}
            </p>
            <p className="upload-hint">PDF, DOCX, TXT, MD, CSV</p>
            <label
              htmlFor="library-file-input"
              className={
                isUploading
                  ? 'kumo-btn kumo-btn-secondary kumo-btn-sm upload-browse-btn is-disabled'
                  : 'kumo-btn kumo-btn-secondary kumo-btn-sm upload-browse-btn'
              }
            >
              {isUploading ? 'Uploading…' : 'Upload files'}
            </label>
          </div>
        ) : (
          <div className="upload-disabled-notice" role="note">
            <p className="upload-disabled-title">Uploads disabled</p>
            <p className="upload-disabled-text">
              This public demo is read-only. You can inspect and query preloaded documents.
            </p>
          </div>
        )}

        {uploadMessage ? (
          <div
            className={
              uploadMessage.tone === 'error'
                ? 'library-notice library-notice-error'
                : 'library-notice'
            }
            role={uploadMessage.tone === 'error' ? 'alert' : 'status'}
          >
            <span className="library-notice-text">{uploadMessage.text}</span>
            {uploadMessage.tone === 'error' && onDismissUploadMessage ? (
              <button
                type="button"
                className="library-notice-dismiss"
                aria-label="Dismiss message"
                onClick={onDismissUploadMessage}
              >
                ×
              </button>
            ) : null}
          </div>
        ) : null}

        <div className="library-search-wrap">
          <label htmlFor="library-search" className="sr-only">
            Filter documents
          </label>
          <svg
            className="search-icon"
            width="14"
            height="14"
            viewBox="0 0 16 16"
            fill="none"
            aria-hidden="true"
          >
            <circle cx="7" cy="7" r="4.5" stroke="currentColor" strokeWidth="1.4" />
            <path d="M10.5 10.5L13.5 13.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
          </svg>
          <input
            id="library-search"
            type="search"
            className="kumo-input library-search-input"
            placeholder="Filter documents…"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
          />
        </div>

        {documents.length > 0 ? (
          <div className="library-scope-row">
            <span className="library-scope-label">
              {selectedDocIds.length > 0
                ? `${selectedDocIds.length} selected`
                : `All ${readyDocs.length} ready`}
            </span>
            <div className="library-scope-actions">
              {readyDocs.length > 0 ? (
                <button
                  type="button"
                  className="inline-link-btn"
                  onClick={onSelectAllReady}
                >
                  Select all
                </button>
              ) : null}
              {selectedDocIds.length > 0 ? (
                <button
                  type="button"
                  className="inline-link-btn"
                  onClick={onClearSelection}
                >
                  Clear
                </button>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>

      <div className="library-list-scroll">
        {docsError ? (
          <div className="library-error-state" role="alert">
            <p>{docsError}</p>
          </div>
        ) : isLoadingDocs && documents.length === 0 ? (
          <p className="library-empty">Loading documents…</p>
        ) : documents.length === 0 ? (
          <p className="library-empty">
            No documents in this workspace yet. Upload files above or load the sample collection below.
          </p>
        ) : filteredDocs.length === 0 ? (
          <p className="library-empty">No documents match “{searchQuery}”.</p>
        ) : (
          <ul className="doc-list" aria-label="Workspace documents">
            {filteredDocs.map((doc) => {
              const isSelected = selectedSet.has(doc.id);
              const isReady = doc.status === 'ready';
              const isActive = isIndexingStatus(doc.status);
              const statusMeta = STATUS_META[doc.status] ?? {
                label: doc.status || 'Unknown',
                tone: 'neutral',
              };
              const formatLabel = getFormatBadgeLabel(doc.format, doc.filename);
              const metaParts = formatDocumentMeta(doc);
              const isConfirming = confirmDeleteId === doc.id;
              const isBusy = busyDocId === doc.id;

              return (
                <li
                  key={doc.id}
                  className={isSelected ? 'doc-row doc-row-selected' : 'doc-row'}
                >
                  <div className="doc-row-main">
                    <input
                      type="checkbox"
                      id={`doc-check-${doc.id}`}
                      className="doc-checkbox"
                      checked={isSelected}
                      disabled={!isReady}
                      aria-label={`Scope chat to ${doc.filename}`}
                      onChange={() => onToggleDoc(doc.id)}
                    />
                    <div className="doc-info">
                      <label htmlFor={`doc-check-${doc.id}`} className="doc-filename" title={doc.filename}>
                        {doc.filename}
                      </label>
                      <div className="doc-badges-row">
                        <span className="format-badge">{formatLabel}</span>
                        <span className={`kumo-badge kumo-badge-${statusMeta.tone}`}>
                          {isActive ? <span className="badge-spinner" aria-hidden="true" /> : null}
                          <span>{statusMeta.label}</span>
                        </span>
                      </div>
                      {metaParts.length > 0 ? (
                        <p className="doc-meta-line">{metaParts.join('  ')}</p>
                      ) : null}
                      {doc.status === 'failed' && doc.error_message ? (
                        <p className="doc-error-text">{doc.error_message}</p>
                      ) : null}
                    </div>
                  </div>

                  <div className="doc-actions-row">
                    {isConfirming ? (
                      <div className="doc-delete-confirm">
                        <span className="doc-confirm-label">Remove file?</span>
                        <button
                          type="button"
                          className="kumo-btn kumo-btn-danger-ghost kumo-btn-xs"
                          disabled={isBusy}
                          onClick={() => handleConfirmDelete(doc.id)}
                        >
                          {isBusy ? 'Deleting…' : 'Delete'}
                        </button>
                        <button
                          type="button"
                          className="kumo-btn kumo-btn-ghost kumo-btn-xs"
                          disabled={isBusy}
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <>
                        {doc.status === 'failed' || doc.status === 'ready' ? (
                          <button
                            type="button"
                            className="inline-link-btn"
                            disabled={isBusy || !uploadsEnabled}
                            onClick={() => handleRetry(doc.id)}
                          >
                            {isBusy
                              ? 'Working…'
                              : doc.status === 'failed'
                                ? 'Retry'
                                : 'Reindex'}
                          </button>
                        ) : null}
                        {uploadsEnabled ? (
                          <button
                            type="button"
                            className="inline-link-btn inline-link-btn-danger"
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteId(doc.id)}
                          >
                            Delete
                          </button>
                        ) : null}
                      </>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {sampleEnabled ? (
        <div className="library-footer">
          <p className="library-footer-label">Sample collection</p>
          <button
            type="button"
            className="kumo-btn kumo-btn-secondary kumo-btn-sm sample-load-btn"
            disabled={isLoadingSample}
            onClick={onLoadSample}
          >
            {isLoadingSample ? 'Loading sample…' : 'Load Microsoft 10-K sample'}
          </button>
        </div>
      ) : null}
    </>
  );
}

export function LibrarySidebar({
  isDesktop,
  isOpen,
  onClose,
  ...props
}) {
  const closeButtonRef = useRef(null);
  const drawerRef = useRef(null);

  useEffect(() => {
    if (isDesktop || !isOpen) {
      return undefined;
    }
    closeButtonRef.current?.focus();
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key === 'Tab' && drawerRef.current) {
        const focusable = drawerRef.current.querySelectorAll(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex="0"]',
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (
          event.shiftKey &&
          (document.activeElement === first || !drawerRef.current.contains(document.activeElement))
        ) {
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
  }, [isDesktop, isOpen, onClose]);

  if (isDesktop) {
    return (
      <aside className="library-rail" aria-labelledby="library-panel-title">
        <LibraryBody {...props} showCloseButton={false} onClose={onClose} />
      </aside>
    );
  }

  if (!isOpen) {
    return null;
  }

  return (
    <div
      className="drawer-backdrop drawer-backdrop-left"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={drawerRef}
        className="library-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="library-panel-title"
      >
        <LibraryBody
          {...props}
          showCloseButton
          onClose={onClose}
          closeButtonRef={closeButtonRef}
        />
      </div>
    </div>
  );
}
