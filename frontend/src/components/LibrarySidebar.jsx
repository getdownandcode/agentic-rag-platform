import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ACCEPTED_INPUT_ATTR,
  STATUS_META,
  getFormatBadgeLabel,
} from '../lib/constants.js';
import { formatDocumentMeta, isIndexingStatus } from '../lib/format.js';
import {
  DEFAULT_LIBRARY_WIDTH,
  MAX_LIBRARY_WIDTH,
  MIN_LIBRARY_WIDTH,
  filterSupportedUploadFiles,
  formatTimeRemaining,
} from '../lib/layout.js';
import { ResizeHandle } from './ResizeHandle.jsx';

function LockIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="3.5" y="7" width="9" height="6.5" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
      <path d="M5.5 7V5.25C5.5 3.86929 6.61929 2.75 8 2.75C9.38071 2.75 10.5 3.86929 10.5 5.25V7" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}

function UploadSmallIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 18 18" fill="none" aria-hidden="true">
      <path
        d="M9 12V3.5M9 3.5L5.75 6.75M9 3.5L12.25 6.75M3 12.25V13.5C3 14.3284 3.67157 15 4.5 15H13.5C14.3284 15 15 14.3284 15 13.5V12.25"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function RailDocsIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 18 18" fill="none" aria-hidden="true">
      <path
        d="M4.25 2.75H10.5L13.75 6V14.75C13.75 15.1642 13.4142 15.5 13 15.5H4.25C3.83579 15.5 3.5 15.1642 3.5 14.75V3.5C3.5 3.08579 3.83579 2.75 4.25 2.75Z"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />
      <path d="M10.25 2.75V6.25H13.75" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
      <path d="M6 9.5H11.25M6 12.25H9.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}

function ChevronSmallIcon({ open }) {
  return (
    <svg
      className={open ? 'conv-chevron conv-chevron-open' : 'conv-chevron'}
      width="12"
      height="12"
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
  );
}

function LibraryBody({
  conversations = [],
  activeConversationId = '',
  isLoadingConversations = false,
  conversationsError = '',
  onSelectConversation,
  onNewConversation,
  onRenameConversation,
  onDeleteConversation,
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
  sampleActionLabel,
  isLoadingSample,
  config,
  canUpload,
  isSandboxMode = false,
  isReadOnlyActive,
  activeWorkspace = null,
  sandboxWorkspace = null,
  sandboxNowMs,
  isResettingSandbox = false,
  onResetSandbox,
  isLoadingDocs,
  docsError,
  onRetryLoad,
  retryLoadLabel,
  showCloseButton,
  closeLabel = 'Close document library',
  closeText = 'Close',
  onClose,
  closeButtonRef,
}) {
  const [searchQuery, setSearchQuery] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [confirmWipeSandbox, setConfirmWipeSandbox] = useState(false);
  const [busyDocId, setBusyDocId] = useState(null);
  const [conversationsOpen, setConversationsOpen] = useState(true);
  const [editingConvId, setEditingConvId] = useState(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [confirmDeleteConvId, setConfirmDeleteConvId] = useState(null);
  const [busyConvId, setBusyConvId] = useState(null);
  const fileInputRef = useRef(null);
  const folderInputRef = useRef(null);
  const renameInputRef = useRef(null);

  useEffect(() => {
    if (editingConvId) {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    }
  }, [editingConvId]);

  const uploadsEnabled = typeof canUpload === 'boolean'
    ? canUpload
    : config?.uploads_enabled !== false;
  const allowMutations = typeof isReadOnlyActive === 'boolean'
    ? !isReadOnlyActive
    : config?.uploads_enabled !== false;
  const showStrictReadOnly = config?.uploads_enabled === false && !isSandboxMode;
  const isViewingSampleInSandbox = Boolean(isSandboxMode && activeWorkspace?.is_sample);
  const sandboxTtlMinutes = Math.max(1, Math.round((config?.sandbox_ttl_seconds ?? 900) / 60));
  const sandboxMaxDocs = sandboxWorkspace?.max_docs ?? config?.sandbox_max_docs ?? 6;
  const sandboxDocCount = typeof sandboxWorkspace?.document_count === 'number'
    ? sandboxWorkspace.document_count
    : activeWorkspace?.is_sandbox
      ? documents.length
      : 0;
  const sandboxMaxMb = Math.max(
    1,
    Math.round((config?.sandbox_max_upload_bytes ?? 4 * 1024 * 1024) / (1024 * 1024)),
  );
  const sandboxTimeLeft = formatTimeRemaining(sandboxWorkspace?.expires_at, sandboxNowMs);
  const sandboxMetaParts = ['Temporary sandbox'];
  if (sandboxTimeLeft) {
    sandboxMetaParts.push(sandboxTimeLeft);
  }
  sandboxMetaParts.push(`${sandboxDocCount}/${sandboxMaxDocs} files (${sandboxMaxMb} MB max)`);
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

  const handleFiles = async (fileList, { fromFolder = false } = {}) => {
    if (!uploadsEnabled || !fileList || fileList.length === 0) {
      return;
    }
    const { supported, skippedCount } = fromFolder
      ? filterSupportedUploadFiles(fileList, config?.accepted_formats)
      : { supported: Array.from(fileList), skippedCount: 0 };

    await onUploadFiles(supported, { skippedCount, fromFolder });
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    if (folderInputRef.current) {
      folderInputRef.current.value = '';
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

  const handleConfirmWipeSandbox = async () => {
    if (!onResetSandbox) return;
    await onResetSandbox();
    setConfirmWipeSandbox(false);
  };

  const handleStartRename = (conv) => {
    setConfirmDeleteConvId(null);
    setEditingConvId(conv.id);
    setEditingTitle(conv.title || '');
  };

  const handleSubmitRename = async (event, convId) => {
    event.preventDefault();
    const trimmed = editingTitle.trim();
    if (!trimmed || !onRenameConversation) {
      setEditingConvId(null);
      return;
    }
    setBusyConvId(convId);
    try {
      await onRenameConversation(convId, trimmed);
      setEditingConvId(null);
    } finally {
      setBusyConvId((current) => (current === convId ? null : current));
    }
  };

  const handleConfirmDeleteConv = async (convId) => {
    if (!onDeleteConversation || busyConvId !== null) return;
    setBusyConvId(convId);
    try {
      await onDeleteConversation(convId);
      setConfirmDeleteConvId(null);
    } finally {
      setBusyConvId((current) => (current === convId ? null : current));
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
            className="kumo-btn kumo-btn-ghost kumo-btn-sm rail-close-btn"
            aria-label={closeLabel}
            onClick={onClose}
          >
            {closeText}
          </button>
        ) : null}
      </div>

      <section className="conversations-section" aria-label="Conversations">
        <div className="conversations-header">
          <button
            type="button"
            className="conversations-toggle-btn"
            aria-expanded={conversationsOpen}
            onClick={() => setConversationsOpen((open) => !open)}
          >
            <ChevronSmallIcon open={conversationsOpen} />
            <span className="conversations-title">Conversations</span>
            <span className="rail-count">{conversations.length}</span>
          </button>
          {onNewConversation ? (
            <button
              type="button"
              className="kumo-btn kumo-btn-secondary kumo-btn-xs"
              onClick={() => {
                setEditingConvId(null);
                setConfirmDeleteConvId(null);
                onNewConversation();
              }}
            >
              New chat
            </button>
          ) : null}
        </div>

        {conversationsOpen ? (
          <div className="conversations-body">
            {conversationsError ? (
              <p className="conversations-error" role="status">
                {conversationsError}
              </p>
            ) : isLoadingConversations && conversations.length === 0 ? (
              <p className="conversations-empty">Loading chats…</p>
            ) : conversations.length === 0 ? (
              <p className="conversations-empty">No saved chats yet.</p>
            ) : (
              <ul className="conv-list" aria-label="Saved conversations">
                {conversations.map((conv) => {
                  const isActive = conv.id === activeConversationId;
                  const isEditing = editingConvId === conv.id;
                  const isConfirming = confirmDeleteConvId === conv.id;
                  const isBusy = busyConvId === conv.id;
                  const messageCount = Number(conv.message_count) || 0;

                  return (
                    <li
                      key={conv.id}
                      className={isActive ? 'conv-row conv-row-active' : 'conv-row'}
                    >
                      {isEditing ? (
                        <form
                          className="conv-rename-form"
                          onSubmit={(event) => {
                            void handleSubmitRename(event, conv.id);
                          }}
                        >
                          <label htmlFor={`conv-rename-${conv.id}`} className="sr-only">
                            Rename conversation
                          </label>
                          <input
                            ref={renameInputRef}
                            id={`conv-rename-${conv.id}`}
                            type="text"
                            className="kumo-input conv-rename-input"
                            maxLength={120}
                            disabled={isBusy}
                            value={editingTitle}
                            onChange={(event) => setEditingTitle(event.target.value)}
                            onKeyDown={(event) => {
                              if (event.key === 'Escape') {
                                event.preventDefault();
                                setEditingConvId(null);
                              }
                            }}
                          />
                          <div className="conv-rename-actions">
                            <button
                              type="submit"
                              className="kumo-btn kumo-btn-primary kumo-btn-xs"
                              disabled={isBusy || !editingTitle.trim()}
                            >
                              Save
                            </button>
                            <button
                              type="button"
                              className="kumo-btn kumo-btn-ghost kumo-btn-xs"
                              disabled={isBusy}
                              onClick={() => setEditingConvId(null)}
                            >
                              Cancel
                            </button>
                          </div>
                        </form>
                      ) : (
                        <>
                          <div className="conv-row-main">
                            <button
                              type="button"
                              className="conv-select-btn"
                              aria-current={isActive ? 'true' : undefined}
                              title={conv.title}
                              onClick={() => {
                                setConfirmDeleteConvId(null);
                                onSelectConversation?.(conv.id);
                              }}
                            >
                              <span className="conv-select-title">{conv.title}</span>
                              {messageCount > 0 ? (
                                <span className="conv-select-count">{messageCount}</span>
                              ) : null}
                            </button>
                          </div>
                          {isConfirming ? (
                            <div className="conv-delete-confirm">
                              <span className="doc-confirm-label">Delete chat?</span>
                              <button
                                type="button"
                                className="kumo-btn kumo-btn-danger-ghost kumo-btn-xs"
                                disabled={busyConvId !== null}
                                onClick={() => {
                                  void handleConfirmDeleteConv(conv.id);
                                }}
                              >
                                {isBusy ? 'Deleting…' : 'Delete'}
                              </button>
                              <button
                                type="button"
                                className="kumo-btn kumo-btn-ghost kumo-btn-xs"
                                disabled={isBusy}
                                onClick={() => setConfirmDeleteConvId(null)}
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <div className="conv-row-actions">
                              <button
                                type="button"
                                className="inline-link-btn"
                                aria-label={`Rename ${conv.title}`}
                                disabled={isBusy}
                                onClick={() => handleStartRename(conv)}
                              >
                                Rename
                              </button>
                              <button
                                type="button"
                                className="inline-link-btn inline-link-btn-danger"
                                aria-label={`Delete ${conv.title}`}
                                disabled={busyConvId !== null}
                                onClick={() => {
                                  setEditingConvId(null);
                                  setConfirmDeleteConvId(conv.id);
                                }}
                              >
                                Delete
                              </button>
                            </div>
                          )}
                        </>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        ) : null}
      </section>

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
              hidden
              multiple
              accept={acceptedFormats}
              disabled={isUploading}
              onChange={(event) => {
                void handleFiles(event.target.files, { fromFolder: false });
              }}
            />
            <input
              ref={folderInputRef}
              id="library-folder-input"
              type="file"
              hidden
              multiple
              webkitdirectory=""
              disabled={isUploading}
              onChange={(event) => {
                void handleFiles(event.target.files, { fromFolder: true });
              }}
            />
            <div className="upload-buttons-row">
              <button
                type="button"
                className="kumo-btn kumo-btn-primary kumo-btn-sm upload-browse-btn"
                disabled={isUploading}
                onClick={() => fileInputRef.current?.click()}
              >
                {isUploading ? 'Uploading…' : 'Upload files'}
              </button>
              <button
                type="button"
                className="kumo-btn kumo-btn-secondary kumo-btn-sm upload-browse-btn"
                disabled={isUploading}
                onClick={() => folderInputRef.current?.click()}
              >
                Upload folder
              </button>
            </div>
            <p className="upload-hint">Drop PDF, DOCX, TXT, Markdown, or CSV here.</p>
            <p className="upload-sandbox-note">
              {isViewingSampleInSandbox ? `Uploads go to your ${sandboxTtlMinutes}-min sandbox. ` : ''}
              Use non-sensitive files only. Document text and questions may be sent to AI providers.
              {isSandboxMode ? ' Workspace access expires automatically; storage cleanup normally takes up to two days.' : ''}
            </p>
          </div>
        ) : showStrictReadOnly && !docsError && !isLoadingDocs ? (
          <div className="upload-disabled-strip" role="note">
            <LockIcon />
            <span>Use a local workspace to upload files.</span>
          </div>
        ) : null}

        {isSandboxMode ? (
          <div className="sandbox-info-strip" role="status" aria-live="polite">
            <span className="sandbox-info-text">{sandboxMetaParts.join(' · ')}</span>
            {onResetSandbox ? (
              confirmWipeSandbox ? (
                <span className="sandbox-wipe-confirm">
                  <span className="sandbox-wipe-prompt">Wipe?</span>
                  <button
                    type="button"
                    className="kumo-btn kumo-btn-danger-ghost kumo-btn-xs"
                    disabled={isResettingSandbox}
                    onClick={handleConfirmWipeSandbox}
                  >
                    {isResettingSandbox ? 'Wiping…' : 'Confirm'}
                  </button>
                  <button
                    type="button"
                    className="kumo-btn kumo-btn-ghost kumo-btn-xs"
                    disabled={isResettingSandbox}
                    onClick={() => setConfirmWipeSandbox(false)}
                  >
                    Cancel
                  </button>
                </span>
              ) : (
                <button
                  type="button"
                  className="inline-link-btn inline-link-btn-danger"
                  disabled={isResettingSandbox}
                  onClick={() => setConfirmWipeSandbox(true)}
                >
                  Wipe
                </button>
              )
            ) : null}
          </div>
        ) : null}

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
            width="15"
            height="15"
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
            <button type="button" className="kumo-btn kumo-btn-secondary kumo-btn-sm" onClick={onRetryLoad}>
              {retryLoadLabel}
            </button>
          </div>
        ) : isLoadingDocs && documents.length === 0 ? (
          <p className="library-empty">Loading documents…</p>
        ) : documents.length === 0 ? (
          <p className="library-empty">
            No documents yet.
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
                      aria-label={`${doc.filename}: include in search`}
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
                        <p className="doc-meta-line">{metaParts.join(' · ')}</p>
                      ) : null}
                      {doc.status === 'failed' && doc.error_message ? (
                        <p className="doc-error-text">{doc.error_message}</p>
                      ) : null}
                    </div>
                  </div>

                  {allowMutations ? (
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
                              disabled={isBusy}
                              onClick={() => handleRetry(doc.id)}
                            >
                              {isBusy
                                ? 'Working…'
                                : doc.status === 'failed'
                                  ? 'Retry'
                                  : 'Reindex'}
                            </button>
                          ) : null}
                          <button
                            type="button"
                            className="inline-link-btn inline-link-btn-danger"
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteId(doc.id)}
                          >
                            Delete
                          </button>
                        </>
                      )}
                    </div>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {sampleActionLabel ? (
        <div className="library-footer">
          <p className="library-footer-label">Sample collection</p>
          <button
            type="button"
            className="kumo-btn kumo-btn-secondary kumo-btn-sm sample-load-btn"
            disabled={isLoadingSample}
            onClick={onLoadSample}
          >
            {isLoadingSample ? 'Loading HarborDesk sample…' : sampleActionLabel}
          </button>
        </div>
      ) : null}
    </>
  );
}

export function LibrarySidebar({
  isDesktop,
  isOpen,
  width = DEFAULT_LIBRARY_WIDTH,
  onResize,
  onOpen,
  onClose,
  ...props
}) {
  const closeButtonRef = useRef(null);
  const drawerRef = useRef(null);
  const uploadsEnabled = typeof props.canUpload === 'boolean'
    ? props.canUpload
    : props.config?.uploads_enabled !== false;
  const docCount = props.documents?.length ?? 0;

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
        const focusable = [...drawerRef.current.querySelectorAll(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex="0"]',
        )].filter((element) => element.getClientRects().length > 0);
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (
          event.shiftKey &&
          (document.activeElement === first || !drawerRef.current.contains(document.activeElement))
        ) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && (document.activeElement === last
            || !drawerRef.current.contains(document.activeElement))) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isDesktop, isOpen, onClose]);

  if (isDesktop) {
    if (!isOpen) {
      return (
        <aside className="library-collapsed-rail" aria-label="Document library collapsed rail">
          <button
            type="button"
            className="collapsed-rail-tab"
            aria-expanded="false"
            aria-label={`Open document library (${docCount} ${docCount === 1 ? 'document' : 'documents'})`}
            title={`Open Document Library (${docCount})`}
            onClick={onOpen}
          >
            <RailDocsIcon />
            <span className="collapsed-rail-count">{docCount}</span>
            <span className="collapsed-rail-label">Docs</span>
            <span className="collapsed-rail-footer-icon" aria-hidden="true">
              {uploadsEnabled ? <UploadSmallIcon /> : <LockIcon />}
            </span>
          </button>
        </aside>
      );
    }

    return (
      <aside
        className="library-rail"
        style={{ width: `${width}px`, flexBasis: `${width}px` }}
        aria-labelledby="library-panel-title"
      >
        <LibraryBody
          {...props}
          showCloseButton
          closeLabel="Collapse document library"
          closeText="Close"
          onClose={onClose}
        />
        <ResizeHandle
          side="left"
          label="Resize document library"
          value={width}
          min={MIN_LIBRARY_WIDTH}
          max={MAX_LIBRARY_WIDTH}
          defaultValue={DEFAULT_LIBRARY_WIDTH}
          onChange={onResize}
        />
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
