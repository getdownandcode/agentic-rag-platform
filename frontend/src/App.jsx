import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AuthGate } from './components/AuthGate.jsx';
import { Composer } from './components/Composer.jsx';
import { EmptyState } from './components/EmptyState.jsx';
import { Header } from './components/Header.jsx';
import { LibrarySidebar } from './components/LibrarySidebar.jsx';
import { MessageTurn } from './components/MessageTurn.jsx';
import { SourcesPanel } from './components/SourcesPanel.jsx';
import {
  authLogout,
  authMe,
  createWorkspace,
  deleteConversation,
  deleteDocument,
  getConfig,
  getConversation,
  listConversations,
  listDocuments,
  listWorkspaces,
  loadHarborDeskSample,
  resetSandbox,
  retryDocument,
  updateConversation,
  uploadDocument,
} from './lib/api.js';
import {
  clearAllConversationStorage,
  clearWorkspaceConversationStorage,
  createConversationId,
  deleteSampleConversation,
  filterReadyDocumentIds,
  mapMessagesToTurns,
  readActiveConversationId,
  readSampleConversationState,
  renameSampleConversation,
  upsertSampleConversationTurn,
  writeActiveConversationId,
  writeSampleConversationState,
} from './lib/conversations.js';
import {
  DEFAULT_CONFIG,
  HARBORDESK_SAMPLE_WORKSPACE_ID,
  MAX_QUESTION_LENGTH,
  POLL_INTERVAL_MS,
} from './lib/constants.js';
import { isIndexingStatus } from './lib/format.js';
import {
  DEFAULT_LIBRARY_WIDTH,
  DEFAULT_VIEWER_WIDTH,
  LIBRARY_OPEN_KEY,
  LIBRARY_WIDTH_KEY,
  MAX_LIBRARY_WIDTH,
  MAX_VIEWER_WIDTH,
  MIN_LIBRARY_WIDTH,
  MIN_VIEWER_WIDTH,
  VIEWER_WIDTH_KEY,
  hasSampleCollection,
  canAskWorkspace,
  updateWorkspaceDraft,
  workspaceDraft,
  readStoredBoolean,
  readStoredWidth,
  writeStoredValue,
} from './lib/layout.js';
import { ChatRequestError, sameDocumentIds, streamChat } from './lib/sse.js';

const DESKTOP_MEDIA_QUERY = '(min-width: 1120px)';
const NO_DOCUMENTS = [];
const NO_CONVERSATIONS = [];
const MAX_CLIENT_HISTORY_TURNS = 6;

function getBrowserStorage() {
  if (typeof window === 'undefined') {
    return null;
  }
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function useIsDesktop() {
  const [isDesktop, setIsDesktop] = useState(() => {
    if (typeof window === 'undefined' || !window.matchMedia) {
      return true;
    }
    return window.matchMedia(DESKTOP_MEDIA_QUERY).matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) {
      return undefined;
    }
    const media = window.matchMedia(DESKTOP_MEDIA_QUERY);
    const update = () => setIsDesktop(media.matches);
    update();
    if (typeof media.addEventListener === 'function') {
      media.addEventListener('change', update);
      return () => media.removeEventListener('change', update);
    }
    media.addListener(update);
    return () => media.removeListener(update);
  }, []);

  return isDesktop;
}

export default function App() {
  const isDesktop = useIsDesktop();
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [currentUser, setCurrentUser] = useState(null);
  const [authError, setAuthError] = useState('');
  const [isSigningOut, setIsSigningOut] = useState(false);
  const [workspaces, setWorkspaces] = useState([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState('');
  const [isCreatingWorkspace, setIsCreatingWorkspace] = useState(false);

  const [documentList, setDocumentList] = useState({ workspaceId: '', documents: NO_DOCUMENTS });
  const [isLoadingDocs, setIsLoadingDocs] = useState(false);
  const [isInitializing, setIsInitializing] = useState(true);
  const [docsError, setDocsError] = useState('');
  const [bootstrapError, setBootstrapError] = useState('');
  const [bootstrapAttempt, setBootstrapAttempt] = useState(0);
  const loadError = bootstrapError || docsError;
  const retryLoadLabel = bootstrapError ? 'Retry connection' : 'Retry loading documents';
  const [selectedDocIds, setSelectedDocIds] = useState([]);

  const [isUploading, setIsUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState(null);
  const [isLoadingSample, setIsLoadingSample] = useState(false);
  const [isResettingSandbox, setIsResettingSandbox] = useState(false);
  const [sandboxNowMs, setSandboxNowMs] = useState(() => Date.now());

  const [turnsByWorkspace, setTurnsByWorkspace] = useState({});
  const [conversationsByWorkspace, setConversationsByWorkspace] = useState({});
  const [activeConversationIdByWorkspace, setActiveConversationIdByWorkspace] = useState({});
  const [isLoadingConversations, setIsLoadingConversations] = useState(false);
  const [conversationsError, setConversationsError] = useState('');
  const [draftsByWorkspace, setDraftsByWorkspace] = useState({});
  const question = workspaceDraft(draftsByWorkspace, activeWorkspaceId);
  const setQuestion = useCallback(
    (value) => setDraftsByWorkspace((drafts) => updateWorkspaceDraft(drafts, activeWorkspaceId, value)),
    [activeWorkspaceId],
  );
  const [inputError, setInputError] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [confirmingClearThread, setConfirmingClearThread] = useState(false);

  const [selectedTurnId, setSelectedTurnId] = useState(null);
  const [activeCitationId, setActiveCitationId] = useState(null);
  const [focusRequestToken, setFocusRequestToken] = useState(0);
  const [hasJumpBackTarget, setHasJumpBackTarget] = useState(false);

  const [desktopLibraryOpen, setDesktopLibraryOpen] = useState(() =>
    readStoredBoolean(getBrowserStorage(), LIBRARY_OPEN_KEY, true),
  );
  const [mobileLibraryOpen, setMobileLibraryOpen] = useState(false);
  const [libraryWidth, setLibraryWidth] = useState(() =>
    readStoredWidth(
      getBrowserStorage(),
      LIBRARY_WIDTH_KEY,
      MIN_LIBRARY_WIDTH,
      MAX_LIBRARY_WIDTH,
      DEFAULT_LIBRARY_WIDTH,
    ),
  );
  const [viewerWidth, setViewerWidth] = useState(() =>
    readStoredWidth(
      getBrowserStorage(),
      VIEWER_WIDTH_KEY,
      MIN_VIEWER_WIDTH,
      MAX_VIEWER_WIDTH,
      DEFAULT_VIEWER_WIDTH,
    ),
  );
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [announcement, setAnnouncement] = useState('');

  const libraryOpen = isDesktop ? desktopLibraryOpen : mobileLibraryOpen;

  const setLibraryOpenState = useCallback(
    (next) => {
      if (isDesktop) {
        setDesktopLibraryOpen((current) => {
          const resolved = typeof next === 'function' ? next(current) : next;
          writeStoredValue(getBrowserStorage(), LIBRARY_OPEN_KEY, resolved);
          return resolved;
        });
      } else {
        setMobileLibraryOpen(next);
      }
    },
    [isDesktop],
  );

  const handleLibraryResize = useCallback((nextWidth) => {
    setLibraryWidth(nextWidth);
    writeStoredValue(getBrowserStorage(), LIBRARY_WIDTH_KEY, nextWidth);
  }, []);

  const handleViewerResize = useCallback((nextWidth) => {
    setViewerWidth(nextWidth);
    writeStoredValue(getBrowserStorage(), VIEWER_WIDTH_KEY, nextWidth);
  }, []);

  const abortControllerRef = useRef(null);
  const followUpRef = useRef(null);
  const conversationIdsRef = useRef({});
  const documentRequestRef = useRef(0);
  const conversationRequestRef = useRef(0);
  const pendingConversationDeletesRef = useRef(new Set());
  const workspaceRequestRef = useRef(0);
  const expiryCheckRef = useRef('');
  const nextIdRef = useRef(1);
  const inputRef = useRef(null);
  const threadEndRef = useRef(null);
  const lastTriggerRef = useRef(null);
  const libraryTriggerRef = useRef(null);
  const mountedRef = useRef(true);
  const activeWorkspaceRef = useRef('');
  const workspacesRef = useRef([]);
  const configRef = useRef(config);
  const preserveUploadMessageRef = useRef(false);

  activeWorkspaceRef.current = activeWorkspaceId;
  workspacesRef.current = workspaces;
  configRef.current = config;

  const documents = documentList.workspaceId === activeWorkspaceId ? documentList.documents : NO_DOCUMENTS;
  const conversations = activeWorkspaceId
    ? conversationsByWorkspace[activeWorkspaceId] || NO_CONVERSATIONS
    : NO_CONVERSATIONS;
  const activeConversationId = activeWorkspaceId
    ? activeConversationIdByWorkspace[activeWorkspaceId] || ''
    : '';

  const turns = useMemo(
    () => (activeWorkspaceId ? turnsByWorkspace[activeWorkspaceId] || [] : []),
    [turnsByWorkspace, activeWorkspaceId],
  );

  const readyDocs = useMemo(
    () => documents.filter((doc) => doc.status === 'ready'),
    [documents],
  );

  const activeWorkspace = useMemo(
    () => workspaces.find((ws) => ws.id === activeWorkspaceId) ?? null,
    [workspaces, activeWorkspaceId],
  );

  const isSandboxMode = Boolean(config?.sandbox_mode);

  const sandboxWorkspace = useMemo(
    () => workspaces.find((ws) => ws.is_sandbox) ?? null,
    [workspaces],
  );

  const sandboxExpiry = Date.parse(sandboxWorkspace?.expires_at ?? '');
  const sandboxExpired = Number.isFinite(sandboxExpiry) && sandboxNowMs >= sandboxExpiry;
  const activeSandboxExpired = Boolean(activeWorkspace?.is_sandbox && sandboxExpired);
  const canUpload = !isInitializing && !loadError && Boolean(
    (config?.uploads_enabled !== false && activeWorkspace && !activeWorkspace.is_sample && !activeSandboxExpired) ||
      (isSandboxMode && sandboxWorkspace && !sandboxExpired),
  );

  const isReadOnlyActive = Boolean(
    activeWorkspace?.is_sample || (!config?.uploads_enabled && !isSandboxMode),
  );

  const sampleWorkspace = workspaces.find((ws) => ws.id === HARBORDESK_SAMPLE_WORKSPACE_ID && ws.is_sample);
  const hasHarborDeskSample = hasSampleCollection(activeWorkspace, documents);
  const canOpenSample = Boolean(sampleWorkspace && sampleWorkspace.id !== activeWorkspaceId);
  const canLoadSample = Boolean(
    activeWorkspace && documentList.workspaceId === activeWorkspaceId &&
      !isSandboxMode && !isReadOnlyActive && !isLoadingDocs &&
      config?.sample_enabled !== false && !hasHarborDeskSample,
  );
  const sampleActionLabel = canOpenSample
    ? 'Open HarborDesk sample'
    : canLoadSample
      ? 'Load HarborDesk sample'
      : '';

  const selectedReadyDocs = useMemo(() => {
    const selectedSet = new Set(selectedDocIds);
    return readyDocs.filter((doc) => selectedSet.has(doc.id));
  }, [readyDocs, selectedDocIds]);

  const currentRequestDocIds = (selectedReadyDocs.length ? selectedReadyDocs : readyDocs).map((doc) => doc.id);
  const scopeKey = JSON.stringify([
    activeWorkspaceId,
    selectedReadyDocs.map((doc) => doc.id).sort(),
    [...currentRequestDocIds].sort(),
  ]);
  // A new token on each scope change prevents reuse even after switching away and back.
  const contextScopeToken = useMemo(() => Symbol('chat-scope'), [scopeKey]);

  const loadingDocuments = isInitializing || isLoadingDocs
    || Boolean(activeWorkspaceId && documentList.workspaceId !== activeWorkspaceId && !docsError);
  const canAsk = canAskWorkspace({
    workspaceId: activeWorkspaceId, inventoryWorkspaceId: documentList.workspaceId,
    readyCount: readyDocs.length, loading: loadingDocuments || isLoadingConversations || Boolean(loadError),
    resetting: isResettingSandbox || activeSandboxExpired,
  });

  const hasActiveIndexing = useMemo(
    () => documents.some((doc) => isIndexingStatus(doc.status)),
    [documents],
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortControllerRef.current?.abort();
    };
  }, []);

  const prevIsDesktopRef = useRef(isDesktop);
  useEffect(() => {
    if (prevIsDesktopRef.current && !isDesktop) {
      setMobileLibraryOpen(false);
      setSourcesOpen(false);
    }
    prevIsDesktopRef.current = isDesktop;
  }, [isDesktop]);

  const clearSessionState = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    documentRequestRef.current += 1;
    conversationRequestRef.current += 1;
    workspaceRequestRef.current += 1;
    activeWorkspaceRef.current = '';
    workspacesRef.current = [];
    conversationIdsRef.current = {};
    followUpRef.current = null;
    lastTriggerRef.current = null;
    clearAllConversationStorage(getBrowserStorage());
    setIsStreaming(false);
    setWorkspaces([]);
    setActiveWorkspaceId('');
    setDocumentList({ workspaceId: '', documents: NO_DOCUMENTS });
    setSelectedDocIds([]);
    setTurnsByWorkspace({});
    setConversationsByWorkspace({});
    setActiveConversationIdByWorkspace({});
    setDraftsByWorkspace({});
    setDocsError('');
    setConversationsError('');
    setUploadMessage(null);
    setInputError('');
    setSelectedTurnId(null);
    setActiveCitationId(null);
    setHasJumpBackTarget(false);
    setSourcesOpen(false);
    setConfirmingClearThread(false);
  }, []);

  const handleUnauthorized = useCallback(
    (message = 'Your session expired. Sign in again to continue.') => {
      if (!configRef.current?.auth_enabled) {
        return false;
      }
      clearSessionState();
      setCurrentUser(null);
      setAuthError(message);
      return true;
    },
    [clearSessionState],
  );

  const refreshWorkspaces = useCallback(
    async (preferredId = '') => {
      const request = ++workspaceRequestRef.current;
      try {
        const data = await listWorkspaces();
        if (!mountedRef.current || workspaceRequestRef.current !== request) return null;
        const list = Array.isArray(data?.workspaces) ? data.workspaces : [];
        setWorkspaces(list);
        if (preferredId && list.some((ws) => ws.id === preferredId)) {
          setActiveWorkspaceId(preferredId);
          return list;
        }
        const nextId =
          (data?.default_workspace_id && list.some((ws) => ws.id === data.default_workspace_id)
            ? data.default_workspace_id
            : list[0]?.id) || '';
        setActiveWorkspaceId((current) => {
          if (current && list.some((ws) => ws.id === current)) {
            return current;
          }
          return nextId;
        });
        return list;
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) {
          return null;
        }
        throw error;
      }
    },
    [handleUnauthorized],
  );

  const refreshDocuments = useCallback(
    async (workspaceId, { silent = false } = {}) => {
      if (workspaceId && activeWorkspaceRef.current !== workspaceId) return [];
      const requestId = ++documentRequestRef.current;
      const isCurrent = () =>
        mountedRef.current &&
        activeWorkspaceRef.current === workspaceId &&
        documentRequestRef.current === requestId;
      if (!workspaceId) {
        setDocumentList({ workspaceId: '', documents: NO_DOCUMENTS });
        setDocsError('');
        return [];
      }
      if (!silent) {
        setIsLoadingDocs(true);
        setDocsError('');
      }
      try {
        const data = await listDocuments(workspaceId);
        if (!isCurrent()) {
          return [];
        }
        const nextDocs = Array.isArray(data?.documents) ? data.documents : [];
        setDocumentList({ workspaceId, documents: nextDocs });
        setDocsError('');
        // Drop selected IDs that no longer exist or are no longer ready.
        const readySet = new Set(
          nextDocs.filter((doc) => doc.status === 'ready').map((doc) => doc.id),
        );
        setSelectedDocIds((prev) => {
          const filtered = prev.filter((id) => readySet.has(id));
          return filtered.length === prev.length ? prev : filtered;
        });
        // Keep workspace document count in sync in header dropdown.
        setWorkspaces((prev) =>
          prev.map((ws) =>
            ws.id === workspaceId ? { ...ws, document_count: nextDocs.length } : ws,
          ),
        );
        return nextDocs;
      } catch (error) {
        if (!isCurrent()) {
          return [];
        }
        if (error?.status === 401 && handleUnauthorized()) {
          return [];
        }
        setDocsError(error?.message || 'Unable to load workspace documents.');
        return [];
      } finally {
        if (isCurrent()) {
          setIsLoadingDocs(false);
        }
      }
    },
    [handleUnauthorized],
  );

  // Config, optional auth check, and workspace discovery must succeed. Do not silently
  // fall back to misleading provider/upload settings after an API error.
  useEffect(() => {
    const controller = new AbortController();
    setIsInitializing(true);
    setBootstrapError('');
    (async () => {
      let authActive = false;
      try {
        const configData = await getConfig({ signal: controller.signal });
        if (controller.signal.aborted || !mountedRef.current) return;
        const nextConfig = { ...DEFAULT_CONFIG, ...configData };
        setConfig(nextConfig);
        authActive = Boolean(nextConfig.auth_enabled);

        if (authActive) {
          try {
            const meData = await authMe({ signal: controller.signal });
            if (controller.signal.aborted || !mountedRef.current) return;
            setCurrentUser(meData?.user ?? null);
          } catch (error) {
            if (controller.signal.aborted || !mountedRef.current) return;
            if (error?.status === 401) {
              setCurrentUser(null);
              setWorkspaces([]);
              setActiveWorkspaceId('');
              return;
            }
            throw error;
          }
        } else {
          setCurrentUser(null);
        }

        const wsData = await listWorkspaces({ signal: controller.signal });
        if (controller.signal.aborted || !mountedRef.current) return;
        const list = wsData.workspaces;
        setWorkspaces(list);
        const initialId =
          (wsData.default_workspace_id && list.some((ws) => ws.id === wsData.default_workspace_id)
            ? wsData.default_workspace_id
            : list[0]?.id) || '';
        setActiveWorkspaceId(initialId);
      } catch (error) {
        if (!controller.signal.aborted && mountedRef.current) {
          if (authActive && error?.status === 401) {
            setCurrentUser(null);
            setWorkspaces([]);
            setActiveWorkspaceId('');
            return;
          }
          setBootstrapError(error?.message || 'Unable to connect to the backend API.');
        }
      } finally {
        if (!controller.signal.aborted && mountedRef.current) setIsInitializing(false);
      }
    })();
    return () => controller.abort();
  }, [bootstrapAttempt]);

  const handleAuthenticated = useCallback(
    async (user) => {
      clearSessionState();
      setAuthError('');
      setBootstrapError('');
      setCurrentUser(user);
      setIsInitializing(true);
      try {
        await refreshWorkspaces();
      } catch (error) {
        if (mountedRef.current && error?.status !== 401) {
          setBootstrapError(error?.message || 'Unable to load your workspaces.');
        }
      } finally {
        if (mountedRef.current) {
          setIsInitializing(false);
        }
      }
    },
    [clearSessionState, refreshWorkspaces],
  );

  const handleLogout = useCallback(async () => {
    setIsSigningOut(true);
    clearSessionState();
    try {
      await authLogout();
    } catch {
      // Clear local session state even if the network request fails.
    } finally {
      if (mountedRef.current) {
        setCurrentUser(null);
        setAuthError('');
        setIsSigningOut(false);
      }
    }
  }, [clearSessionState]);

  const handleRetryLoad = useCallback(() => {
    setInputError('');
    if (bootstrapError || !activeWorkspaceId) {
      setIsInitializing(true);
      setBootstrapError('');
      setBootstrapAttempt((attempt) => attempt + 1);
    } else {
      void refreshDocuments(activeWorkspaceId);
    }
  }, [bootstrapError, activeWorkspaceId, refreshDocuments]);

  const isWorkspaceReadOnly = useCallback(
    (workspaceId) => {
      const ws = workspacesRef.current.find((item) => item.id === workspaceId) ?? null;
      return Boolean(
        ws?.is_sample ||
          (workspaceId === HARBORDESK_SAMPLE_WORKSPACE_ID && !config?.uploads_enabled) ||
          (!config?.uploads_enabled && !isSandboxMode),
      );
    },
    [config?.uploads_enabled, isSandboxMode],
  );

  const applyRestoredConversation = useCallback((workspaceId, conv, messages, docs) => {
    const ready = Array.isArray(docs) ? docs.filter((doc) => doc.status === 'ready') : [];
    const restoredTurns = mapMessagesToTurns(messages, docs);
    const restoredDocIds = filterReadyDocumentIds(conv?.selected_document_ids, ready);
    conversationIdsRef.current[workspaceId] = conv.id;
    setActiveConversationIdByWorkspace((prev) => ({ ...prev, [workspaceId]: conv.id }));
    writeActiveConversationId(getBrowserStorage(), workspaceId, conv.id);
    setTurnsByWorkspace((prev) => ({ ...prev, [workspaceId]: restoredTurns }));
    setSelectedDocIds(restoredDocIds);
    const lastTurn = restoredTurns[restoredTurns.length - 1] ?? null;
    setSelectedTurnId(lastTurn?.id ?? null);
    setActiveCitationId(lastTurn?.citations?.[0]?.id ?? null);
    setHasJumpBackTarget(false);
    setSourcesOpen(false);
    if (
      lastTurn &&
      lastTurn.answerMode !== 'extractive' &&
      lastTurn.answerModel &&
      lastTurn.answerProvider &&
      lastTurn.citations.length > 0 &&
      lastTurn.requestDocIds.length > 0 &&
      sameDocumentIds(lastTurn.requestDocIds, restoredDocIds.length ? restoredDocIds : ready.map((d) => d.id))
    ) {
      followUpRef.current = {
        token: null,
        context: {
          question: lastTurn.question,
          workspaceId,
          documentIds: lastTurn.requestDocIds,
        },
        scopeDocIds: lastTurn.requestDocIds,
      };
    } else {
      followUpRef.current = null;
    }
  }, []);

  // Fetch documents and saved conversations when active workspace changes.
  useEffect(() => {
    if (!activeWorkspaceId) {
      return;
    }
    setSelectedDocIds([]);
    if (preserveUploadMessageRef.current) {
      preserveUploadMessageRef.current = false;
    } else {
      setUploadMessage(null);
    }
    setConfirmingClearThread(false);
    setSelectedTurnId(null);
    setActiveCitationId(null);
    setHasJumpBackTarget(false);
    setInputError('');
    setConversationsError('');
    lastTriggerRef.current = null;
    followUpRef.current = null;

    const wid = activeWorkspaceId;
    const requestId = ++conversationRequestRef.current;
    const isCurrentConvLoad = () =>
      mountedRef.current &&
      activeWorkspaceRef.current === wid &&
      conversationRequestRef.current === requestId;

    const docsPromise = refreshDocuments(wid);
    const readOnly = isWorkspaceReadOnly(wid);

    if (readOnly) {
      setIsLoadingConversations(false);
      void docsPromise.then((docs) => {
        if (!isCurrentConvLoad()) return;
        const sampleState = readSampleConversationState(getBrowserStorage());
        setConversationsByWorkspace((prev) => ({ ...prev, [wid]: sampleState.conversations }));
        const storedId = readActiveConversationId(getBrowserStorage(), wid);
        const targetConv =
          sampleState.conversations.find((item) => item.id === storedId) ||
          sampleState.conversations.find((item) => item.id === sampleState.activeId) ||
          sampleState.conversations[0] ||
          null;
        if (targetConv) {
          applyRestoredConversation(wid, targetConv, sampleState.messagesById[targetConv.id] || [], docs);
        } else {
          const freshId = createConversationId();
          conversationIdsRef.current[wid] = freshId;
          setActiveConversationIdByWorkspace((prev) => ({ ...prev, [wid]: freshId }));
          clearWorkspaceConversationStorage(getBrowserStorage(), wid);
        }
      });
      return;
    }

    setIsLoadingConversations(true);
    void (async () => {
      try {
        const [docsResult, convListResult] = await Promise.allSettled([
          docsPromise,
          listConversations(wid),
        ]);
        if (!isCurrentConvLoad()) return;
        const docs = docsResult.status === 'fulfilled' ? docsResult.value : [];
        if (convListResult.status === 'rejected') {
          if (convListResult.reason?.status === 401 && handleUnauthorized()) {
            return;
          }
          setConversationsError(convListResult.reason?.message || 'Unable to load saved chats.');
          return;
        }
        const convList = Array.isArray(convListResult.value?.conversations)
          ? convListResult.value.conversations
          : [];
        setConversationsByWorkspace((prev) => ({ ...prev, [wid]: convList }));
        const storedId = readActiveConversationId(getBrowserStorage(), wid);
        const targetConv = convList.find((item) => item.id === storedId) || convList[0] || null;
        if (targetConv) {
          try {
            const detail = await getConversation(wid, targetConv.id);
            if (!isCurrentConvLoad()) return;
            applyRestoredConversation(wid, detail.conversation, detail.messages, docs);
          } catch (error) {
            if (!isCurrentConvLoad()) return;
            if (error?.status === 401 && handleUnauthorized()) return;
            setConversationsError(error?.message || 'Unable to restore saved conversation.');
          }
        } else {
          const freshId = createConversationId();
          conversationIdsRef.current[wid] = freshId;
          setActiveConversationIdByWorkspace((prev) => ({ ...prev, [wid]: freshId }));
          clearWorkspaceConversationStorage(getBrowserStorage(), wid);
        }
      } finally {
        if (isCurrentConvLoad()) {
          setIsLoadingConversations(false);
        }
      }
    })();
  }, [
    activeWorkspaceId,
    applyRestoredConversation,
    handleUnauthorized,
    isWorkspaceReadOnly,
    refreshDocuments,
  ]);

  // Refresh sandbox remaining time every 30 seconds while active.
  useEffect(() => {
    if (!isSandboxMode || !sandboxWorkspace?.expires_at) {
      return undefined;
    }
    setSandboxNowMs(Date.now());
    const timer = window.setInterval(() => {
      setSandboxNowMs(Date.now());
    }, 30_000);
    return () => window.clearInterval(timer);
  }, [isSandboxMode, sandboxWorkspace?.expires_at]);

  // Auto-poll while any document is queued or indexing.
  useEffect(() => {
    if (!activeWorkspaceId || !hasActiveIndexing) {
      return undefined;
    }
    const timer = window.setInterval(() => {
      void refreshDocuments(activeWorkspaceId, { silent: true });
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [activeWorkspaceId, hasActiveIndexing, refreshDocuments]);

  // Clear transient upload/indexing notices once no document is queued or indexing.
  useEffect(() => {
    if (
      uploadMessage &&
      uploadMessage.tone !== 'error' &&
      uploadMessage.autoClearOnIdle &&
      !isUploading &&
      !hasActiveIndexing
    ) {
      setUploadMessage(null);
    }
  }, [uploadMessage, isUploading, hasActiveIndexing]);

  const updateTurn = useCallback((workspaceId, turnId, updater) => {
    if (!mountedRef.current) {
      return;
    }
    setTurnsByWorkspace((prev) => {
      const existing = prev[workspaceId] || [];
      return {
        ...prev,
        [workspaceId]: existing.map((turn) => (turn.id === turnId ? updater(turn) : turn)),
      };
    });
  }, []);

  const scrollThreadToBottom = useCallback(() => {
    if (!threadEndRef.current) {
      return;
    }
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    threadEndRef.current.scrollIntoView({
      block: 'end',
      behavior: prefersReduced ? 'auto' : 'smooth',
    });
  }, []);

  const handleStop = useCallback(() => {
    if (!abortControllerRef.current) {
      return;
    }
    abortControllerRef.current.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
    setAnnouncement('Stopped before completion.');
  }, []);

  // The server owns the sandbox expiry. Once an advertised deadline passes, refresh
  // once to distinguish a renewed session from an expired one, and clear old private UI state.
  useEffect(() => {
    if (!sandboxExpired || !sandboxWorkspace?.id) return;
    const expiredId = sandboxWorkspace.id;
    const key = `${expiredId}:${sandboxWorkspace.expires_at}`;
    if (expiryCheckRef.current === key) return;
    expiryCheckRef.current = key;
    if (activeWorkspaceRef.current === expiredId) handleStop();
    void refreshWorkspaces().then((list) => {
      if (!list) return;
      const current = list.find((ws) => ws.id === expiredId);
      const stillValid = current && Date.parse(current.expires_at ?? '') > Date.now();
      if (stillValid) return;
      setTurnsByWorkspace((prev) => {
        const next = { ...prev };
        delete next[expiredId];
        return next;
      });
      setConversationsByWorkspace((prev) => {
        const next = { ...prev };
        delete next[expiredId];
        return next;
      });
      setActiveConversationIdByWorkspace((prev) => {
        const next = { ...prev };
        delete next[expiredId];
        return next;
      });
      clearWorkspaceConversationStorage(getBrowserStorage(), expiredId);
      setDraftsByWorkspace((prev) => updateWorkspaceDraft(prev, expiredId, ''));
      if (followUpRef.current?.context?.workspaceId === expiredId) followUpRef.current = null;
      delete conversationIdsRef.current[expiredId];
      setDocumentList((prev) => prev.workspaceId === expiredId
        ? { workspaceId: expiredId, documents: NO_DOCUMENTS } : prev);
      if (activeWorkspaceRef.current === expiredId) {
        setSelectedDocIds([]);
        setSelectedTurnId(null);
        setActiveCitationId(null);
        setSourcesOpen(false);
      }
      setAnnouncement('Temporary sandbox expired.');
    }).catch(() => {
      if (activeWorkspaceRef.current === expiredId) setInputError('Sandbox expired. Reload to start a new session.');
    });
  }, [sandboxExpired, sandboxWorkspace?.id, sandboxWorkspace?.expires_at, refreshWorkspaces, handleStop]);

  const handleSelectWorkspace = useCallback(
    (nextWorkspaceId) => {
      if (!nextWorkspaceId || nextWorkspaceId === activeWorkspaceId) {
        return;
      }
      handleStop();
      setIsStreaming(false);
      setInputError('');
      setActiveWorkspaceId(nextWorkspaceId);
    },
    [activeWorkspaceId, handleStop],
  );

  const handleCreateWorkspace = useCallback(
    async (name) => {
      setIsCreatingWorkspace(true);
      try {
        const result = await createWorkspace(name);
        const created = result?.workspace;
        if (created?.id) {
          handleStop();
          setIsStreaming(false);
          await refreshWorkspaces(created.id);
          setAnnouncement(`Created workspace ${created.name}.`);
          return created;
        }
        return null;
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) {
          return null;
        }
        setAnnouncement(error?.message || 'Failed to create workspace.');
        return null;
      } finally {
        if (mountedRef.current) {
          setIsCreatingWorkspace(false);
        }
      }
    },
    [handleStop, handleUnauthorized, refreshWorkspaces],
  );

  const handleUploadFiles = useCallback(
    async (files, { skippedCount = 0 } = {}) => {
      const targetWorkspaceId =
        isSandboxMode && activeWorkspace?.is_sample && sandboxWorkspace?.id
          ? sandboxWorkspace.id
          : activeWorkspaceId;
      if (!targetWorkspaceId) {
        return;
      }
      if (!files || files.length === 0) {
        if (skippedCount > 0) {
          setUploadMessage({
            tone: 'neutral',
            text: `No supported files found (${skippedCount} unsupported skipped).`,
          });
        }
        return;
      }

      if (targetWorkspaceId !== activeWorkspaceId) {
        handleStop();
        setIsStreaming(false);
        setInputError('');
        preserveUploadMessageRef.current = true;
        activeWorkspaceRef.current = targetWorkspaceId;
        setActiveWorkspaceId(targetWorkspaceId);
      }

      setIsUploading(true);
      setUploadMessage(null);
      let uploaded = 0;
      let duplicates = 0;
      let lastError = '';

      for (const file of files) {
        try {
          const result = await uploadDocument(targetWorkspaceId, file);
          if (result.duplicate) {
            duplicates += 1;
          } else {
            uploaded += 1;
          }
        } catch (error) {
          if (error?.status === 401 && handleUnauthorized()) {
            if (mountedRef.current) {
              setIsUploading(false);
            }
            return;
          }
          lastError = error?.message || `Failed to upload ${file.name}.`;
        }
      }

      await refreshDocuments(targetWorkspaceId, { silent: true });
      if (isSandboxMode && (uploaded || duplicates)) await refreshWorkspaces().catch(() => null);

      if (!mountedRef.current) return;
      setIsUploading(false);
      // A completed private-workspace upload must not surface details in another workspace.
      if (activeWorkspaceRef.current !== targetWorkspaceId) return;

      const skippedSuffix =
        skippedCount > 0 ? `, ${skippedCount} unsupported skipped` : '';

      if (lastError && uploaded === 0 && duplicates === 0) {
        setUploadMessage({ tone: 'error', text: `${lastError}${skippedSuffix}` });
      } else if (lastError) {
        setUploadMessage({
          tone: 'error',
          text: `Uploaded ${uploaded}${skippedSuffix}. Error: ${lastError}`,
        });
      } else if (duplicates > 0 && uploaded === 0) {
        setUploadMessage({
          tone: 'neutral',
          text:
            (duplicates === 1
              ? 'File already exists in this workspace'
              : `${duplicates} files already exist in this workspace`) +
            `${skippedSuffix}.`,
        });
      } else {
        const parts = [`Uploaded ${uploaded} ${uploaded === 1 ? 'file' : 'files'}`];
        if (duplicates > 0) {
          parts.push(`${duplicates} duplicate skipped`);
        }
        if (skippedCount > 0) {
          parts.push(`${skippedCount} unsupported skipped`);
        }
        setUploadMessage({
          tone: 'neutral',
          text: `${parts.join(', ')}. Indexing started.`,
          autoClearOnIdle: true,
        });
      }
      setAnnouncement('Document upload complete.');
    },
    [
      activeWorkspace?.is_sample,
      activeWorkspaceId,
      handleStop,
      isSandboxMode,
      refreshDocuments,
      refreshWorkspaces,
      sandboxWorkspace?.id,
    ],
  );

  const handleResetSandbox = useCallback(async () => {
    setIsResettingSandbox(true);
    try {
      const result = await resetSandbox();
      const targetId = result?.workspace_id || sandboxWorkspace?.id || '';
      if (targetId && [targetId, sandboxWorkspace?.id].includes(activeWorkspaceRef.current)) {
        handleStop();
        setIsStreaming(false);
        setSelectedDocIds([]);
        setSelectedTurnId(null);
        setActiveCitationId(null);
        setHasJumpBackTarget(false);
        setSourcesOpen(false);
        setConfirmingClearThread(false);
      }
      const wipedIds = targetId
        ? new Set([targetId, sandboxWorkspace?.id].filter(Boolean))
        : new Set();
      if (wipedIds.size > 0) {
        setTurnsByWorkspace((prev) => {
          const next = { ...prev };
          for (const id of wipedIds) delete next[id];
          return next;
        });
        setConversationsByWorkspace((prev) => {
          const next = { ...prev };
          for (const id of wipedIds) delete next[id];
          return next;
        });
        setActiveConversationIdByWorkspace((prev) => {
          const next = { ...prev };
          for (const id of wipedIds) delete next[id];
          return next;
        });
        for (const id of wipedIds) {
          clearWorkspaceConversationStorage(getBrowserStorage(), id);
        }
        setDraftsByWorkspace((prev) => {
          const next = { ...prev };
          for (const id of wipedIds) delete next[id];
          return next;
        });
        if (wipedIds.has(followUpRef.current?.context?.workspaceId)) followUpRef.current = null;
        for (const id of wipedIds) delete conversationIdsRef.current[id];
      }
      await refreshWorkspaces(activeWorkspaceRef.current || targetId);
      if (activeWorkspaceRef.current) {
        await refreshDocuments(activeWorkspaceRef.current, { silent: true });
        if (wipedIds.has(activeWorkspaceRef.current)) {
          const freshId = createConversationId();
          conversationIdsRef.current[activeWorkspaceRef.current] = freshId;
          setActiveConversationIdByWorkspace((prev) => ({
            ...prev,
            [activeWorkspaceRef.current]: freshId,
          }));
        }
      }
      setSandboxNowMs(Date.now());
      setUploadMessage({
        tone: 'neutral',
        text: 'Temporary sandbox wiped.',
      });
      setAnnouncement('Temporary sandbox wiped.');
    } catch (error) {
      setUploadMessage({
        tone: 'error',
        text: error?.message || 'Unable to wipe temporary sandbox.',
      });
    } finally {
      if (mountedRef.current) {
        setIsResettingSandbox(false);
      }
    }
  }, [handleStop, refreshDocuments, refreshWorkspaces, sandboxWorkspace?.id]);

  const handleRetryDoc = useCallback(
    async (docId) => {
      if (!activeWorkspaceId) return;
      try {
        await retryDocument(activeWorkspaceId, docId);
        await refreshDocuments(activeWorkspaceId, { silent: true });
        if (isSandboxMode) await refreshWorkspaces().catch(() => null);
        if (activeWorkspaceRef.current === activeWorkspaceId) setAnnouncement('Document queued for reindexing.');
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) return;
        setUploadMessage({
          tone: 'error',
          text: error?.message || 'Unable to reindex document.',
        });
      }
    },
    [activeWorkspaceId, handleUnauthorized, refreshDocuments, refreshWorkspaces, isSandboxMode],
  );

  const handleDeleteDoc = useCallback(
    async (docId) => {
      if (!activeWorkspaceId) return;
      try {
        await deleteDocument(activeWorkspaceId, docId);
        if (activeWorkspaceRef.current === activeWorkspaceId) {
          setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
          setUploadMessage((current) => (current && current.tone !== 'error' ? null : current));
        }
        await refreshDocuments(activeWorkspaceId, { silent: true });
        if (isSandboxMode) await refreshWorkspaces().catch(() => null);
        if (activeWorkspaceRef.current === activeWorkspaceId) setAnnouncement('Document deleted.');
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) return;
        setUploadMessage({
          tone: 'error',
          text: error?.message || 'Unable to delete document.',
        });
      }
    },
    [activeWorkspaceId, handleUnauthorized, refreshDocuments, refreshWorkspaces, isSandboxMode],
  );

  const handleLoadSample = useCallback(async () => {
    if (canOpenSample) {
      handleSelectWorkspace(sampleWorkspace.id);
      return;
    }
    if (!canLoadSample) return;
    setIsLoadingSample(true);
    setUploadMessage(null);
    try {
      const result = await loadHarborDeskSample(activeWorkspaceId);
      await refreshDocuments(activeWorkspaceId, { silent: true });
      if (activeWorkspaceRef.current !== activeWorkspaceId) return;
      const loadedCount = Array.isArray(result?.documents)
        ? result.documents.length
        : Number(result?.loaded) || 0;
      const text = loadedCount > 0
        ? `HarborDesk sample loaded (${loadedCount} ${loadedCount === 1 ? 'document' : 'documents'}).`
        : 'HarborDesk sample already loaded.';
      setUploadMessage({
        tone: 'neutral',
        text,
      });
      setAnnouncement(text);
    } catch (error) {
      if (error?.status === 401 && handleUnauthorized()) return;
      if (activeWorkspaceRef.current !== activeWorkspaceId) return;
      const text = error?.message || 'Unable to load the HarborDesk sample.';
      setUploadMessage({
        tone: 'error',
        text,
      });
      setAnnouncement(text);
    } finally {
      if (mountedRef.current) {
        setIsLoadingSample(false);
      }
    }
  }, [
    activeWorkspaceId,
    canLoadSample,
    canOpenSample,
    handleSelectWorkspace,
    handleUnauthorized,
    refreshDocuments,
    sampleWorkspace,
  ]);

  const handleToggleDoc = useCallback((docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  }, []);

  const handleSelectAllReady = useCallback(() => {
    setSelectedDocIds(readyDocs.map((doc) => doc.id));
  }, [readyDocs]);

  const handleClearSelection = useCallback(() => {
    setSelectedDocIds([]);
  }, []);

  const submitQuestion = useCallback(
    async (rawQuestion, scopeOverride) => {
      const trimmed = typeof rawQuestion === 'string' ? rawQuestion.trim() : '';
      if (!trimmed) {
        setInputError('Enter a question about your documents.');
        inputRef.current?.focus();
        return;
      }
      if (trimmed.length > MAX_QUESTION_LENGTH) {
        setInputError(`Questions must be ${MAX_QUESTION_LENGTH} characters or fewer.`);
        inputRef.current?.focus();
        return;
      }
      if (activeWorkspace?.is_sandbox && Number.isFinite(sandboxExpiry) && Date.now() >= sandboxExpiry) {
        setInputError('Sandbox expired. Reload to start a new session.');
        return;
      }
      // The ref closes the same-render window before React applies loading state.
      if (pendingConversationDeletesRef.current.has(
        JSON.stringify([activeWorkspaceId, conversationIdsRef.current[activeWorkspaceId]]),
      )) {
        setInputError('Wait for the conversation to be deleted.');
        return;
      }
      if (!canAsk) {
        setInputError(loadError ? 'Retry loading the document library before asking a question.'
          : isLoadingConversations ? 'Wait for the saved conversation to load.'
          : loadingDocuments ? 'Wait for the document library to load.'
          : 'Add a ready document before asking a question.');
        return;
      }

      const appliedDocIds =
        scopeOverride && Array.isArray(scopeOverride.documentIds)
          ? scopeOverride.documentIds
          : selectedReadyDocs.map((doc) => doc.id);

      const appliedDocLabels =
        scopeOverride && Array.isArray(scopeOverride.documentLabels)
          ? scopeOverride.documentLabels
          : selectedReadyDocs.map((doc) => doc.filename || doc.title || doc.id);

      const requestDocIds = Array.isArray(scopeOverride?.requestDocIds)
        ? scopeOverride.requestDocIds
        : (appliedDocIds.length ? appliedDocIds : currentRequestDocIds);
      const readyIds = new Set(readyDocs.map((doc) => doc.id));
      if (!requestDocIds.length || requestDocIds.some((id) => !readyIds.has(id))) {
        setInputError('The original document selection is no longer ready. Ask a new question.');
        return;
      }
      abortControllerRef.current?.abort();
      const matchesCurrentScope = sameDocumentIds(requestDocIds, currentRequestDocIds);
      const followUpMatches = Boolean(
        followUpRef.current &&
          (followUpRef.current.token === contextScopeToken ||
            (followUpRef.current.scopeDocIds &&
              sameDocumentIds(followUpRef.current.scopeDocIds, requestDocIds))),
      );
      const previousContext = !matchesCurrentScope ? null : scopeOverride
        ? (scopeOverride.contextScopeToken === contextScopeToken ? scopeOverride.previousContext : null)
        : (followUpMatches ? followUpRef.current.context : null);
      followUpRef.current = null;

      const turnId = `turn-${nextIdRef.current}`;
      nextIdRef.current += 1;
      const targetWorkspaceId = activeWorkspaceId;
      if (!conversationIdsRef.current[targetWorkspaceId]) {
        conversationIdsRef.current[targetWorkspaceId] = createConversationId();
      }
      const conversationId = conversationIdsRef.current[targetWorkspaceId];
      const priorTurns = turnsByWorkspace[targetWorkspaceId] || [];
      const beforeIndex = scopeOverride?.beforeTurnId
        ? priorTurns.findIndex((item) => item.id === scopeOverride.beforeTurnId)
        : -1;
      const candidateTurns = beforeIndex >= 0 ? priorTurns.slice(0, beforeIndex) : priorTurns;
      const history = candidateTurns
        .filter(
          (item) =>
            item.status === 'complete' &&
            !item.error &&
            sameDocumentIds(item.requestDocIds, requestDocIds),
        )
        .slice(-MAX_CLIENT_HISTORY_TURNS)
        .map((item) => {
          const isVerifiedLive =
            item.answerMode !== 'extractive' &&
            Boolean(item.answerModel) &&
            Boolean(item.answerProvider) &&
            Array.isArray(item.citations) &&
            item.citations.length > 0;
          return {
            question: item.question,
            ...(isVerifiedLive && item.answer ? { answer: item.answer } : {}),
            workspaceId: targetWorkspaceId,
            documentIds: requestDocIds,
          };
        });

      const newTurn = {
        id: turnId,
        question: trimmed,
        documentIds: appliedDocIds,
        documentLabels: appliedDocLabels,
        requestDocIds,
        contextScopeToken,
        previousContext,
        status: 'streaming',
        statusMessage: 'Connecting…',
        providerUpdates: [],
        answer: '',
        citations: [],
        tools: [],
        error: null,
      };

      const controller = new AbortController();
      const conversationGeneration = conversationRequestRef.current;
      abortControllerRef.current = controller;
      const isCurrent = () => mountedRef.current && activeWorkspaceRef.current === targetWorkspaceId
        && conversationIdsRef.current[targetWorkspaceId] === conversationId
        && abortControllerRef.current === controller && !controller.signal.aborted;

      setInputError('');
      setQuestion('');
      setTurnsByWorkspace((prev) => ({
        ...prev,
        [targetWorkspaceId]: [...(prev[targetWorkspaceId] || []), newTurn],
      }));
      setSelectedTurnId(turnId);
      setActiveCitationId(null);
      setHasJumpBackTarget(false);
      setIsStreaming(true);
      setAnnouncement('Sending question.');

      requestAnimationFrame(scrollThreadToBottom);

      try {
        const result = await streamChat({
          question: trimmed,
          workspaceId: targetWorkspaceId,
          documentIds: requestDocIds.length > 0 ? requestDocIds : undefined,
          previousContext,
          conversationId,
          history,
          signal: controller.signal,
          onStatus: (message, routing) => {
            if (!isCurrent()) return;
            updateTurn(targetWorkspaceId, turnId, (turn) => ({
              ...turn,
              statusMessage: message,
              providerUpdates: routing
                ? [...turn.providerUpdates, { message, phase: routing.phase }].slice(-50)
                : turn.providerUpdates,
            }));
          },
          onAnswer: ({
            answer,
            answerModel,
            answerProvider,
            answerMode,
            conversationId: responseConversationId,
            citations,
            tools,
          }) => {
            // A stopped, deleted, or replaced chat must not be persisted by a late event.
            if (!isCurrent()) return;
            const resolvedConvId = responseConversationId || conversationId;
            if (resolvedConvId && isCurrent()) {
              conversationIdsRef.current[targetWorkspaceId] = resolvedConvId;
              setActiveConversationIdByWorkspace((prev) => ({
                ...prev,
                [targetWorkspaceId]: resolvedConvId,
              }));
              writeActiveConversationId(getBrowserStorage(), targetWorkspaceId, resolvedConvId);
            }
            if (answerMode !== 'extractive' && matchesCurrentScope && requestDocIds.length && answerModel && answerProvider
                && citations.length > 0 && isCurrent()) {
              followUpRef.current = {
                token: contextScopeToken,
                context: { question: trimmed, workspaceId: targetWorkspaceId, documentIds: requestDocIds },
                scopeDocIds: requestDocIds,
              };
            }
            updateTurn(targetWorkspaceId, turnId, (turn) => ({
              ...turn,
              status: 'complete',
              statusMessage: '',
              answer,
              answerModel,
              answerProvider,
              answerMode,
              citations,
              tools,
              error: null,
            }));
            if (isWorkspaceReadOnly(targetWorkspaceId)) {
              const nextSample = upsertSampleConversationTurn(
                readSampleConversationState(getBrowserStorage()),
                {
                  conversationId: resolvedConvId,
                  question: trimmed,
                  answer,
                  answerModel,
                  answerProvider,
                  answerMode,
                  abstained: false,
                  documentIds: requestDocIds,
                  citations,
                  tools,
                  setActive: isCurrent(),
                },
              );
              writeSampleConversationState(getBrowserStorage(), nextSample);
              if (mountedRef.current) {
                setConversationsByWorkspace((prev) => ({
                  ...prev,
                  [targetWorkspaceId]: nextSample.conversations,
                }));
              }
            } else {
              void listConversations(targetWorkspaceId)
                .then((data) => {
                  if (mountedRef.current &&
                      conversationRequestRef.current === conversationGeneration &&
                      Array.isArray(data?.conversations)) {
                    setConversationsByWorkspace((prev) => ({
                      ...prev,
                      [targetWorkspaceId]: data.conversations,
                    }));
                  }
                })
                .catch(() => null);
            }
            if (isCurrent()) {
              setSelectedTurnId(turnId);
              setActiveCitationId(citations[0]?.id ?? null);
              setAnnouncement(
                answerMode === 'extractive'
                  ? 'Local source fallback ready. All live models were unavailable.'
                  : `Answer ready with ${citations.length} ${citations.length === 1 ? 'source' : 'sources'}.`,
              );
            }
          },
          onError: ({ message }) => {
            if (!isCurrent()) return;
            updateTurn(targetWorkspaceId, turnId, (turn) => ({
              ...turn,
              status: 'error',
              statusMessage: '',
              error: message,
            }));
            if (isCurrent()) setAnnouncement(`Error: ${message}`);
          },
        });

        if (!mountedRef.current) {
          return;
        }

        if (result.outcome === 'aborted') {
          updateTurn(targetWorkspaceId, turnId, (turn) => ({
            ...turn,
            status: turn.answer ? 'complete' : 'aborted',
            statusMessage: '',
          }));
          if (isCurrent()) setAnnouncement('Stopped before completion.');
        }
      } catch (error) {
        if (!mountedRef.current) {
          return;
        }
        if (error?.status === 401 && handleUnauthorized()) {
          return;
        }
        const message =
          error instanceof ChatRequestError
            ? error.message
            : 'An unexpected error occurred while contacting the server.';
        updateTurn(targetWorkspaceId, turnId, (turn) => ({
          ...turn,
          status: 'error',
          statusMessage: '',
          error: message,
        }));
        if (isCurrent()) setAnnouncement(`Error: ${message}`);
      } finally {
        // An older aborted request must never clear a newer request's streaming state.
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          if (mountedRef.current) setIsStreaming(false);
        }
      }
    },
    [activeWorkspaceId, activeWorkspace?.is_sandbox, sandboxExpiry, canAsk, loadError, loadingDocuments, isLoadingConversations, readyDocs, selectedReadyDocs, currentRequestDocIds, contextScopeToken, turnsByWorkspace, scrollThreadToBottom, updateTurn, setQuestion],
  );

  const handleComposerSubmit = useCallback(() => {
    void submitQuestion(question);
  }, [question, submitQuestion]);

  const handleSelectExample = useCallback(
    (prompt) => {
      setQuestion(prompt);
      setInputError('');
      inputRef.current?.focus();
    },
    [setQuestion],
  );

  const handleRetry = useCallback(
    (turn) => {
      if (isStreaming) {
        return;
      }
      void submitQuestion(turn.question, {
        beforeTurnId: turn.id,
        documentIds: turn.documentIds || [],
        documentLabels: turn.documentLabels || [],
        requestDocIds: turn.requestDocIds,
        contextScopeToken: turn.contextScopeToken,
        previousContext: turn.previousContext,
      });
    },
    [isStreaming, submitQuestion],
  );

  const handleNewConversation = useCallback(() => {
    // Explicit navigation supersedes both initial restoration and pending detail reads.
    conversationRequestRef.current += 1;
    setIsLoadingConversations(false);
    handleStop();
    followUpRef.current = null;
    if (activeWorkspaceId) {
      const freshId = createConversationId();
      conversationIdsRef.current[activeWorkspaceId] = freshId;
      setActiveConversationIdByWorkspace((prev) => ({
        ...prev,
        [activeWorkspaceId]: freshId,
      }));
      clearWorkspaceConversationStorage(getBrowserStorage(), activeWorkspaceId);
      setTurnsByWorkspace((prev) => ({
        ...prev,
        [activeWorkspaceId]: [],
      }));
    }
    setConfirmingClearThread(false);
    setSelectedTurnId(null);
    setActiveCitationId(null);
    setHasJumpBackTarget(false);
    setSourcesOpen(false);
    setInputError('');
    setConversationsError('');
    setIsStreaming(false);
    setAnnouncement('Started a new conversation.');
    lastTriggerRef.current = null;
    inputRef.current?.focus();
  }, [activeWorkspaceId, handleStop]);

  const handleSelectConversation = useCallback(
    async (conversationId) => {
      const wid = activeWorkspaceId;
      if (!wid || !conversationId || conversationId === activeConversationId ||
          pendingConversationDeletesRef.current.has(JSON.stringify([wid, conversationId]))) {
        return;
      }
      const requestId = ++conversationRequestRef.current;
      handleStop();
      setIsStreaming(false);
      setInputError('');
      setConfirmingClearThread(false);
      setConversationsError('');
      lastTriggerRef.current = null;
      followUpRef.current = null;

      if (isWorkspaceReadOnly(wid)) {
        setIsLoadingConversations(false);
        const sampleState = readSampleConversationState(getBrowserStorage());
        const conv = sampleState.conversations.find((item) => item.id === conversationId);
        if (!conv) return;
        writeSampleConversationState(getBrowserStorage(), {
          ...sampleState,
          activeId: conv.id,
        });
        applyRestoredConversation(wid, conv, sampleState.messagesById[conv.id] || [], documents);
        setAnnouncement(`Loaded conversation ${conv.title}.`);
        return;
      }

      setIsLoadingConversations(true);
      try {
        const detail = await getConversation(wid, conversationId);
        if (
          !mountedRef.current ||
          activeWorkspaceRef.current !== wid ||
          conversationRequestRef.current !== requestId
        ) {
          return;
        }
        applyRestoredConversation(wid, detail.conversation, detail.messages, documents);
        setAnnouncement(`Loaded conversation ${detail.conversation.title}.`);
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) {
          return;
        }
        if (
          mountedRef.current &&
          activeWorkspaceRef.current === wid &&
          conversationRequestRef.current === requestId
        ) {
          setConversationsError(error?.message || 'Unable to load conversation.');
        }
      } finally {
        if (
          mountedRef.current &&
          activeWorkspaceRef.current === wid &&
          conversationRequestRef.current === requestId
        ) {
          setIsLoadingConversations(false);
        }
      }
    },
    [activeConversationId, activeWorkspaceId, applyRestoredConversation, documents, handleStop, isWorkspaceReadOnly],
  );

  const handleRenameConversation = useCallback(
    async (conversationId, nextTitle) => {
      const wid = activeWorkspaceId;
      if (!wid || !conversationId) return;
      const trimmed = typeof nextTitle === 'string' ? nextTitle.trim() : '';
      if (!trimmed) return;
      setConversationsError('');
      if (isWorkspaceReadOnly(wid)) {
        const nextState = renameSampleConversation(
          readSampleConversationState(getBrowserStorage()),
          conversationId,
          trimmed,
        );
        writeSampleConversationState(getBrowserStorage(), nextState);
        setConversationsByWorkspace((prev) => ({
          ...prev,
          [wid]: nextState.conversations,
        }));
        setAnnouncement('Conversation renamed.');
        return;
      }
      try {
        const result = await updateConversation(wid, conversationId, { title: trimmed });
        const updated = result?.conversation;
        if (updated && mountedRef.current) {
          setConversationsByWorkspace((prev) => ({
            ...prev,
            [wid]: (prev[wid] || []).map((item) => (item.id === conversationId ? updated : item)),
          }));
          setAnnouncement('Conversation renamed.');
        }
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) {
          return;
        }
        if (mountedRef.current) {
          setConversationsError(error?.message || 'Unable to rename conversation.');
        }
      }
    },
    [activeWorkspaceId, handleUnauthorized, isWorkspaceReadOnly],
  );

  const handleDeleteConversation = useCallback(
    async (conversationId) => {
      const wid = activeWorkspaceId;
      if (!wid || !conversationId) return;
      setConversationsError('');
      const isDeletingActive = conversationIdsRef.current[wid] === conversationId;
      const readOnly = isWorkspaceReadOnly(wid);
      const deletionKey = JSON.stringify([wid, conversationId]);
      const pendingDeletes = pendingConversationDeletesRef.current;
      // Serialize deletes within each workspace so concurrent responses cannot
      // supersede navigation to a conversation that is itself being deleted.
      if ([...pendingDeletes].some((key) => JSON.parse(key)[0] === wid)) return;
      const requestId = ++conversationRequestRef.current;
      setIsLoadingConversations(isDeletingActive && !readOnly);
      if (isDeletingActive) {
        handleStop();
        setIsStreaming(false);
        followUpRef.current = null;
        setSourcesOpen(false);
      }
      if (readOnly) {
        const nextState = deleteSampleConversation(
          readSampleConversationState(getBrowserStorage()),
          conversationId,
        );
        writeSampleConversationState(getBrowserStorage(), nextState);
        setConversationsByWorkspace((prev) => ({
          ...prev,
          [wid]: nextState.conversations,
        }));
        if (isDeletingActive) {
          if (nextState.conversations.length > 0) {
            const nextConv = nextState.conversations[0];
            applyRestoredConversation(
              wid,
              nextConv,
              nextState.messagesById[nextConv.id] || [],
              documents,
            );
          } else {
            handleNewConversation();
          }
        }
        setAnnouncement('Conversation deleted.');
        return;
      }
      pendingDeletes.add(deletionKey);
      try {
        await deleteConversation(wid, conversationId);
        if (!mountedRef.current || activeWorkspaceRef.current !== wid) return;
        // Successful deletion is independent of the current navigation generation.
        // Reconcile the latest list, without replacing any chats added meanwhile.
        setConversationsByWorkspace((prev) => ({
          ...prev,
          [wid]: (prev[wid] || []).filter((item) => item.id !== conversationId),
        }));
        // Only the still-current navigation may choose or announce a replacement.
        if (conversationRequestRef.current !== requestId) return;
        const remaining = (conversationsByWorkspace[wid] || []).filter(
          (item) => item.id !== conversationId,
        );
        if (isDeletingActive && activeWorkspaceRef.current === wid) {
          handleStop();
          setIsStreaming(false);
          followUpRef.current = null;
          setSourcesOpen(false);
          if (remaining.length > 0) {
            setIsLoadingConversations(true);
            const detail = await getConversation(wid, remaining[0].id);
            if (
              mountedRef.current &&
              activeWorkspaceRef.current === wid &&
              conversationRequestRef.current === requestId
            ) {
              applyRestoredConversation(wid, detail.conversation, detail.messages, documents);
            }
          } else {
            handleNewConversation();
          }
        }
        if (mountedRef.current && activeWorkspaceRef.current === wid &&
            conversationRequestRef.current === requestId) {
          setAnnouncement('Conversation deleted.');
        }
      } catch (error) {
        if (error?.status === 401 && handleUnauthorized()) {
          return;
        }
        if (mountedRef.current && activeWorkspaceRef.current === wid &&
            conversationRequestRef.current === requestId) {
          setConversationsError(error?.message || 'Unable to delete conversation.');
        }
      } finally {
        pendingDeletes.delete(deletionKey);
        if (mountedRef.current && activeWorkspaceRef.current === wid &&
            conversationRequestRef.current === requestId) {
          setIsLoadingConversations(false);
        }
      }
    },
    [
      activeWorkspaceId,
      applyRestoredConversation,
      conversationsByWorkspace,
      documents,
      handleNewConversation,
      handleStop,
      handleUnauthorized,
      isWorkspaceReadOnly,
    ],
  );

  const handleClearThread = useCallback(() => {
    handleNewConversation();
    setQuestion('');
    setAnnouncement('Conversation cleared.');
  }, [handleNewConversation, setQuestion]);

  const handleSelectCitation = useCallback(
    (turnId, citationId, triggerEl) => {
      lastTriggerRef.current = triggerEl;
      setHasJumpBackTarget(true);
      setSelectedTurnId(turnId);
      setActiveCitationId(citationId);
      setFocusRequestToken((token) => token + 1);
      setSourcesOpen(true);
    },
    [],
  );

  const handleSelectCitationCard = useCallback((citationId) => {
    setActiveCitationId(citationId);
    setSourcesOpen(true);
  }, []);

  const handleOpenSources = useCallback(
    (turnId, triggerEl) => {
      lastTriggerRef.current = triggerEl;
      setHasJumpBackTarget(false);
      setSelectedTurnId(turnId);
      const targetTurn = turns.find((item) => item.id === turnId);
      setActiveCitationId(targetTurn?.citations?.[0]?.id ?? null);
      setSourcesOpen(true);
      setAnnouncement('Citation viewer opened.');
    },
    [turns],
  );

  const handleCloseSources = useCallback(() => {
    setSourcesOpen(false);
    const trigger = lastTriggerRef.current;
    if (trigger && trigger.isConnected) {
      requestAnimationFrame(() => trigger.focus());
    }
  }, []);

  const handleJumpBack = useCallback(() => {
    const trigger = lastTriggerRef.current;
    if (!isDesktop) {
      setSourcesOpen(false);
    }
    if (trigger && trigger.isConnected) {
      requestAnimationFrame(() => {
        trigger.focus();
      });
    }
  }, [isDesktop]);

  const selectedTurnIndex = turns.findIndex((turn) => turn.id === selectedTurnId);
  const selectedTurn = selectedTurnIndex >= 0 ? turns[selectedTurnIndex] : null;
  const modalOpen = !isDesktop && (libraryOpen || sourcesOpen);
  const openLibrary = () => {
    libraryTriggerRef.current = document.activeElement;
    setLibraryOpenState(true);
  };
  const closeLibrary = () => {
    setLibraryOpenState(false);
    if (!isDesktop) requestAnimationFrame(() => libraryTriggerRef.current?.focus());
  };
  const openSandbox = isSandboxMode && activeWorkspace?.is_sample && sandboxWorkspace
    ? () => {
        handleSelectWorkspace(sandboxWorkspace.id);
        openLibrary();
      }
    : null;
  const canJumpBack = Boolean(
    hasJumpBackTarget &&
      selectedTurn &&
      selectedTurn.citations.length > 0 &&
      activeCitationId,
  );

  if (config.auth_enabled && !isInitializing && !bootstrapError && !currentUser) {
    return (
      <AuthGate
        allowRegistration={config.allow_registration !== false}
        initialError={authError}
        onAuthenticated={handleAuthenticated}
      />
    );
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#question-input" inert={modalOpen}>
        Skip to question input
      </a>

      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>

      <Header
        inert={modalOpen}
        workspaces={workspaces}
        activeWorkspaceId={activeWorkspaceId}
        onSelectWorkspace={handleSelectWorkspace}
        onCreateWorkspace={handleCreateWorkspace}
        isCreatingWorkspace={isCreatingWorkspace}
        config={config}
        currentUser={config.auth_enabled ? currentUser : null}
        onLogout={handleLogout}
        isSigningOut={isSigningOut}
        totalDocCount={documents.length}
        selectedDocCount={selectedReadyDocs.length}
        libraryOpen={libraryOpen}
        sourcesOpen={sourcesOpen}
        onToggleLibrary={libraryOpen ? closeLibrary : openLibrary}
        onToggleSources={(event) => {
          if (sourcesOpen) {
            handleCloseSources();
          } else {
            lastTriggerRef.current = event.currentTarget;
            setSourcesOpen(true);
          }
        }}
        activeSourcesCount={selectedTurn?.citations?.length ?? 0}
      />

      <div className="workbench">
        <LibrarySidebar
          isDesktop={isDesktop}
          isOpen={libraryOpen}
          width={libraryWidth}
          onResize={handleLibraryResize}
          onOpen={openLibrary}
          onClose={closeLibrary}
          conversations={conversations}
          activeConversationId={activeConversationId}
          isLoadingConversations={isLoadingConversations}
          conversationsError={conversationsError}
          onSelectConversation={handleSelectConversation}
          onNewConversation={handleNewConversation}
          onRenameConversation={handleRenameConversation}
          onDeleteConversation={handleDeleteConversation}
          documents={documents}
          selectedDocIds={selectedDocIds}
          onToggleDoc={handleToggleDoc}
          onSelectAllReady={handleSelectAllReady}
          onClearSelection={handleClearSelection}
          onUploadFiles={handleUploadFiles}
          isUploading={isUploading}
          uploadMessage={uploadMessage}
          onDismissUploadMessage={() => setUploadMessage(null)}
          onRetryDoc={handleRetryDoc}
          onDeleteDoc={handleDeleteDoc}
          onLoadSample={handleLoadSample}
          sampleActionLabel={(!isDesktop || documents.length > 0 || turns.length > 0) ? sampleActionLabel : ''}
          isLoadingSample={isLoadingSample}
          config={config}
          canUpload={canUpload}
          isSandboxMode={isSandboxMode}
          isReadOnlyActive={isReadOnlyActive}
          activeWorkspace={activeWorkspace}
          sandboxWorkspace={sandboxWorkspace}
          sandboxNowMs={sandboxNowMs}
          isResettingSandbox={isResettingSandbox}
          onResetSandbox={handleResetSandbox}
          isLoadingDocs={loadingDocuments}
          docsError={loadError}
          onRetryLoad={handleRetryLoad}
          retryLoadLabel={retryLoadLabel}
        />

        <main id="main" className="chat-pane" inert={modalOpen}>
          <div className="scope-bar">
            <div className="scope-bar-left">
              {selectedReadyDocs.length > 0 ? (
                <>
                  <span className="scope-prefix">Selected documents</span>
                  <div className="scope-chips">
                    {selectedReadyDocs.slice(0, 3).map((doc) => (
                      <span key={doc.id} className="scope-chip" title={doc.filename}>
                        {doc.filename}
                      </span>
                    ))}
                    {selectedReadyDocs.length > 3 ? (
                      <span className="scope-chip">+{selectedReadyDocs.length - 3} more</span>
                    ) : null}
                  </div>
                  <button
                    type="button"
                    className="inline-link-btn"
                    onClick={handleClearSelection}
                  >
                    Clear scope
                  </button>
                </>
              ) : (
                <span className="scope-summary">
                  {readyDocs.length === 0
                    ? 'No ready documents in workspace'
                    : `All documents · ${readyDocs.length} ready`}
                </span>
              )}
            </div>

            {turns.length > 0 ? (
              <div className="scope-bar-right">
                {confirmingClearThread ? (
                  <>
                    <span className="scope-confirm-text">Clear thread?</span>
                    <button
                      type="button"
                      className="kumo-btn kumo-btn-danger-ghost kumo-btn-xs"
                      onClick={handleClearThread}
                    >
                      Clear
                    </button>
                    <button
                      type="button"
                      className="kumo-btn kumo-btn-ghost kumo-btn-xs"
                      onClick={() => setConfirmingClearThread(false)}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="kumo-btn kumo-btn-ghost kumo-btn-xs"
                    onClick={() => setConfirmingClearThread(true)}
                  >
                    Clear thread
                  </button>
                )}
              </div>
            ) : null}
          </div>

          {loadError && turns.length > 0 ? (
            <div className="workspace-recovery" role="alert">
              <p>{loadError}</p>
              <button type="button" className="kumo-btn kumo-btn-secondary kumo-btn-sm" onClick={handleRetryLoad}>
                {retryLoadLabel}
              </button>
            </div>
          ) : null}

          <div className="thread-scroll">
            <div className="thread-inner">
              {turns.length === 0 ? (
                <EmptyState
                  documents={documents}
                  scopedDocuments={selectedReadyDocs.length > 0 ? selectedReadyDocs : documents}
                  hasHarborDeskSample={hasHarborDeskSample}
                  isSandboxWorkspace={Boolean(activeWorkspace?.is_sandbox)}
                  uploadsEnabled={canUpload}
                  sampleActionLabel={sampleActionLabel}
                  isLoadingSample={isLoadingSample}
                  onSelectExample={handleSelectExample}
                  onLoadSample={handleLoadSample}
                  onOpenSandbox={openSandbox}
                  onOpenLibrary={openLibrary}
                  libraryOpen={libraryOpen}
                  isLoading={loadingDocuments}
                  loadError={loadError}
                  onRetryLoad={handleRetryLoad}
                  retryLoadLabel={retryLoadLabel}
                />
              ) : (
                <section aria-label="Conversation">
                  <h2 className="sr-only">Conversation</h2>
                  <div className="turns-list">
                    {turns.map((turn) => (
                      <MessageTurn
                        key={turn.id}
                        turn={turn}
                        isSelectedTurn={turn.id === selectedTurnId}
                        activeCitationId={activeCitationId}
                        onSelectCitation={handleSelectCitation}
                        onOpenSources={handleOpenSources}
                        onRetry={handleRetry}
                        isDesktop={isDesktop}
                        sourcesOpen={sourcesOpen}
                      />
                    ))}
                  </div>
                </section>
              )}
              <div ref={threadEndRef} aria-hidden="true" />
            </div>
          </div>

          <Composer
            value={question}
            error={inputError}
            isStreaming={isStreaming}
            canAsk={canAsk}
            blockedReason={activeSandboxExpired ? 'Sandbox expired. Reload to start a new session.'
              : loadError ? 'Retry loading the workspace to ask.'
                : loadingDocuments ? 'Loading workspace documents…' : undefined}
            draftEnabled={Boolean(activeWorkspaceId)}
            readyDocCount={readyDocs.length}
            selectedDocCount={selectedReadyDocs.length}
            inputRef={inputRef}
            onChange={(nextValue) => {
              setQuestion(nextValue);
              if (inputError) {
                setInputError('');
              }
            }}
            onSubmit={handleComposerSubmit}
            onStop={handleStop}
          />
        </main>

        <SourcesPanel
          workspaceId={activeWorkspaceId}
          isDesktop={isDesktop}
          isOpen={sourcesOpen}
          width={viewerWidth}
          onResize={handleViewerResize}
          turn={selectedTurn}
          turnNumber={selectedTurnIndex >= 0 ? selectedTurnIndex + 1 : 0}
          activeCitationId={activeCitationId}
          focusRequestToken={focusRequestToken}
          canJumpBack={canJumpBack}
          onSelectCitationCard={handleSelectCitationCard}
          onJumpBack={handleJumpBack}
          onClose={handleCloseSources}
          onUnauthorized={() => handleUnauthorized()}
        />
      </div>
    </div>
  );
}
