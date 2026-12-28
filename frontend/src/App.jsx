import { useCallback, useEffect, useRef, useState } from 'react';
import { Composer } from './components/Composer.jsx';
import { EmptyState } from './components/EmptyState.jsx';
import { Header } from './components/Header.jsx';
import { MessageTurn } from './components/MessageTurn.jsx';
import { SourcesPanel } from './components/SourcesPanel.jsx';
import { MAX_QUESTION_LENGTH } from './lib/constants.js';
import { ChatRequestError, streamChat } from './lib/sse.js';

const DESKTOP_MEDIA_QUERY = '(min-width: 960px)';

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
  const [company, setCompany] = useState('');
  const [year, setYear] = useState('');
  const [question, setQuestion] = useState('');
  const [inputError, setInputError] = useState('');
  const [turns, setTurns] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [selectedTurnId, setSelectedTurnId] = useState(null);
  const [activeCitationId, setActiveCitationId] = useState(null);
  const [focusRequestToken, setFocusRequestToken] = useState(0);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [hasJumpBackTarget, setHasJumpBackTarget] = useState(false);
  const [announcement, setAnnouncement] = useState('');

  useEffect(() => {
    if (isDesktop && drawerOpen) {
      setDrawerOpen(false);
    }
  }, [isDesktop, drawerOpen]);

  const abortControllerRef = useRef(null);
  const nextIdRef = useRef(1);
  const inputRef = useRef(null);
  const threadEndRef = useRef(null);
  const lastTriggerRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortControllerRef.current?.abort();
    };
  }, []);

  const updateTurn = useCallback((turnId, updater) => {
    if (!mountedRef.current) {
      return;
    }
    setTurns((prev) =>
      prev.map((turn) => (turn.id === turnId ? updater(turn) : turn)),
    );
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
  }, []);

  const submitQuestion = useCallback(
    async (rawQuestion, scopeOverride) => {
      const trimmed = typeof rawQuestion === 'string' ? rawQuestion.trim() : '';
      if (!trimmed) {
        setInputError('Enter a question about the Microsoft Corporation Form 10-K filings.');
        inputRef.current?.focus();
        return;
      }
      if (trimmed.length > MAX_QUESTION_LENGTH) {
        setInputError(`Questions must be ${MAX_QUESTION_LENGTH} characters or fewer.`);
        inputRef.current?.focus();
        return;
      }

      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }

      const appliedCompany =
        scopeOverride && 'company' in scopeOverride ? scopeOverride.company : company;
      const appliedYear =
        scopeOverride && 'year' in scopeOverride ? scopeOverride.year : year;

      const turnId = `turn-${nextIdRef.current}`;
      nextIdRef.current += 1;

      const newTurn = {
        id: turnId,
        question: trimmed,
        company: appliedCompany,
        year: appliedYear,
        status: 'streaming',
        statusMessage: 'Connecting…',
        answer: '',
        citations: [],
        tools: [],
        error: null,
      };

      const controller = new AbortController();
      abortControllerRef.current = controller;

      setInputError('');
      setQuestion('');
      setTurns((prev) => [...prev, newTurn]);
      setSelectedTurnId(turnId);
      setActiveCitationId(null);
      setHasJumpBackTarget(false);
      setIsStreaming(true);
      setAnnouncement('Sending question.');

      requestAnimationFrame(scrollThreadToBottom);

      try {
        const result = await streamChat({
          question: trimmed,
          company: appliedCompany,
          year: appliedYear,
          signal: controller.signal,
          onStatus: (message) => {
            updateTurn(turnId, (turn) => ({
              ...turn,
              statusMessage: message,
            }));
          },
          onAnswer: ({ answer, citations, tools }) => {
            updateTurn(turnId, (turn) => ({
              ...turn,
              status: 'complete',
              statusMessage: '',
              answer,
              citations,
              tools,
              error: null,
            }));
            setSelectedTurnId(turnId);
            setActiveCitationId(null);
            setAnnouncement(
              `Answer ready with ${citations.length} ${citations.length === 1 ? 'source' : 'sources'}.`,
            );
          },
          onError: ({ message }) => {
            updateTurn(turnId, (turn) => ({
              ...turn,
              status: turn.answer ? 'complete' : 'error',
              statusMessage: '',
              error: message,
            }));
            setAnnouncement(`Error: ${message}`);
          },
        });

        if (!mountedRef.current) {
          return;
        }

        if (result.outcome === 'aborted') {
          updateTurn(turnId, (turn) => ({
            ...turn,
            status: turn.answer ? 'complete' : 'aborted',
            statusMessage: '',
          }));
          setAnnouncement('Stopped before completion.');
        }
      } catch (error) {
        if (!mountedRef.current) {
          return;
        }
        const message =
          error instanceof ChatRequestError
            ? error.message
            : 'An unexpected error occurred while contacting the server.';
        updateTurn(turnId, (turn) => ({
          ...turn,
          status: 'error',
          statusMessage: '',
          error: message,
        }));
        setAnnouncement(`Error: ${message}`);
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        if (mountedRef.current) {
          setIsStreaming(false);
        }
      }
    },
    [company, year, scrollThreadToBottom, updateTurn],
  );

  const handleComposerSubmit = useCallback(() => {
    void submitQuestion(question);
  }, [question, submitQuestion]);

  const handleSelectExample = useCallback(
    (prompt) => {
      // Examples run unscoped so stale filter selections never contradict the prompt.
      void submitQuestion(prompt, { company: '', year: '' });
    },
    [submitQuestion],
  );

  const handleRetry = useCallback(
    (turn) => {
      if (isStreaming) {
        return;
      }
      void submitQuestion(turn.question, {
        company: turn.company,
        year: turn.year,
      });
    },
    [isStreaming, submitQuestion],
  );

  const handleReset = useCallback(() => {
    handleStop();
    setTurns([]);
    setSelectedTurnId(null);
    setActiveCitationId(null);
    setHasJumpBackTarget(false);
    setDrawerOpen(false);
    setInputError('');
    setQuestion('');
    setIsStreaming(false);
    setAnnouncement('Conversation cleared.');
    lastTriggerRef.current = null;
    inputRef.current?.focus();
  }, [handleStop]);

  const handleSelectCitation = useCallback(
    (turnId, citationId, triggerEl) => {
      lastTriggerRef.current = triggerEl;
      setHasJumpBackTarget(true);
      setSelectedTurnId(turnId);
      setActiveCitationId(citationId);
      setFocusRequestToken((token) => token + 1);
      if (!isDesktop) {
        setDrawerOpen(true);
      }
    },
    [isDesktop],
  );

  const handleOpenSources = useCallback(
    (turnId, triggerEl) => {
      lastTriggerRef.current = triggerEl;
      setHasJumpBackTarget(false);
      setSelectedTurnId(turnId);
      setActiveCitationId(null);
      if (!isDesktop) {
        setDrawerOpen(true);
        setAnnouncement('Sources panel opened.');
      }
    },
    [isDesktop],
  );

  const handleCloseDrawer = useCallback(() => {
    setDrawerOpen(false);
    const trigger = lastTriggerRef.current;
    if (trigger && trigger.isConnected) {
      requestAnimationFrame(() => trigger.focus());
    }
  }, []);

  const handleJumpBack = useCallback(() => {
    const trigger = lastTriggerRef.current;
    if (!isDesktop) {
      setDrawerOpen(false);
    }
    if (trigger && trigger.isConnected) {
      requestAnimationFrame(() => {
        trigger.focus();
      });
    }
  }, [isDesktop]);

  const selectedTurnIndex = turns.findIndex((turn) => turn.id === selectedTurnId);
  const selectedTurn = selectedTurnIndex >= 0 ? turns[selectedTurnIndex] : null;
  const canJumpBack = Boolean(
    hasJumpBackTarget &&
      selectedTurn &&
      selectedTurn.citations.length > 0 &&
      activeCitationId,
  );

  return (
    <div className="app-shell">
      <a className="skip-link" href="#question-input">
        Skip to question input
      </a>

      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>

      <Header
        company={company}
        year={year}
        onCompanyChange={setCompany}
        onYearChange={setYear}
        canReset={turns.length > 0}
        onReset={handleReset}
      />

      <div className="workspace">
        <main id="main" className="reading-pane">
          <div className="thread-scroll">
            <div className="thread-inner">
              {turns.length === 0 ? (
                <EmptyState onSelectExample={handleSelectExample} />
              ) : (
                <section aria-label="Conversation">
                  <h2 className="sr-only">Conversation</h2>
                  <div className="turns-list">
                    {turns.map((turn, idx) => (
                      <MessageTurn
                        key={turn.id}
                        turn={turn}
                        index={idx}
                        isSelectedTurn={turn.id === selectedTurnId}
                        activeCitationId={activeCitationId}
                        onSelectCitation={handleSelectCitation}
                        onOpenSources={handleOpenSources}
                        onRetry={handleRetry}
                        isDesktop={isDesktop}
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
          isDesktop={isDesktop}
          isOpen={drawerOpen}
          turn={selectedTurn}
          turnNumber={selectedTurnIndex >= 0 ? selectedTurnIndex + 1 : 0}
          activeCitationId={activeCitationId}
          focusRequestToken={focusRequestToken}
          canJumpBack={canJumpBack}
          onJumpBack={handleJumpBack}
          onClose={handleCloseDrawer}
        />
      </div>
    </div>
  );
}
