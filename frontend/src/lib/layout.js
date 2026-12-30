import { HARBORDESK_SAMPLE_COLLECTION, HARBORDESK_SAMPLE_WORKSPACE_ID } from './constants.js';

export const LIBRARY_OPEN_KEY = 'rag-library-open';
export const LIBRARY_WIDTH_KEY = 'rag-library-width';
export const VIEWER_WIDTH_KEY = 'rag-viewer-width';

export const DEFAULT_LIBRARY_WIDTH = 284;
export const MIN_LIBRARY_WIDTH = 260;
export const MAX_LIBRARY_WIDTH = 480;

export const DEFAULT_VIEWER_WIDTH = 380;
export const MIN_VIEWER_WIDTH = 300;
export const MAX_VIEWER_WIDTH = 640;

export const RESIZE_KEYBOARD_STEP = 20;

const DEFAULT_SUPPORTED_EXTENSIONS = ['.pdf', '.docx', '.txt', '.md', '.markdown', '.csv'];

const PROVIDER_DISPLAY_NAMES = {
  groq: 'Groq',
  openrouter: 'OpenRouter',
  disabled: 'Disabled',
  unconfigured: 'Not configured',
  gemini: 'Gemini',
  google: 'Gemini',
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  ollama: 'Ollama',
  extractive: 'Source excerpts',
  local: 'Local',
};

export function clampPaneWidth(value, min, max, fallback) {
  const numeric = typeof value === 'string' && value.trim() !== '' ? Number(value) : value;
  if (typeof numeric !== 'number' || !Number.isFinite(numeric)) {
    return fallback;
  }
  return Math.min(max, Math.max(min, Math.round(numeric)));
}

export function readStoredBoolean(storage, key, fallback = false) {
  if (!storage || typeof storage.getItem !== 'function') {
    return fallback;
  }
  try {
    const raw = storage.getItem(key);
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    return fallback;
  } catch {
    return fallback;
  }
}

export function readStoredWidth(storage, key, min, max, fallback) {
  if (!storage || typeof storage.getItem !== 'function') {
    return fallback;
  }
  try {
    const raw = storage.getItem(key);
    if (raw === null || raw === '') {
      return fallback;
    }
    return clampPaneWidth(raw, min, max, fallback);
  } catch {
    return fallback;
  }
}

export function writeStoredValue(storage, key, value) {
  if (!storage || typeof storage.setItem !== 'function') {
    return;
  }
  try {
    storage.setItem(key, String(value));
  } catch {
    // Ignore storage quota / privacy mode errors.
  }
}

export function getNextOptionIndex(currentIndex, key, count) {
  if (typeof count !== 'number' || count <= 0) {
    return -1;
  }
  const safeIndex =
    typeof currentIndex === 'number' && currentIndex >= 0 && currentIndex < count
      ? currentIndex
      : 0;
  if (key === 'ArrowDown') {
    return (safeIndex + 1) % count;
  }
  if (key === 'ArrowUp') {
    return (safeIndex - 1 + count) % count;
  }
  if (key === 'Home') {
    return 0;
  }
  if (key === 'End') {
    return count - 1;
  }
  return safeIndex;
}

export function formatProviderBadge(config) {
  const rawProvider = typeof config?.provider === 'string' ? config.provider.trim() : '';
  const rawModel = typeof config?.model === 'string' ? config.model.trim() : '';

  const providerKey = rawProvider.toLowerCase();
  const providerLabel = rawProvider
    ? PROVIDER_DISPLAY_NAMES[providerKey] ||
      rawProvider.charAt(0).toUpperCase() + rawProvider.slice(1)
    : 'Not configured';

  const modelLabel =
    rawModel && rawModel.toLowerCase() !== providerKey && rawModel.toLowerCase() !== providerLabel.toLowerCase()
      ? rawModel
      : null;

  return {
    providerLabel,
    modelLabel,
    fullLabel: modelLabel ? `${providerLabel} · ${modelLabel}` : providerLabel,
  };
}

export function formatProviderRouting(config) {
  const primary = formatProviderBadge(config);
  const automatic = config?.provider_mode === 'auto';
  const configured = Boolean(config?.provider)
    && !/^(?:disabled|unconfigured|extractive|none)$|\(unconfigured\)$/i.test(config.provider);
  const orderedFallbacks = Array.isArray(config?.fallback_providers) ? config.fallback_providers : [];
  const fallbackLabels = [...new Set(orderedFallbacks
    .filter((provider) => typeof provider === 'string' && provider.trim() && provider !== config?.provider)
    .map((provider) => formatProviderBadge({ provider }).providerLabel))];
  const profiles = (Array.isArray(config?.provider_profiles) ? config.provider_profiles : [])
    .filter((entry) => typeof entry?.provider === 'string' && entry.provider.trim());
  const profileLabel = (profile) => {
    const { providerLabel } = formatProviderBadge({ provider: profile.provider });
    return Number.isInteger(profile.slot) ? `${providerLabel} · slot ${profile.slot}` : providerLabel;
  };
  const firstLabel = profiles.length ? profileLabel(profiles[0]) : primary.providerLabel;
  const profileRoute = profiles.map((profile, index) => {
    const label = profileLabel(profile);
    return index === 0 && primary.modelLabel ? `${label} · ${primary.modelLabel}` : label;
  });
  const routeLabels = !configured ? [] : profileRoute.length
    ? profileRoute
    : [primary.fullLabel, ...fallbackLabels];
  const modeLabel = automatic ? 'Auto' : primary.providerLabel;
  const primarySummary = automatic
    ? (configured ? `${firstLabel} first${primary.modelLabel ? ` · ${primary.modelLabel}` : ''}` : primary.providerLabel)
    : primary.modelLabel;
  const description = routeLabels.length
    ? `Configured order: ${routeLabels.join(' → ')}. Each answer shows the provider and model that responded.`
    : 'No model provider is configured for answering.';
  return { modeLabel, primarySummary, routeLabels, description };
}

export function filterSupportedUploadFiles(fileList, acceptedFormats) {
  const files = fileList ? Array.from(fileList) : [];
  if (files.length === 0) {
    return { supported: [], skippedCount: 0 };
  }

  const allowedSet = new Set(DEFAULT_SUPPORTED_EXTENSIONS);
  if (Array.isArray(acceptedFormats)) {
    for (const fmt of acceptedFormats) {
      if (typeof fmt === 'string' && fmt.trim()) {
        const normalized = fmt.trim().toLowerCase();
        allowedSet.add(normalized.startsWith('.') ? normalized : `.${normalized}`);
      }
    }
  }
  if (allowedSet.has('.md')) {
    allowedSet.add('.markdown');
  }

  const supported = [];
  let skippedCount = 0;

  for (const file of files) {
    const name = typeof file?.name === 'string' ? file.name.trim() : '';
    const dotIndex = name.lastIndexOf('.');
    const ext = dotIndex > 0 ? name.slice(dotIndex).toLowerCase() : '';
    if (ext && allowedSet.has(ext)) {
      supported.push(file);
    } else {
      skippedCount += 1;
    }
  }

  return { supported, skippedCount };
}

export function hasSampleCollection(activeWorkspace, documents = []) {
  if (activeWorkspace?.is_sample === true && activeWorkspace.id === HARBORDESK_SAMPLE_WORKSPACE_ID) {
    return true;
  }
  return (
    Array.isArray(documents) &&
    documents.some((doc) => doc?.metadata?.sample_collection === HARBORDESK_SAMPLE_COLLECTION)
  );
}

export function workspaceDraft(drafts, workspaceId) {
  return Object.hasOwn(drafts, workspaceId) && typeof drafts[workspaceId] === 'string'
    ? drafts[workspaceId] : '';
}

export function updateWorkspaceDraft(drafts, workspaceId, value) {
  const next = { ...drafts };
  if (value) next[workspaceId] = value;
  else delete next[workspaceId];
  return next;
}

export function canAskWorkspace({ workspaceId, inventoryWorkspaceId, readyCount, loading, resetting }) {
  return Boolean(workspaceId && workspaceId === inventoryWorkspaceId
    && readyCount > 0 && !loading && !resetting);
}

export function formatTimeRemaining(expiresAtIso, nowMs = Date.now()) {
  if (typeof expiresAtIso !== 'string' || !expiresAtIso.trim()) {
    return '';
  }
  const expiresMs = Date.parse(expiresAtIso);
  if (!Number.isFinite(expiresMs)) {
    return '';
  }
  const remainingMs = expiresMs - nowMs;
  if (remainingMs <= 0) {
    return 'Expired';
  }
  if (remainingMs < 60_000) {
    return '<1m left';
  }
  const minutes = Math.floor(remainingMs / 60_000);
  return `${minutes}m left`;
}
