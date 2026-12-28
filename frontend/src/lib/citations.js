const CONTROL_CHAR_RE = /[\u0000-\u001F\u007F]/;
const POSITIVE_INT_RE = /^[1-9]\d*$/;
const PDF_PATH_RE = /\.pdf$/i;
const SAME_ORIGIN_BASE = 'https://same-origin.invalid';

/**
 * Normalize a page or row number into a positive integer when valid.
 * @param {unknown} rawPage
 * @returns {number | null}
 */
export function normalizePage(rawPage) {
  if (typeof rawPage === 'number' && Number.isInteger(rawPage) && rawPage > 0) {
    return rawPage;
  }
  if (typeof rawPage === 'string') {
    const trimmed = rawPage.trim();
    if (POSITIVE_INT_RE.test(trimmed)) {
      const parsed = Number(trimmed);
      if (Number.isSafeInteger(parsed) && parsed > 0) {
        return parsed;
      }
    }
  }
  return null;
}

/**
 * Validate a citation URL against an explicit safe allowlist:
 * - root-relative same-origin paths starting with a single "/"
 * - absolute http: or https: URLs without embedded credentials
 * Rejects control chars, backslashes, protocol-relative "//", javascript:, data:, etc.
 * Appends "#page=<n>" for PDF links that lack an existing fragment.
 *
 * @param {unknown} rawUrl
 * @param {number | null} [page=null]
 * @returns {{ url: string | null, rejected: boolean }}
 */
export function sanitizeCitationUrl(rawUrl, page = null) {
  if (rawUrl === undefined || rawUrl === null) {
    return { url: null, rejected: false };
  }
  if (typeof rawUrl !== 'string') {
    return { url: null, rejected: true };
  }
  if (CONTROL_CHAR_RE.test(rawUrl) || rawUrl.includes('\\')) {
    return { url: null, rejected: true };
  }

  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return { url: null, rejected: false };
  }

  if (
    trimmed.startsWith('//') ||
    trimmed.startsWith('#') ||
    trimmed.startsWith('?')
  ) {
    return { url: null, rejected: true };
  }

  const normalizedPage = normalizePage(page);

  if (trimmed.startsWith('/')) {
    let parsed;
    try {
      parsed = new URL(trimmed, SAME_ORIGIN_BASE);
    } catch {
      return { url: null, rejected: true };
    }
    if (
      parsed.origin !== SAME_ORIGIN_BASE ||
      parsed.protocol !== 'https:' ||
      !parsed.pathname.startsWith('/') ||
      parsed.pathname.startsWith('//')
    ) {
      return { url: null, rejected: true };
    }
    if (normalizedPage && PDF_PATH_RE.test(parsed.pathname) && !parsed.hash) {
      parsed.hash = `page=${normalizedPage}`;
    }
    return {
      url: `${parsed.pathname}${parsed.search}${parsed.hash}`,
      rejected: false,
    };
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { url: null, rejected: true };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { url: null, rejected: true };
  }
  if (parsed.username || parsed.password) {
    return { url: null, rejected: true };
  }
  if (normalizedPage && PDF_PATH_RE.test(parsed.pathname) && !parsed.hash) {
    parsed.hash = `page=${normalizedPage}`;
  }
  return { url: parsed.toString(), rejected: false };
}

/**
 * Produce a concise label for a citation kind.
 * @param {unknown} rawKind
 * @param {number | null} page
 * @returns {string}
 */
export function formatCitationKind(rawKind, page) {
  const value = typeof rawKind === 'string' ? rawKind.trim().toLowerCase() : '';
  if (value === 'pdf' || value === 'pdf_page' || value === 'page') {
    return 'PDF page';
  }
  if (value === 'calc' || value === 'calculation' || value === 'computed') {
    return 'Calculation';
  }
  if (value === 'table' || value === 'table_row') {
    return 'Table';
  }
  if (value === 'csv' || value === 'sheet' || value === 'spreadsheet') {
    return 'Spreadsheet';
  }
  if (value === 'row') {
    return 'Row excerpt';
  }
  if (value === 'section' || value === 'heading' || value === 'doc_section' || value === 'document_section') {
    return 'Document section';
  }
  if (value === 'docx' || value === 'md' || value === 'markdown' || value === 'txt' || value === 'text') {
    return 'Document section';
  }
  if (value === 'filing' || value === 'report' || value === 'document' || value === 'doc') {
    return page ? 'PDF page' : 'Document section';
  }
  if (value) {
    const cleaned = value.replace(/[_-]+/g, ' ').slice(0, 40);
    return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
  }
  return page ? 'PDF page' : 'Excerpt';
}

/**
 * Format a concise location label for a citation (e.g., "Page 2", "Section: Leave Policy", "Rows 2-9").
 * @param {{
 *   location?: string | null,
 *   page?: number | null,
 *   section?: string | null,
 *   row_start?: number | null,
 *   row_end?: number | null,
 * }} citation
 * @returns {string | null}
 */
export function formatCitationLocation(citation) {
  if (!citation || typeof citation !== 'object') {
    return null;
  }
  if (typeof citation.location === 'string' && citation.location.trim()) {
    return citation.location.trim();
  }
  if (citation.page) {
    return `Page ${citation.page}`;
  }
  if (citation.row_start) {
    if (citation.row_end && citation.row_end !== citation.row_start) {
      return `Rows ${citation.row_start}-${citation.row_end}`;
    }
    return `Row ${citation.row_start}`;
  }
  if (typeof citation.section === 'string' && citation.section.trim()) {
    return `Section: ${citation.section.trim()}`;
  }
  return null;
}

function asTrimmedString(value, maxLength = 2000) {
  if (typeof value !== 'string') {
    return null;
  }
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  return trimmed.length > maxLength ? `${trimmed.slice(0, maxLength - 1)}…` : trimmed;
}

/**
 * Normalize a single citation entry from an answer SSE payload.
 * @param {unknown} raw
 * @param {number} index
 */
export function normalizeCitation(raw, index) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }

  let id = String(index + 1);
  if (typeof raw.id === 'number' && Number.isFinite(raw.id)) {
    id = String(raw.id);
  } else if (typeof raw.id === 'string') {
    const trimmedId = raw.id.trim();
    if (trimmedId && trimmedId.length <= 16) {
      id = trimmedId;
    }
  }

  const page = normalizePage(raw.page);
  const rowStart = normalizePage(raw.row_start);
  const rowEnd = normalizePage(raw.row_end);
  const { url, rejected } = sanitizeCitationUrl(raw.url, page);

  let year = null;
  if (typeof raw.year === 'number' && Number.isFinite(raw.year)) {
    year = String(raw.year);
  } else {
    year = asTrimmedString(raw.year, 32);
  }

  const documentId =
    typeof raw.document_id === 'number' && Number.isFinite(raw.document_id)
      ? String(raw.document_id)
      : asTrimmedString(raw.document_id, 128);
  const filename = asTrimmedString(raw.filename, 260);
  const section = asTrimmedString(raw.section, 200);
  const location = asTrimmedString(raw.location, 200);
  const formatRaw = asTrimmedString(raw.format, 24);
  const format = formatRaw ? formatRaw.toLowerCase().replace(/^\./, '') : null;
  const excerptRaw = typeof raw.excerpt === 'string' ? raw.excerpt.replace(/\r\n?/g, '\n').trim() : '';

  const fallbackKind = page ? 'pdf' : rowStart ? 'csv' : section ? 'section' : 'excerpt';
  const kind = asTrimmedString(raw.kind, 40) ?? fallbackKind;

  return {
    id,
    kind,
    kindLabel: formatCitationKind(raw.kind ?? fallbackKind, page),
    title: asTrimmedString(raw.title, 200) ?? filename ?? 'Untitled source',
    excerpt: excerptRaw,
    url,
    urlRejected: rejected,
    company: asTrimmedString(raw.company, 120),
    year,
    page,
    document_id: documentId,
    filename,
    section,
    location,
    row_start: rowStart,
    row_end: rowEnd ?? rowStart,
    format,
  };
}

/**
 * Normalize a citations array safely.
 * @param {unknown} rawCitations
 */
export function normalizeCitations(rawCitations) {
  if (!Array.isArray(rawCitations)) {
    return [];
  }
  const normalized = [];
  for (let i = 0; i < rawCitations.length; i += 1) {
    const entry = normalizeCitation(rawCitations[i], i);
    if (entry) {
      normalized.push(entry);
    }
  }
  return normalized;
}

/**
 * Convert a tool trace item (string or arbitrary object) into safe display strings.
 * @param {unknown} raw
 * @param {number} index
 */
export function summarizeTool(raw, index) {
  if (typeof raw === 'string') {
    const label = asTrimmedString(raw, 120);
    return label ? { id: `tool-${index}`, label, detail: null, status: null } : null;
  }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }
  const label =
    asTrimmedString(raw.name, 100) ??
    asTrimmedString(raw.tool, 100) ??
    asTrimmedString(raw.title, 100) ??
    asTrimmedString(raw.label, 100) ??
    asTrimmedString(raw.type, 100) ??
    `Tool ${index + 1}`;
  const detail =
    asTrimmedString(raw.summary, 180) ??
    asTrimmedString(raw.message, 180) ??
    asTrimmedString(raw.detail, 180) ??
    asTrimmedString(raw.query, 180) ??
    asTrimmedString(raw.description, 180) ??
    null;
  const status = asTrimmedString(raw.status, 32);
  return { id: `tool-${index}`, label, detail, status };
}

/**
 * Normalize a tools array safely.
 * @param {unknown} rawTools
 */
export function normalizeTools(rawTools) {
  if (!Array.isArray(rawTools)) {
    return [];
  }
  const items = [];
  for (let i = 0; i < rawTools.length; i += 1) {
    const summary = summarizeTool(rawTools[i], i);
    if (summary) {
      items.push(summary);
    }
  }
  return items;
}
