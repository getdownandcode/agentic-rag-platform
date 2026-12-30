export const MAX_QUESTION_LENGTH = 1000;

export const POLL_INTERVAL_MS = 1200;

export const ACCEPTED_FORMATS = ['.pdf', '.docx', '.txt', '.md', '.markdown', '.csv'];

export const ACCEPTED_INPUT_ATTR = ACCEPTED_FORMATS.join(',');

export const HARBORDESK_SAMPLE_COLLECTION = 'harbordesk';
export const HARBORDESK_SAMPLE_WORKSPACE_ID = 'sample';

const HARBORDESK_PROMPTS = [
  {
    id: 'harbordesk-enterprise-pricing',
    label: 'Find Enterprise pricing and seat minimum',
    prompt: 'How much does the HarborDesk Enterprise Plan cost per seat per month, and what is the minimum seat count?',
    filenames: ['harbordesk-pricing-sla-2026.pdf'],
  },
  {
    id: 'harbordesk-cancellation',
    label: 'Compare the two cancellation policies',
    prompt: 'How many days of written cancellation notice are required before renewal?',
    filenames: ['harbordesk-pricing-sla-2026.pdf', 'harbordesk-enterprise-addendum.docx'],
  },
  {
    id: 'harbordesk-outage',
    label: 'Check the requirements for an EU outage',
    prompt: 'For an EU Enterprise outage, how long are audit logs retained and how quickly must the postmortem be published?',
    filenames: ['harbordesk-security-handbook.md', 'harbordesk-incident-runbook.txt'],
  },
  {
    id: 'harbordesk-cloud-spend',
    label: 'Compare cloud spend in us-east and eu-west',
    prompt: 'In harbordesk-q3-cloud-spend.csv, compare the total monthly_cost_usd for us-east versus eu-west and give the difference.',
    filenames: ['harbordesk-q3-cloud-spend.csv'],
  },
];

export const DEFAULT_CONFIG = {
  auth_enabled: false,
  allow_registration: true,
  uploads_enabled: false,
  sandbox_mode: false,
  sandbox_ttl_seconds: 900,
  sandbox_max_docs: 6,
  sandbox_max_upload_bytes: 4 * 1024 * 1024,
  sample_enabled: true,
  retrieval_mode: 'hybrid',
  provider: null,
  max_upload_bytes: 25 * 1024 * 1024,
  accepted_formats: ACCEPTED_FORMATS,
};

export const STATUS_META = {
  queued: { label: 'Queued', tone: 'warning' },
  indexing: { label: 'Indexing', tone: 'info' },
  ready: { label: 'Ready', tone: 'success' },
  failed: { label: 'Failed', tone: 'danger' },
};

export const FORMAT_LABELS = {
  pdf: 'PDF',
  docx: 'DOCX',
  txt: 'TXT',
  md: 'MD',
  markdown: 'MD',
  csv: 'CSV',
};

export function normalizeFormat(rawFormat, filename = '') {
  const fromField = typeof rawFormat === 'string' ? rawFormat.trim().toLowerCase().replace(/^\./, '') : '';
  if (fromField) {
    return fromField === 'markdown' ? 'md' : fromField;
  }
  if (typeof filename === 'string') {
    const dotIndex = filename.lastIndexOf('.');
    if (dotIndex !== -1 && dotIndex < filename.length - 1) {
      const ext = filename.slice(dotIndex + 1).trim().toLowerCase();
      return ext === 'markdown' ? 'md' : ext;
    }
  }
  return '';
}

export function getFormatBadgeLabel(rawFormat, filename = '') {
  const normalized = normalizeFormat(rawFormat, filename);
  if (normalized && FORMAT_LABELS[normalized]) {
    return FORMAT_LABELS[normalized];
  }
  return normalized ? normalized.toUpperCase().slice(0, 6) : 'FILE';
}

export function buildPromptSuggestions(documents = []) {
  const ready = documents.filter((doc) => doc && doc.status === 'ready');
  if (ready.length === 0) {
    return [];
  }

  const readyFilenames = new Set(ready.map((doc) => doc.filename));
  const sampleSuggestions = HARBORDESK_PROMPTS.filter(({ filenames }) =>
    filenames.every((filename) => readyFilenames.has(filename)),
  );
  if (sampleSuggestions.length > 0) {
    return sampleSuggestions;
  }

  const first = ready[0];
  const firstName = first.filename || first.title || 'the uploaded file';
  const hasCsv = ready.some((doc) => normalizeFormat(doc.format, doc.filename) === 'csv');
  const suggestions = [
    {
      id: 'summarize-primary',
      label: 'Summarize a file',
      prompt: `Summarize the key points, figures, and open items in ${firstName}.`,
    },
  ];

  if (ready.length >= 2) {
    const secondName = ready[1].filename || ready[1].title || 'the second file';
    suggestions.push({
      id: 'compare-two',
      label: 'Compare two files',
      prompt: `Compare ${firstName} and ${secondName}, highlighting differences or discrepancies with citations.`,
    });
  } else {
    suggestions.push({
      id: 'extract-details',
      label: 'Find key facts',
      prompt: `List the main dates, entities, rules, or metrics documented in ${firstName} with exact locations.`,
    });
  }

  if (hasCsv) {
    const csvDoc = ready.find((doc) => normalizeFormat(doc.format, doc.filename) === 'csv');
    const csvName = csvDoc?.filename || 'the CSV file';
    suggestions.push({
      id: 'calculate-csv',
      label: 'Calculate from a CSV',
      prompt: `Summarize totals, averages, and notable outliers from ${csvName}, showing your calculation inputs table.`,
    });
  } else {
    suggestions.push({
      id: 'cross-check',
      label: 'Check for contradictions',
      prompt: 'Are there any conflicting claims, numbers, or policies across the selected documents?',
    });
  }

  return suggestions;
}
