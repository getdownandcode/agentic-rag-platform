export function formatBytes(bytes) {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) {
    return null;
  }
  if (bytes < 1024) {
    return `${Math.round(bytes)} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(bytes < 10 * 1024 * 1024 ? 1 : 0)} MB`;
}

export function formatDocumentMeta(doc) {
  const parts = [];
  const sizeLabel = formatBytes(doc?.size_bytes ?? doc?.size);
  if (sizeLabel) {
    parts.push(sizeLabel);
  }
  if (typeof doc?.row_count === 'number' && Number.isFinite(doc.row_count) && doc.row_count > 0) {
    parts.push(`${doc.row_count} ${doc.row_count === 1 ? 'row' : 'rows'}`);
  } else if (typeof doc?.page_count === 'number' && Number.isFinite(doc.page_count) && doc.page_count > 0) {
    parts.push(`${doc.page_count} ${doc.page_count === 1 ? 'page' : 'pages'}`);
  }
  if (typeof doc?.chunk_count === 'number' && Number.isFinite(doc.chunk_count) && doc.chunk_count > 0) {
    parts.push(`${doc.chunk_count} ${doc.chunk_count === 1 ? 'chunk' : 'chunks'}`);
  }
  return parts;
}

export function isIndexingStatus(status) {
  return status === 'queued' || status === 'indexing';
}

export function isNumericValue(value) {
  if (typeof value === 'number') {
    return Number.isFinite(value);
  }
  if (typeof value !== 'string') {
    return false;
  }
  const trimmed = value.trim();
  if (!trimmed) {
    return false;
  }
  return /^[-+$€£¥(]?\d[\d,]*(\.\d+)?%?\)?$/.test(trimmed);
}
