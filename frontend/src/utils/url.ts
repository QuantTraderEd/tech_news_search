/** URL safety helpers: only http(s) links/images from backend data are ever rendered. */

export function safeExternalUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') return parsed.href;
  } catch {
    return null;
  }
  return null;
}

/** Compact URL for display: host + path (no scheme / trailing slash), truncated. */
export function displayUrl(raw: string, max = 72): string {
  try {
    const parsed = new URL(raw);
    const text = `${parsed.host}${parsed.pathname === '/' ? '' : parsed.pathname}${parsed.search}`;
    return text.length > max ? `${text.slice(0, max - 1)}…` : text;
  } catch {
    return raw.length > max ? `${raw.slice(0, max - 1)}…` : raw;
  }
}
