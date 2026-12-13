import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { join, dirname } from "node:path";
import type { EmbedderConfig } from "./embedder";

// ─── Types ───────────────────────────────────────────────────────────

/**
 * Default age (ms) after which the last successful sync counts as stale, so
 * the next session_search / session_list / session_read refreshes first.
 */
export const DEFAULT_STALE_AFTER_MS = 60 * 1000;

/** Longest a tool call waits for an on-demand refresh before it answers anyway. */
export const ON_DEMAND_WAIT_MS = 10 * 1000;

/** Default delay (ms) before the initial startup sync fires (0 = immediate). */
export const DEFAULT_INITIAL_DELAY_MS = 0;

/** Sync behaviour configuration. Mirrors EmbedderConfig nesting pattern. */
export interface SyncConfig {
  /**
   * Interval (ms) between periodic session index re-syncs.
   *
   * - Unset: no timer; the tools refresh on demand (see `staleAfter`).
   * - Positive value: sync fires every N milliseconds, and the tools do not
   *   refresh on demand.
   * - `-1`: disables automatic sync entirely, periodic and on demand
   *   (initial startup sync still runs).
   * - Any other non-positive value falls back to the default (on demand) with a warning.
   *
   * @default undefined (on-demand refresh)
   */
  interval?: number;
  /**
   * In on-demand mode (`interval` unset), session_search, session_list and
   * session_read first refresh the index when the last successful sync
   * started at least this many ms ago. A tool call waits at most 10 s for
   * the refresh, then answers from the index as it is. `0` refreshes before
   * every call. A negative value falls back to the default with a warning.
   *
   * @default 60000 (1 minute)
   */
  staleAfter?: number;
  /**
   * Delay (ms) before the initial startup sync fires after loading the index.
   *
   * - Positive value: wait N milliseconds before running the first sync.
   * - `0`: run immediately (default).
   * - `-1`: skip the initial startup sync entirely.
   * - Any other non-positive value falls back to the default (immediate) with a warning.
   *
   * @default 0 (immediate)
   */
  initialDelay?: number;
  /**
   * When true, automatically disable all sync (both initial and periodic)
   * if this pi process is detected as a subagent child or non-interactive
   * programmatic invocation.
   *
   * Detection signals (any one triggers):
   * - `PI_SUBAGENT_DEPTH > 0` (official pi-subagents child marker)
   * - `!process.stdin.isTTY` (non-interactive terminal)
   *
   * Useful for suppressing background sync in CI/CD pipelines, automated
   * tooling, or nested agent workflows where sync would waste resources.
   *
   * @default false
   */
  disableForChild?: boolean;
}

export interface Config {
  /** Extra session directories to scan (in addition to default) */
  extraSessionDirs: string[];
  /** Extra archive directories to scan (in addition to default) */
  extraArchiveDirs: string[];
  /**
   * Override the default session directory (replaces the built-in default,
   * which normally comes from `PI_SESSION_DIR` or `~/.pi/agent/sessions`).
   */
  sessionDir?: string;
  /**
   * Override the default archive directory (replaces the built-in default,
   * which normally comes from `PI_SESSION_ARCHIVE_DIR` or
   * `~/.pi/agent/sessions-archive`).
   */
  archiveDir?: string;
  /** Explicit Antigravity brain root directories (overrides default ~/.gemini/antigravity-cli/brain and ~/.gemini/antigravity/brain). */
  antigravityDirs?: string[];
  /** Enable Antigravity session discovery (default true). */
  antigravityEnabled?: boolean;
  /** Include Antigravity subagent sessions (default false). */
  includeSubagents?: boolean;
  /** Optional sync configuration — controls periodic re-sync behaviour. */
  sync?: SyncConfig;
  /** Optional primer configuration — controls session-primer injection at session_start. */
  primer?: { enabled?: boolean };
  /** Optional embedder configuration — enables hybrid search when set */
  embedder?: EmbedderConfig;
  /**
   * Fusion strategy used when combining cosine (vector) and FTS ranks.
   *
   * - `"rrf"` (default): Reciprocal Rank Fusion — blends both arms equally.
   *   Works well for English corpora where FTS adds genuine recall.
   * - `"vector-primary"`: Preserve cosine order; append top-5 FTS hits that
   *   the vector arm missed. Recommended for non-English corpora where FTS
   *   adds noise and demotes correct vector results.
   *
   * @default "rrf"
   */
  fusion?: "rrf" | "vector-primary";
}

export interface ConfigFile {
  extraSessionDirs?: string[];
  extraArchiveDirs?: string[];
  /**
   * Override the default session directory.
   * @see Config.sessionDir
   */
  sessionDir?: string;
  /**
   * Override the default archive directory.
   * @see Config.archiveDir
   */
  archiveDir?: string;
  /** Explicit Antigravity brain root directories. */
  antigravityDirs?: string[];
  /** Enable Antigravity session discovery (default true). */
  antigravityEnabled?: boolean;
  /** Include Antigravity subagent sessions (default false). */
  includeSubagents?: boolean;
  /** Nested sync settings. */
  sync?: {
    /** Interval in ms; unset = on-demand refresh; -1 disables auto-sync; other non-positive values fall back to default. */
    interval?: number;
    /** On-demand mode: refresh before a tool answers when the last sync is this many ms old. */
    staleAfter?: number;
    /** Delay in ms before initial sync; 0 = immediate, -1 = skip entirely. */
    initialDelay?: number;
    /** Auto-disable sync when running as a subagent child or non-interactively. */
    disableForChild?: boolean;
  };
  /** Nested primer settings. Set { enabled: false } to disable the "Recent Sessions" injection at session_start. */
  primer?: { enabled?: boolean };
  embedder?: EmbedderConfig;
  /**
   * Fusion strategy. See `Config.fusion` for details.
   * @default "rrf"
   */
  fusion?: "rrf" | "vector-primary";
}

// ─── Paths ───────────────────────────────────────────────────────────

// Lazy lookups so HOME changes at runtime (tests, sandboxes) are honored.
function globalConfigDir(): string {
  return join(homedir(), ".pi", "session-search");
}
function globalConfigFile(): string {
  return join(globalConfigDir(), "config.json");
}
function globalIndexDir(): string {
  return join(globalConfigDir(), "index");
}

/**
 * Resolve a project-local base directory for pi-session-search storage.
 *
 * Resolution order (highest priority first):
 *   1. {cwd}/.pi/settings.json → "pi-session-search".localPath
 *   2. {cwd}/.pi/settings.json → "pi-total-recall".localPath → {localPath}/session-search
 *
 * When set, config is stored at {base}/config.json and index at {base}/index.
 *
 * Intentionally does NOT relocate the session *source* directories
 * (~/.pi/agent/sessions, ~/.pi/agent/sessions-archive) — those are pi's
 * own session files and a project-local override would point at an empty
 * directory.
 *
 * Returns null when no project-local override is configured.
 */
/**
 * Emit a warning when a settings block contains keys outside a known
 * schema. Catches silent typos like `LocalPath` vs `localPath` — an unknown
 * key is usually a misspelled known key that got silently ignored, leaving
 * the user wondering why their config didn't take effect.
 *
 * Logs to stderr (console.error) since this runs at startup; ctx.ui isn't
 * reliably available here and the caller is in a code path that can't
 * easily surface a UI notification.
 */
function warnUnknownKeys(block: unknown, blockName: string, knownKeys: readonly string[]): void {
  if (!block || typeof block !== "object") return;
  const unknown = Object.keys(block as Record<string, unknown>).filter((k) => !knownKeys.includes(k));
  if (unknown.length === 0) return;
  console.error(
    `pi-session-search: ignoring unknown key(s) in settings.json "${blockName}" block: ${unknown.join(", ")} (expected: ${knownKeys.join(", ")})`,
  );
}

// Keys pi-session-search reads from settings.json. The bulk of config lives
// in a separate config.json (see getConfigPath) — only localPath comes from
// the settings.json block directly.
const PI_SESSION_SEARCH_SETTINGS_KEYS = ["localPath"] as const;
const PI_TOTAL_RECALL_KNOWN_KEYS = ["localPath"] as const;

export function resolveLocalBase(cwd?: string): string | null {
  if (!cwd) return null;
  try {
    const raw = readFileSync(join(cwd, ".pi", "settings.json"), "utf-8");
    const settings = JSON.parse(raw) ?? {};

    // Package-specific override wins.
    const ss = settings["pi-session-search"];
    warnUnknownKeys(ss, "pi-session-search", PI_SESSION_SEARCH_SETTINGS_KEYS);
    if (ss && typeof ss === "object" && typeof ss.localPath === "string" && ss.localPath) {
      return ss.localPath;
    }

    // pi-total-recall cascade.
    const tr = settings["pi-total-recall"];
    warnUnknownKeys(tr, "pi-total-recall", PI_TOTAL_RECALL_KNOWN_KEYS);
    if (tr && typeof tr === "object" && typeof tr.localPath === "string" && tr.localPath) {
      return join(tr.localPath, "session-search");
    }
  } catch {
    // No settings file, unreadable, or malformed — fall through to global.
  }
  return null;
}

export function getConfigPath(cwd?: string): string {
  const base = resolveLocalBase(cwd);
  if (base) return join(base, "config.json");
  return globalConfigFile();
}

export function getIndexDir(cwd?: string): string {
  const base = resolveLocalBase(cwd);
  if (base) return join(base, "index");
  return globalIndexDir();
}

// ─── Load / Save ─────────────────────────────────────────────────────

export function loadConfig(cwd?: string): Config | null {
  const configFile = getConfigPath(cwd);
  if (!existsSync(configFile)) return null;

  const raw = readFileSync(configFile, "utf8");
  let file: ConfigFile;
  try {
    file = JSON.parse(raw) as ConfigFile;
  } catch {
    return null;
  }

  const rawInterval = file.sync?.interval;
  const rawInitialDelay = file.sync?.initialDelay;
  const rawStaleAfter = file.sync?.staleAfter;
  const rawDisableForChild = file.sync?.disableForChild;
  let syncCfg: SyncConfig | undefined;
  const syncFields: SyncConfig = {};
  if (typeof rawInterval === "number") syncFields.interval = rawInterval;
  if (typeof rawInitialDelay === "number") syncFields.initialDelay = rawInitialDelay;
  if (typeof rawStaleAfter === "number") syncFields.staleAfter = rawStaleAfter;
  if (typeof rawDisableForChild === "boolean") syncFields.disableForChild = rawDisableForChild;
  if (Object.keys(syncFields).length > 0) syncCfg = syncFields;

  const antigravityDirs = Array.isArray(file.antigravityDirs)
    ? file.antigravityDirs
        .filter((d): d is string => typeof d === "string" && d.trim().length > 0)
        .map((d) => d.trim())
    : undefined;
  const antigravityEnabled =
    typeof file.antigravityEnabled === "boolean" ? file.antigravityEnabled : undefined;
  const includeSubagents =
    typeof file.includeSubagents === "boolean" ? file.includeSubagents : undefined;

  return {
    extraSessionDirs: file.extraSessionDirs ?? [],
    extraArchiveDirs: file.extraArchiveDirs ?? [],
    sessionDir: typeof file.sessionDir === "string" && file.sessionDir ? file.sessionDir : undefined,
    archiveDir: typeof file.archiveDir === "string" && file.archiveDir ? file.archiveDir : undefined,
    antigravityDirs,
    antigravityEnabled,
    includeSubagents,
    sync: syncCfg,
    primer: file.primer,
    embedder: file.embedder,
    fusion: file.fusion === "vector-primary" ? "vector-primary" : "rrf",
  };
}

export function saveConfig(file: ConfigFile, cwd?: string): void {
  const configFile = getConfigPath(cwd);
  mkdirSync(dirname(configFile), { recursive: true });
  writeFileSync(configFile, JSON.stringify(file, null, 2), "utf8");
}

// ─── Sync policy resolution ──────────────────────────────────────────

/**
 * How the index stays fresh after the startup sync.
 *
 * - `on-demand`: no timer; the tools refresh first when the index is stale.
 * - `timer`: a periodic sync every `intervalMs` (no on-demand refresh).
 * - `disabled`: neither; only the startup sync and /session-sync.
 */
export type SyncAction =
  | { mode: "on-demand"; fallback?: boolean }
  | { mode: "timer"; intervalMs: number }
  | { mode: "disabled" };

/**
 * Map the raw `sync.interval` config value to a sync mode.
 *
 * - `undefined` → on-demand, silently (the default)
 * - `-1` → disabled
 * - `> 0` → timer every N ms (the pre-on-demand behaviour, kept on request)
 * - other ≤ 0 → on-demand with `fallback: true` (warn)
 */
export function resolveSyncAction(rawInterval?: number): SyncAction {
  if (rawInterval === undefined) return { mode: "on-demand" };
  if (rawInterval === -1) return { mode: "disabled" };
  if (rawInterval <= 0) return { mode: "on-demand", fallback: true };
  return { mode: "timer", intervalMs: rawInterval };
}

/**
 * Map the raw `sync.staleAfter` config value to the on-demand threshold.
 *
 * - `undefined` → default, silently
 * - `>= 0` → that many ms (0 refreshes before every call)
 * - `< 0` → default with `fallback: true` (warn)
 */
export function resolveStaleAfter(raw?: number): { staleAfterMs: number; fallback?: boolean } {
  if (raw === undefined) return { staleAfterMs: DEFAULT_STALE_AFTER_MS };
  if (raw < 0) return { staleAfterMs: DEFAULT_STALE_AFTER_MS, fallback: true };
  return { staleAfterMs: raw };
}

/**
 * Resolve the initial startup sync delay and return the action.
 *
 * - `undefined` → silent default immediate (no warning)
 * - `-1` → `{ skip: true }` (no initial sync)
 * - `>= 0` → `{ skip: false, delayMs: <value> }` (sync after N ms, 0 = immediate)
 * - other < 0 → `{ skip: false, delayMs: DEFAULT, fallback: true }` (warn + default)
 */
export function resolveInitialSyncAction(rawDelay?: number): {
  skip: boolean;
  delayMs?: number;
  fallback?: boolean;
} {
  if (rawDelay === undefined)
    return { skip: false, delayMs: DEFAULT_INITIAL_DELAY_MS };
  if (rawDelay === -1) return { skip: true };
  if (rawDelay < 0) {
    return { skip: false, delayMs: DEFAULT_INITIAL_DELAY_MS, fallback: true };
  }
  return { skip: false, delayMs: rawDelay };
}
