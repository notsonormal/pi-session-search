import {
  existsSync,
  readdirSync,
  readFileSync,
  statSync,
} from "node:fs";
import { homedir } from "node:os";
import { basename, delimiter, dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";
import type { ParsedSession, ToolCallSummary } from "../parser";
import { cwdToProjectSlug } from "../utils";

// ─── Types ───────────────────────────────────────────────────────────

export interface AgyConversationMeta {
  conversationId: string;
  title: string;
  workspaceUris: string[];
  agentName: string;
  parentConversationId: string;
  nestingDepth: number;
}

export interface AgyDiscoveryOptions {
  antigravityDirs?: string[];
  antigravityEnabled?: boolean;
  includeSubagents?: boolean;
  /** Passed through from FtsSessionIndex/SessionIndex/discoverSessionFiles for test isolation. */
  sessionDir?: string;
}

export interface AgyDiscoveredFile {
  file: string;
  archived: false;
  source: "agy";
  agyMeta: AgyConversationMeta | null;
  hasAgyMeta: true;
}

export interface AgyParseOptions {
  agyMeta?: AgyConversationMeta | null;
  hasAgyMeta?: boolean;
  includeSubagents?: boolean;
}

// ─── Constants & Helpers ─────────────────────────────────────────────

const MAX_ASSISTANT_TEXT = 50_000;
const AGY_ENTRY_TYPES = new Set([
  "USER_INPUT",
  "PLANNER_RESPONSE",
  "CHECKPOINT",
  "GENERIC",
  "SYSTEM_MESSAGE",
]);

function currentHome(): string {
  return process.env.HOME || homedir();
}

function expandHome(p: string): string {
  const home = currentHome();
  if (p === "~") return home;
  if (p.startsWith("~/")) return join(home, p.slice(2));
  return p;
}

function cleanLine(line: string): string {
  return line.replace(/^\uFEFF/, "").trim();
}

/**
 * Default Antigravity brain root directories (CLI + desktop IDE).
 */
export function getDefaultAntigravityDirs(): string[] {
  const home = currentHome();
  return [
    join(home, ".gemini", "antigravity-cli", "brain"),
    join(home, ".gemini", "antigravity", "brain"),
  ];
}

/**
 * Resolve effective Antigravity brain roots while enforcing test isolation:
 *
 * - If `antigravityEnabled === false`, returns `[]`.
 * - If `antigravityDirs` or `ANTIGRAVITY_BRAIN_DIRS` is explicitly provided, uses those.
 * - Otherwise, if `sessionDir` or `PI_SESSION_DIR` is explicitly set, returns `[]`
 *   so isolated tests using temp session directories never pick up host `~/.gemini/*` data.
 * - Otherwise, returns the default `~/.gemini/antigravity-cli/brain` and
 *   `~/.gemini/antigravity/brain` roots.
 */
export function resolveAntigravityDirs(options?: AgyDiscoveryOptions): string[] {
  if (options?.antigravityEnabled === false) return [];

  let rawDirs: string[] | undefined;
  if (options?.antigravityDirs !== undefined) {
    rawDirs = options.antigravityDirs;
  } else if (process.env.ANTIGRAVITY_BRAIN_DIRS) {
    const envDirs = process.env.ANTIGRAVITY_BRAIN_DIRS
      .split(delimiter)
      .map((s) => s.trim())
      .filter(Boolean);
    if (envDirs.length > 0) rawDirs = envDirs;
  }

  if (rawDirs === undefined) {
    if (options?.sessionDir !== undefined || Boolean(process.env.PI_SESSION_DIR)) {
      return [];
    }
    rawDirs = getDefaultAntigravityDirs();
  }

  const seen = new Set<string>();
  const resolved: string[] = [];
  for (const dir of rawDirs) {
    const trimmed = dir.trim();
    if (!trimmed) continue;
    const abs = resolve(expandHome(trimmed));
    if (seen.has(abs)) continue;
    seen.add(abs);
    resolved.push(abs);
  }
  return resolved;
}

/**
 * Check whether a file path matches `<brainRoot>/<uuid>/.system_generated/logs/transcript.jsonl`.
 */
export function isAgyTranscriptPath(file: string): boolean {
  const logsDir = dirname(file);
  const sysGenDir = dirname(logsDir);
  return (
    basename(file) === "transcript.jsonl" &&
    basename(logsDir) === "logs" &&
    basename(sysGenDir) === ".system_generated"
  );
}

/**
 * Extract `<uuid>` from `<brainRoot>/<uuid>/.system_generated/logs/transcript.jsonl`
 * in O(1) without touching the filesystem.
 */
export function agySessionIdFromPath(file: string): string | null {
  if (!isAgyTranscriptPath(file)) return null;
  const id = basename(dirname(dirname(dirname(file))));
  if (!id || id === "." || id === "/") return null;
  return id;
}

/**
 * Check whether parsed JSONL lines look like an Antigravity transcript.
 */
export function isAgyTranscriptContent(entries: unknown[]): boolean {
  for (const entry of entries) {
    if (!entry || typeof entry !== "object") continue;
    const rec = entry as Record<string, unknown>;
    if (typeof rec.type === "string" && AGY_ENTRY_TYPES.has(rec.type)) return true;
    if (typeof rec.step_index === "number" && typeof rec.created_at === "string") return true;
  }
  return false;
}

// ─── Metadata DB ─────────────────────────────────────────────────────

const META_SELECT_COLS =
  "conversation_id, title, workspace_uris, agent_name, parent_conversation_id, nesting_depth";

function parseWorkspaceUris(raw: unknown): string[] {
  if (typeof raw !== "string" || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((u): u is string => typeof u === "string" && u.trim().length > 0);
    }
  } catch {
    // ignore malformed JSON
  }
  return [];
}

function rowToMeta(r: Record<string, unknown>): AgyConversationMeta {
  return {
    conversationId: String(r.conversation_id ?? ""),
    title: typeof r.title === "string" ? r.title : String(r.title ?? ""),
    workspaceUris: parseWorkspaceUris(r.workspace_uris),
    agentName: typeof r.agent_name === "string" ? r.agent_name : String(r.agent_name ?? ""),
    parentConversationId:
      typeof r.parent_conversation_id === "string"
        ? r.parent_conversation_id
        : String(r.parent_conversation_id ?? ""),
    nestingDepth: Number(r.nesting_depth ?? 0) || 0,
  };
}

function queryMetaRows(db: DatabaseSync, whereId?: string): Record<string, unknown>[] {
  const suffix = whereId !== undefined ? " WHERE conversation_id = ? LIMIT 1" : "";
  for (const table of ["conversation_summaries", "conversations"]) {
    try {
      const stmt = db.prepare(`SELECT ${META_SELECT_COLS} FROM ${table}${suffix}`);
      return (whereId !== undefined ? stmt.all(whereId) : stmt.all()) as Record<string, unknown>[];
    } catch {
      // Table may not exist in this DB schema — try next or tolerate gracefully
    }
  }
  return [];
}

/**
 * Load conversation metadata once per brain root from sibling `../conversation_summaries.db`.
 * Tolerates missing, locked, or unreadable databases gracefully.
 */
export function loadAgyMetadataMap(brainRoot: string): Map<string, AgyConversationMeta> {
  const out = new Map<string, AgyConversationMeta>();
  const dbPath = join(dirname(resolve(brainRoot)), "conversation_summaries.db");
  if (!existsSync(dbPath)) return out;

  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(dbPath, { readOnly: true });
    db.exec("PRAGMA busy_timeout = 2000");
    for (const row of queryMetaRows(db)) {
      const meta = rowToMeta(row);
      if (meta.conversationId) out.set(meta.conversationId, meta);
    }
  } catch {
    // Missing or unreadable DB — fall back to empty metadata map
  } finally {
    try {
      db?.close();
    } catch {
      // ignore close error
    }
  }
  return out;
}

/**
 * Single-session metadata lookup when `parseAgySession` or `readAgyConversation`
 * is invoked directly on a transcript file outside batch discovery.
 */
export function loadAgyMetadataForFile(file: string): AgyConversationMeta | null {
  const id = agySessionIdFromPath(file);
  if (!id) return null;
  const brainRoot = dirname(dirname(dirname(dirname(resolve(file)))));
  const dbPath = join(dirname(brainRoot), "conversation_summaries.db");
  if (!existsSync(dbPath)) return null;

  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(dbPath, { readOnly: true });
    db.exec("PRAGMA busy_timeout = 2000");
    const rows = queryMetaRows(db, id);
    return rows.length > 0 ? rowToMeta(rows[0]) : null;
  } catch {
    return null;
  } finally {
    try {
      db?.close();
    } catch {
      // ignore close error
    }
  }
}

// ─── Discovery ───────────────────────────────────────────────────────

/**
 * Discover Antigravity `transcript.jsonl` files under all active brain roots.
 */
export function discoverAgySessionFiles(options?: AgyDiscoveryOptions): AgyDiscoveredFile[] {
  const roots = resolveAntigravityDirs(options);
  if (roots.length === 0) return [];

  const includeSubagents = options?.includeSubagents ?? false;
  const results: AgyDiscoveredFile[] = [];

  for (const brainRoot of roots) {
    if (!existsSync(brainRoot)) continue;

    const candidates: { id: string; file: string }[] = [];
    try {
      for (const entry of readdirSync(brainRoot, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const transcriptPath = join(
          brainRoot,
          entry.name,
          ".system_generated",
          "logs",
          "transcript.jsonl",
        );
        if (existsSync(transcriptPath)) {
          candidates.push({ id: entry.name, file: transcriptPath });
        }
      }
    } catch {
      continue;
    }

    if (candidates.length === 0) continue;

    const metaMap = loadAgyMetadataMap(brainRoot);
    for (const { id, file } of candidates) {
      const meta = metaMap.get(id) ?? null;
      const isSubagent = meta
        ? meta.nestingDepth > 0 || meta.parentConversationId !== ""
        : false;
      if (isSubagent && !includeSubagents) continue;

      results.push({
        file,
        archived: false,
        source: "agy",
        agyMeta: meta,
        hasAgyMeta: true,
      });
    }
  }

  return results;
}

// ─── Parsing & Text Extraction ───────────────────────────────────────

/**
 * Safely unwrap double-JSON-encoded AGY tool call arg values
 * (e.g. `"\"/workspace/foo.ts\""` → `"/workspace/foo.ts"`).
 */
export function unwrapAgyArg(val: unknown): unknown {
  if (typeof val !== "string") return val;
  try {
    return JSON.parse(val);
  } catch {
    return val;
  }
}

function stripMetadataTags(text: string): string {
  return text
    .replace(/<ADDITIONAL_METADATA>[\s\S]*?<\/ADDITIONAL_METADATA>/gi, "")
    .replace(/<SKILL>[\s\S]*?<\/SKILL>/gi, "")
    .replace(/<USER_SETTINGS_CHANGE>[\s\S]*?<\/USER_SETTINGS_CHANGE>/gi, "");
}

/**
 * Extract the user's prompt from an AGY `USER_INPUT` content payload.
 * Pulls `<USER_REQUEST>...</USER_REQUEST>` body while stripping metadata and inlined skills,
 * falling back to trimmed content when tags are absent.
 */
export function extractAgyUserRequest(content: string): string {
  if (typeof content !== "string") return "";
  const matches: string[] = [];
  const re = /<USER_REQUEST>([\s\S]*?)<\/USER_REQUEST>/gi;
  let m: RegExpExecArray | null;
  while ((m = re.exec(content)) !== null) {
    const cleaned = stripMetadataTags(m[1]).trim();
    if (cleaned) matches.push(cleaned);
  }
  if (matches.length > 0) return matches.join("\n");

  return stripMetadataTags(content)
    .replace(/<\/?USER_REQUEST>/gi, "")
    .trim();
}

/**
 * Extract the kickoff prompt from a subagent `SYSTEM_MESSAGE` entry.
 */
export function extractAgySystemPrompt(content: string): string {
  if (typeof content !== "string") return "";
  const match = /<SYSTEM_MESSAGE>([\s\S]*?)<\/SYSTEM_MESSAGE>/i.exec(content);
  const body = (match ? match[1] : content).trim();
  const contentIdx = body.indexOf("content=");
  if (body.startsWith("[Message]") && contentIdx !== -1) {
    return body.slice(contentIdx + "content=".length).trim();
  }
  return body;
}

function uriToPath(uri: string): string {
  const trimmed = uri.trim();
  if (!trimmed) return "";
  let p = "";
  if (trimmed.startsWith("file://")) {
    try {
      p = fileURLToPath(trimmed);
    } catch {
      const stripped = trimmed.slice("file://".length);
      p = stripped.startsWith("/") ? stripped : "";
    }
  } else if (trimmed.startsWith("/")) {
    p = trimmed;
  }
  if (p.length > 1) p = p.replace(/\/+$/, "");
  return p;
}

function longestCommonDir(paths: string[]): string {
  const dirs = paths
    .filter((p) => typeof p === "string" && p.startsWith("/"))
    .map((p) => {
      const d = dirname(p);
      return d.length > 1 ? d.replace(/\/+$/, "") : d;
    });
  if (dirs.length === 0) return "";

  const splitDirs = dirs.map((d) => d.split("/").filter(Boolean));
  let prefix = splitDirs[0];
  for (let i = 1; i < splitDirs.length; i++) {
    const segs = splitDirs[i];
    let j = 0;
    while (j < prefix.length && j < segs.length && prefix[j] === segs[j]) {
      j++;
    }
    prefix = prefix.slice(0, j);
    if (prefix.length === 0) return "";
  }
  return prefix.length > 0 ? "/" + prefix.join("/") : "";
}

function resolveAgyCwd(
  meta: AgyConversationMeta | null,
  filesRead: string[],
  filesModified: string[],
): string {
  if (meta?.workspaceUris?.length) {
    for (const uri of meta.workspaceUris) {
      const p = uriToPath(uri);
      if (p) return p;
    }
  }
  return longestCommonDir([...filesRead, ...filesModified]);
}

function unwrapArgsObject(rawArgs: unknown): Record<string, unknown> | null {
  const unwrapped = unwrapAgyArg(rawArgs);
  if (!unwrapped || typeof unwrapped !== "object" || Array.isArray(unwrapped)) return null;
  return unwrapped as Record<string, unknown>;
}

function readToolStringArg(args: Record<string, unknown> | null, keys: string[]): string | null {
  if (!args) return null;
  for (const key of keys) {
    if (!(key in args)) continue;
    const unwrapped = unwrapAgyArg(args[key]);
    if (typeof unwrapped === "string" && unwrapped.trim()) {
      return unwrapped.trim();
    }
  }
  return null;
}

function parseAgyLines(raw: string): Record<string, any>[] {
  const entries: Record<string, any>[] = [];
  for (const line of raw.split("\n")) {
    const cleaned = cleanLine(line);
    if (!cleaned) continue;
    try {
      const obj = JSON.parse(cleaned);
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        entries.push(obj);
      }
    } catch {
      // skip malformed lines
    }
  }
  return entries;
}

/**
 * Parse an Antigravity `transcript.jsonl` file into a unified `ParsedSession`.
 */
export function parseAgySession(
  file: string,
  options?: AgyParseOptions,
): ParsedSession | null {
  let raw: string;
  try {
    raw = readFileSync(file, "utf8");
  } catch {
    return null;
  }

  const entries = parseAgyLines(raw);
  if (entries.length === 0 || !isAgyTranscriptContent(entries)) return null;

  const meta = options?.hasAgyMeta
    ? (options.agyMeta ?? null)
    : options?.agyMeta !== undefined
      ? options.agyMeta
      : loadAgyMetadataForFile(file);

  const id =
    agySessionIdFromPath(file) ??
    (meta?.conversationId || basename(dirname(file)) || basename(file));

  const models = new Set<string>();
  const toolCallMap = new Map<string, number>();
  const filesRead = new Set<string>();
  const filesModified = new Set<string>();
  const userMessages: string[] = [];
  const compactionSummaries: string[] = [];
  let assistantText = "";
  let firstTimestamp = "";
  let lastTimestamp = "";
  let totalTokens = 0;
  let userMsgCount = 0;
  let assistantMsgCount = 0;
  let firstSystemKickoff = "";

  for (const entry of entries) {
    if (typeof entry.created_at === "string" && entry.created_at) {
      if (!firstTimestamp) firstTimestamp = entry.created_at;
      lastTimestamp = entry.created_at;
    }

    switch (entry.type) {
      case "USER_INPUT": {
        userMsgCount++;
        const text = extractAgyUserRequest(entry.content ?? "");
        if (text) userMessages.push(text);
        break;
      }

      case "SYSTEM_MESSAGE": {
        if (!firstSystemKickoff && typeof entry.content === "string") {
          const prompt = extractAgySystemPrompt(entry.content);
          if (prompt) firstSystemKickoff = prompt;
        }
        break;
      }

      case "PLANNER_RESPONSE": {
        assistantMsgCount++;
        if (typeof entry.model === "string" && entry.model.trim()) {
          models.add(entry.model.trim());
        }
        const inTok = typeof entry.input_tokens === "number" ? entry.input_tokens : 0;
        const outTok = typeof entry.output_tokens === "number" ? entry.output_tokens : 0;
        totalTokens += inTok + outTok;

        if (
          typeof entry.content === "string" &&
          entry.content.length > 0 &&
          assistantText.length < MAX_ASSISTANT_TEXT
        ) {
          assistantText += entry.content + "\n";
        }

        if (Array.isArray(entry.tool_calls)) {
          for (const tc of entry.tool_calls) {
            if (!tc || typeof tc !== "object") continue;
            const toolName = typeof tc.name === "string" ? tc.name : "";
            if (!toolName) continue;
            toolCallMap.set(toolName, (toolCallMap.get(toolName) ?? 0) + 1);

            const args = unwrapArgsObject(tc.args);
            if (toolName === "read_file") {
              const path = readToolStringArg(args, ["Path"]);
              if (path) filesRead.add(path);
            } else if (toolName === "edit_file" || toolName === "write_file") {
              const path = readToolStringArg(args, ["Path", "TargetFile"]);
              if (path) filesModified.add(path);
            }
          }
        }
        break;
      }

      case "CHECKPOINT": {
        if (typeof entry.content === "string" && entry.content.trim()) {
          compactionSummaries.push(entry.content);
        }
        break;
      }
    }
  }

  if (userMsgCount === 0 && options?.includeSubagents && firstSystemKickoff) {
    userMsgCount = 1;
    userMessages.push(firstSystemKickoff);
  }

  if (!firstTimestamp) {
    try {
      firstTimestamp = statSync(file).mtime.toISOString();
    } catch {
      firstTimestamp = "";
    }
  }
  if (!lastTimestamp) lastTimestamp = firstTimestamp;

  const filesReadList = Array.from(filesRead).slice(0, 100);
  const filesModifiedList = Array.from(filesModified).slice(0, 100);
  const cwd = resolveAgyCwd(meta, filesReadList, filesModifiedList);
  const projectSlug = cwd ? cwdToProjectSlug(cwd) : "unknown";
  const name = meta?.title?.trim() ? meta.title.trim() : undefined;

  const toolCalls: ToolCallSummary[] = Array.from(toolCallMap.entries())
    .map(([tName, count]) => ({ name: tName, count }))
    .sort((a, b) => b.count - a.count);

  return {
    file,
    id,
    source: "agy",
    startedAt: firstTimestamp,
    endedAt: lastTimestamp,
    cwd,
    name,
    archived: false,
    projectSlug,
    models: Array.from(models),
    userMessageCount: userMsgCount,
    assistantMessageCount: assistantMsgCount,
    toolCalls,
    filesRead: filesReadList,
    filesModified: filesModifiedList,
    firstUserMessage: userMessages[0] ?? "",
    userMessages,
    assistantText: assistantText.slice(0, MAX_ASSISTANT_TEXT),
    compactionSummaries,
    branchSummaries: [],
    totalCost: 0,
    totalTokens,
  };
}

// ─── Conversation Reader ─────────────────────────────────────────────

const PRIORITY_ARG_KEYS = [
  "Path",
  "TargetFile",
  "CommandLine",
  "query",
  "Action",
  "Prompt",
  "Recipient",
  "Message",
];

function summarizeAgyArgs(rawArgs: unknown): string {
  const args = unwrapArgsObject(rawArgs);
  if (!args) return "";

  const entries = Object.entries(args).sort(([a], [b]) => {
    const ai = PRIORITY_ARG_KEYS.indexOf(a);
    const bi = PRIORITY_ARG_KEYS.indexOf(b);
    if (ai !== -1 && bi !== -1) return ai - bi;
    if (ai !== -1) return -1;
    if (bi !== -1) return 1;
    return 0;
  });

  const parts: string[] = [];
  for (const [key, rawVal] of entries) {
    const val = unwrapAgyArg(rawVal);
    if (typeof val === "string") {
      parts.push(`${key}="${val.length > 60 ? val.slice(0, 60) + "…" : val}"`);
    } else {
      parts.push(`${key}=${JSON.stringify(val)?.slice(0, 40)}`);
    }
  }
  return parts.join(", ");
}

/**
 * Format an Antigravity `transcript.jsonl` conversation with pagination.
 */
export function readAgyConversation(
  file: string,
  options?: { offset?: number; limit?: number; includeTools?: boolean },
): string {
  const offset = options?.offset ?? 0;
  const limit = options?.limit ?? 50;
  const includeTools = options?.includeTools ?? false;

  let raw: string;
  try {
    raw = readFileSync(file, "utf8");
  } catch (err: any) {
    return `Error reading session: ${err.message}`;
  }

  const entries = parseAgyLines(raw);
  const meta = loadAgyMetadataForFile(file);
  const id = agySessionIdFromPath(file) ?? (meta?.conversationId || basename(file));

  let firstTimestamp = "";
  const seenFiles: string[] = [];
  for (const entry of entries) {
    if (!firstTimestamp && typeof entry.created_at === "string" && entry.created_at) {
      firstTimestamp = entry.created_at;
    }
    if (entry.type === "PLANNER_RESPONSE" && Array.isArray(entry.tool_calls)) {
      for (const tc of entry.tool_calls) {
        if (!tc || typeof tc !== "object") continue;
        if (tc.name === "read_file" || tc.name === "edit_file" || tc.name === "write_file") {
          const p = readToolStringArg(unwrapArgsObject(tc.args), ["Path", "TargetFile"]);
          if (p) seenFiles.push(p);
        }
      }
    }
  }

  const cwd = resolveAgyCwd(meta, seenFiles, []);
  const name = meta?.title?.trim() ? meta.title.trim() : "";

  const conversationEntries = entries.filter((e) => {
    if (e.type === "USER_INPUT" || e.type === "PLANNER_RESPONSE" || e.type === "CHECKPOINT") {
      return true;
    }
    if (includeTools && (e.type === "GENERIC" || e.type === "SYSTEM_MESSAGE")) {
      return true;
    }
    return false;
  });

  const total = conversationEntries.length;
  const page = conversationEntries.slice(offset, offset + limit);

  const output: string[] = [];
  output.push(
    [
      `Session: ${id}${name ? ` (${name})` : ""}`,
      `Source: agy`,
      `Started: ${firstTimestamp}`,
      `CWD: ${cwd}`,
      `Total entries: ${total} (showing ${total === 0 ? 0 : offset + 1}-${Math.min(offset + limit, total)})`,
      "---",
    ].join("\n"),
  );

  for (const entry of page) {
    const ts = entry.created_at ? new Date(entry.created_at).toLocaleString() : "";

    switch (entry.type) {
      case "USER_INPUT": {
        const text = extractAgyUserRequest(entry.content ?? "");
        output.push(`\n**User** (${ts}):\n${text}`);
        break;
      }

      case "PLANNER_RESPONSE": {
        const text = typeof entry.content === "string" ? entry.content : "";
        const model = entry.model ? ` [${entry.model}]` : "";
        output.push(`\n**Assistant**${model} (${ts}):${text ? `\n${text}` : ""}`);

        if (Array.isArray(entry.tool_calls) && entry.tool_calls.length > 0) {
          const callList = entry.tool_calls
            .filter((c: any) => c && typeof c.name === "string" && c.name)
            .map((c: any) => `  → ${c.name}(${summarizeAgyArgs(c.args)})`)
            .join("\n");
          if (callList) output.push(callList);
        }
        break;
      }

      case "CHECKPOINT": {
        const summary =
          typeof entry.content === "string" && entry.content
            ? entry.content.slice(0, 1000)
            : "(no summary)";
        output.push(`\n--- [Compaction Summary] (${ts}) ---\n${summary}`);
        break;
      }

      case "GENERIC": {
        if (!includeTools) break;
        const text = typeof entry.content === "string" ? entry.content : "";
        const truncated = text.length > 500 ? text.slice(0, 500) + "…" : text;
        output.push(`\n  **Tool Output** (${ts}):\n  ${truncated}`);
        break;
      }

      case "SYSTEM_MESSAGE": {
        if (!includeTools) break;
        const text = typeof entry.content === "string" ? entry.content : "";
        const truncated = text.length > 1000 ? text.slice(0, 1000) + "…" : text;
        output.push(`\n**System** (${ts}):\n${truncated}`);
        break;
      }
    }
  }

  if (offset + limit < total) {
    output.push(
      `\n--- ${total - offset - limit} more entries. Use offset=${offset + limit} to continue. ---`,
    );
  }

  return output.join("\n");
}
