import { realpathSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve, sep } from "node:path";
import type { Config } from "./config";
import type { IndexService } from "./index-service";
import type { SessionSource } from "./parser";
import { readSessionConversation } from "./reader";
import { resolveAntigravityDirs } from "./sources/agy";
import { truncate } from "./utils";

// ─── Constants & Types ───────────────────────────────────────────────

export const WARMING_NOTE =
  "Note: session index warming (initial sync still running), so results may be incomplete.";

export const REFRESH_PENDING_NOTE =
  "Note: session index refresh still running, so the newest sessions may be missing.";

export interface ToolCallOutput {
  content: [{ type: "text"; text: string }];
  details: Record<string, unknown>;
  isError?: boolean;
}

export interface ToolRuntimeContext {
  getUsableIndex: () => IndexService | string;
  isWarming: () => boolean;
  refreshBeforeAnswer: () => Promise<string>;
  getAllowedRoots: () => string[];
}

export interface McpToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export const MCP_TOOL_DEFINITIONS: McpToolDefinition[] = [
  {
    name: "session_search",
    description:
      "Search past coding sessions across pi and Antigravity (agy). Returns summaries of the most relevant sessions for a query.",
    inputSchema: {
      type: "object",
      properties: {
        query: {
          type: "string",
          description: "Natural language or keyword search query",
        },
        project: {
          type: "string",
          description:
            "Filter by project name or path substring (matches projectSlug or cwd)",
        },
        source: {
          type: "string",
          enum: ["pi", "agy"],
          description: 'Filter by session source: "pi" or "agy"',
        },
        limit: {
          type: "number",
          description: "Max results to return (default 10, max 25)",
        },
      },
      required: ["query"],
      additionalProperties: false,
    },
  },
  {
    name: "session_list",
    description:
      "List past coding sessions across pi and Antigravity (agy) with optional filters by project, source, date range, or archive status.",
    inputSchema: {
      type: "object",
      properties: {
        project: {
          type: "string",
          description: "Filter by project name or path substring",
        },
        source: {
          type: "string",
          enum: ["pi", "agy"],
          description: 'Filter by session source: "pi" or "agy"',
        },
        after: {
          type: "string",
          description: "Only sessions after this date (ISO format, e.g. 2026-03-01)",
        },
        before: {
          type: "string",
          description: "Only sessions before this date (ISO format)",
        },
        archived: {
          type: "boolean",
          description: "Filter by archived status",
        },
        limit: {
          type: "number",
          description: "Max results (default 20, max 50)",
        },
      },
      additionalProperties: false,
    },
  },
  {
    name: "session_read",
    description:
      "Read the full conversation from a past pi or Antigravity (agy) session by file path or session UUID. Supports pagination.",
    inputSchema: {
      type: "object",
      properties: {
        session: {
          type: "string",
          description:
            "Session file path (from session_search/session_list results) or session UUID",
        },
        offset: {
          type: "number",
          description: "Start from this entry index (for pagination, default 0)",
        },
        limit: {
          type: "number",
          description: "Max entries to return (default 50, max 100)",
        },
        include_tools: {
          type: "boolean",
          description:
            "Include tool results / generic tool outputs and system messages (default false, verbose)",
        },
      },
      required: ["session"],
      additionalProperties: false,
    },
  },
];

// ─── Helpers ─────────────────────────────────────────────────────────

function currentHome(): string {
  return process.env.HOME || homedir();
}

function expandHome(p: string): string {
  const home = currentHome();
  if (p === "~") return home;
  if (p.startsWith("~/")) return join(home, p.slice(2));
  return p;
}

function formatDisplayPath(filePath: string): string {
  const home = process.env.HOME || "";
  if (home && filePath.startsWith(home)) {
    return "~" + filePath.slice(home.length);
  }
  return filePath;
}

function textResult(
  text: string,
  details: Record<string, unknown> = {},
  isError = false,
): ToolCallOutput {
  const out: ToolCallOutput = {
    content: [{ type: "text", text }],
    details,
  };
  if (isError) out.isError = true;
  return out;
}

function parseOptionalSource(
  raw: unknown,
): { ok: true; value: SessionSource | undefined } | { ok: false; message: string } {
  if (raw === undefined) return { ok: true, value: undefined };
  if (raw === "pi" || raw === "agy") return { ok: true, value: raw };
  return { ok: false, message: `Invalid source "${String(raw)}": expected "pi" or "agy".` };
}

function clampInt(raw: unknown, fallback: number, min: number, max: number): number {
  if (typeof raw !== "number" || !Number.isFinite(raw)) return fallback;
  return Math.max(min, Math.min(Math.floor(raw), max));
}

/**
 * Compute all allowed root directories for `session_read` path-guard checks.
 * Covers default pi session/archive dirs, env overrides, config overrides,
 * extra dirs, and active/configured Antigravity brain roots.
 */
export function getAllowedSessionRoots(config?: Config | null): string[] {
  const home = currentHome();
  const candidates: string[] = [
    join(home, ".pi", "agent", "sessions"),
    join(home, ".pi", "agent", "sessions-archive"),
    ...(process.env.PI_SESSION_DIR ? [process.env.PI_SESSION_DIR] : []),
    ...(process.env.PI_SESSION_ARCHIVE_DIR ? [process.env.PI_SESSION_ARCHIVE_DIR] : []),
    ...(config?.sessionDir ? [config.sessionDir] : []),
    ...(config?.archiveDir ? [config.archiveDir] : []),
    ...(config?.extraSessionDirs ?? []),
    ...(config?.extraArchiveDirs ?? []),
    ...resolveAntigravityDirs({
      antigravityDirs: config?.antigravityDirs,
      antigravityEnabled: config?.antigravityEnabled,
      sessionDir: config?.sessionDir,
    }),
  ];

  const seen = new Set<string>();
  const roots: string[] = [];
  for (const dir of candidates) {
    const trimmed = dir.trim();
    if (!trimmed) continue;
    const abs = resolve(expandHome(trimmed));
    if (seen.has(abs)) continue;
    seen.add(abs);
    roots.push(abs);
  }
  return roots;
}

function isWithinDir(target: string, root: string): boolean {
  if (target === root) return true;
  const prefix = root.endsWith(sep) ? root : root + sep;
  return target.startsWith(prefix);
}

/**
 * Path-traversal and symlink-escape guard for `session_read`.
 * Resolves symlinks on both roots and target when present on disk.
 */
export function isPathWithinAllowedRoots(filePath: string, allowedRoots: string[]): boolean {
  const resolvedRoots = allowedRoots.map((r) => resolve(r));
  const realRoots = resolvedRoots.map((r) => {
    try {
      return realpathSync(r);
    } catch {
      return r;
    }
  });

  const resolvedPath = resolve(filePath);
  try {
    const realPath = realpathSync(resolvedPath);
    return realRoots.some((root) => isWithinDir(realPath, root));
  } catch {
    return resolvedRoots.some((root) => isWithinDir(resolvedPath, root));
  }
}

// ─── Shared Tool Execution ───────────────────────────────────────────

export async function executeSessionSearch(
  params: Record<string, unknown>,
  ctx: ToolRuntimeContext,
): Promise<ToolCallOutput> {
  if (typeof params.query !== "string" || !params.query.trim()) {
    return textResult("Invalid arguments: `query` must be a non-empty string.", {}, true);
  }
  if (params.project !== undefined && typeof params.project !== "string") {
    return textResult("Invalid arguments: `project` must be a string.", {}, true);
  }
  const sourceRes = parseOptionalSource(params.source);
  if (!sourceRes.ok) return textResult(sourceRes.message, {}, true);

  const index = ctx.getUsableIndex();
  if (typeof index === "string") {
    return textResult(index, {}, index.startsWith("Session index unavailable"));
  }

  const refreshNote = await ctx.refreshBeforeAnswer();
  const warming = ctx.isWarming();
  const note = warming ? `${WARMING_NOTE}\n\n` : refreshNote;
  const limit = clampInt(params.limit, 10, 1, 25);
  const query = params.query;
  const project = params.project as string | undefined;
  const source = sourceRes.value;

  const indexSize = await index.size();
  if (indexSize === 0) {
    return textResult(
      warming
        ? "Session index warming: no sessions indexed yet. Try again in a moment."
        : "Session index is empty.",
    );
  }

  const results = await index.search(query, limit, project, source);

  if (results.length === 0) {
    const scopeParts = [
      project ? `project "${project}"` : "",
      source ? `source "${source}"` : "",
    ].filter(Boolean);
    const scope = scopeParts.length > 0 ? ` in ${scopeParts.join(", ")}` : "";
    return textResult(`${note}No relevant sessions found for: "${query}"${scope}`);
  }

  const output = results
    .map((r, i) => {
      const sSource = r.session.source ?? "pi";
      const score = (r.score * 100).toFixed(1);
      const displayFile = formatDisplayPath(r.session.file);
      return [
        `### ${i + 1}. [${sSource}] ${r.session.name || truncate(r.session.firstUserMessage, 80)} (${score}% match)`,
        `File: ${displayFile}`,
        `ID: ${r.session.id}`,
        `Source: ${sSource}`,
        `Date: ${r.session.startedAt.split("T")[0]} | CWD: ${r.session.cwd}`,
        r.summary,
      ].join("\n");
    })
    .join("\n\n---\n\n");

  const scopeParts = [
    project ? `scoped to "${project}"` : "",
    source ? `source=${source}` : "",
  ].filter(Boolean);
  const scopeNote = scopeParts.length > 0 ? ` ${scopeParts.join(" ")}` : "";
  const header = `${note}Found ${results.length} sessions for "${query}"${scopeNote} (${indexSize} sessions indexed):\n\n`;

  return textResult(header + output, {
    resultCount: results.length,
    indexSize,
    project,
    source,
    warming,
  });
}

export async function executeSessionList(
  params: Record<string, unknown>,
  ctx: ToolRuntimeContext,
): Promise<ToolCallOutput> {
  if (params.project !== undefined && typeof params.project !== "string") {
    return textResult("Invalid arguments: `project` must be a string.", {}, true);
  }
  if (params.after !== undefined && typeof params.after !== "string") {
    return textResult("Invalid arguments: `after` must be an ISO date string.", {}, true);
  }
  if (params.before !== undefined && typeof params.before !== "string") {
    return textResult("Invalid arguments: `before` must be an ISO date string.", {}, true);
  }
  if (params.archived !== undefined && typeof params.archived !== "boolean") {
    return textResult("Invalid arguments: `archived` must be a boolean.", {}, true);
  }
  const sourceRes = parseOptionalSource(params.source);
  if (!sourceRes.ok) return textResult(sourceRes.message, {}, true);

  const index = ctx.getUsableIndex();
  if (typeof index === "string") {
    return textResult(index, {}, index.startsWith("Session index unavailable"));
  }

  const refreshNote = await ctx.refreshBeforeAnswer();
  const warming = ctx.isWarming();
  const note = warming ? `${WARMING_NOTE}\n\n` : refreshNote;

  const indexSize = await index.size();
  if (indexSize === 0) {
    return textResult(
      warming
        ? "Session index warming: no sessions indexed yet. Try again in a moment."
        : "Session index is empty.",
    );
  }

  const limit = clampInt(params.limit, 20, 1, 50);
  const sessions = await index.list({
    project: params.project as string | undefined,
    after: params.after as string | undefined,
    before: params.before as string | undefined,
    archived: params.archived as boolean | undefined,
    source: sourceRes.value,
    limit,
  });

  if (sessions.length === 0) {
    return textResult(`${note}No sessions match the filters.`);
  }

  const output = sessions
    .map((s, i) => {
      const sSource = s.source ?? "pi";
      const name = s.name || truncate(s.firstUserMessage, 60);
      const date = s.startedAt.split("T")[0];
      const tools = s.toolCalls
        .slice(0, 3)
        .map((t) => t.name)
        .join(", ");
      const arch = s.archived ? " (archived)" : "";
      const displayFile = formatDisplayPath(s.file);
      return `${i + 1}. [${sSource}] **${name}** — ${date}${arch}\n   ID: ${s.id} | CWD: ${s.cwd} | ${s.userMessageCount} msgs | Tools: ${tools}\n   File: ${displayFile}`;
    })
    .join("\n\n");

  const header = `${note}${sessions.length} sessions (${indexSize} total indexed):\n\n`;

  return textResult(header + output, { resultCount: sessions.length, warming });
}

export async function executeSessionRead(
  params: Record<string, unknown>,
  ctx: ToolRuntimeContext,
): Promise<ToolCallOutput> {
  if (typeof params.session !== "string" || !params.session.trim()) {
    return textResult("Invalid arguments: `session` must be a non-empty string.", {}, true);
  }
  if (params.include_tools !== undefined && typeof params.include_tools !== "boolean") {
    return textResult("Invalid arguments: `include_tools` must be a boolean.", {}, true);
  }

  let filePath = params.session;

  // If it looks like a UUID, try to find it in the index
  if (!filePath.endsWith(".jsonl") && !filePath.includes("/") && !filePath.includes("\\")) {
    const index = ctx.getUsableIndex();
    if (typeof index === "string") {
      return textResult(index, {}, index.startsWith("Session index unavailable"));
    }
    const refreshNote = await ctx.refreshBeforeAnswer();
    const entry = await index.get(filePath);
    if (entry) {
      filePath = entry.session.file;
    } else {
      const pending = ctx.isWarming() ? WARMING_NOTE : refreshNote.trim();
      const note = pending ? `\n\n${pending}` : "";
      return textResult(
        `Session not found: "${params.session}". Use session_search or session_list to find the session file path.${note}`,
        {},
        true,
      );
    }
  }

  filePath = expandHome(filePath);

  const allowedRoots = ctx.getAllowedRoots();
  if (!isPathWithinAllowedRoots(filePath, allowedRoots)) {
    return textResult(
      `Access denied: path "${filePath}" is outside the allowed session directories.`,
      {},
      true,
    );
  }

  const offset = clampInt(params.offset, 0, 0, Number.MAX_SAFE_INTEGER);
  const limit = clampInt(params.limit, 50, 1, 100);
  const includeTools = (params.include_tools as boolean | undefined) ?? false;

  const output = readSessionConversation(filePath, {
    offset,
    limit,
    includeTools,
  });

  return textResult(output, { file: filePath }, output.startsWith("Error reading session:"));
}
