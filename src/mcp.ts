#!/usr/bin/env node
/**
 * Zero-dependency MCP stdio server for pi-session-search.
 * Speaks newline-delimited JSON-RPC 2.0 on stdin/stdout; all diagnostics go to stderr.
 */
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  DEFAULT_INITIAL_DELAY_MS,
  ON_DEMAND_WAIT_MS,
  getIndexDir,
  loadConfig,
  resolveInitialSyncAction,
  resolveStaleAfter,
  resolveSyncAction,
} from "./config";
import type { Config } from "./config";
import { createIndexService, spawnIndexWorker } from "./index-service";
import type { IndexOptions, IndexService } from "./index-service";
import { Refresher } from "./refresher";
import {
  MCP_TOOL_DEFINITIONS,
  REFRESH_PENDING_NOTE,
  executeSessionList,
  executeSessionRead,
  executeSessionSearch,
  getAllowedSessionRoots,
} from "./tools";
import type { ToolCallOutput, ToolRuntimeContext } from "./tools";

type IndexState = "off" | "loading" | "warming" | "ready" | "failed";
type JsonRpcId = string | number | null;

const INDEX_WORKER_FILE = fileURLToPath(new URL("../dist/index-worker.js", import.meta.url));
const PACKAGE_JSON_FILE = fileURLToPath(new URL("../package.json", import.meta.url));

function logErr(msg: string): void {
  process.stderr.write(`pi-session-search-mcp: ${msg}\n`);
}

function getPackageVersion(): string {
  try {
    const raw = readFileSync(PACKAGE_JSON_FILE, "utf8");
    const parsed = JSON.parse(raw) as { version?: string };
    return typeof parsed.version === "string" && parsed.version ? parsed.version : "1.6.1";
  } catch {
    return "1.6.1";
  }
}

interface CliArgs {
  cwd?: string;
  indexDir?: string;
}

function parseArgs(argv: string[]): CliArgs {
  const out: CliArgs = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--cwd" && i + 1 < argv.length) {
      out.cwd = argv[++i];
    } else if (arg.startsWith("--cwd=")) {
      out.cwd = arg.slice("--cwd=".length);
    } else if (arg === "--index-dir" && i + 1 < argv.length) {
      out.indexDir = argv[++i];
    } else if (arg.startsWith("--index-dir=")) {
      out.indexDir = arg.slice("--index-dir=".length);
    } else if (arg === "--help" || arg === "-h") {
      logErr("usage: pi-session-search-mcp [--cwd <dir>] [--index-dir <dir>]");
      process.exit(0);
    } else {
      logErr(`ignoring unknown argument: ${arg}`);
    }
  }
  return out;
}

function sendJson(payload: unknown): void {
  process.stdout.write(JSON.stringify(payload) + "\n");
}

function sendResult(id: JsonRpcId, result: unknown): void {
  sendJson({ jsonrpc: "2.0", id, result });
}

function sendError(id: JsonRpcId, code: number, message: string, data?: unknown): void {
  const error: Record<string, unknown> = { code, message };
  if (data !== undefined) error.data = data;
  sendJson({ jsonrpc: "2.0", id, error });
}

function main(): void {
  const cli = parseArgs(process.argv.slice(2));
  const cwd = cli.cwd ? resolve(cli.cwd) : process.cwd();

  let config: Config | null = null;
  try {
    config = loadConfig(cwd);
  } catch (err: any) {
    logErr(`failed to load config: ${err?.message ?? err}`);
  }

  const indexDir = cli.indexDir ? resolve(cli.indexDir) : getIndexDir(cwd);
  const indexOptions: IndexOptions = {
    indexDir,
    extraSessionDirs: config?.extraSessionDirs ?? [],
    extraArchiveDirs: config?.extraArchiveDirs ?? [],
    sessionDir: config?.sessionDir,
    archiveDir: config?.archiveDir,
    antigravityDirs: config?.antigravityDirs,
    antigravityEnabled: config?.antigravityEnabled,
    includeSubagents: config?.includeSubagents,
    embedder: config?.embedder,
    fusion: config?.fusion,
  };

  const syncAction = resolveSyncAction(config?.sync?.interval);
  const staleAfterMs = resolveStaleAfter(config?.sync?.staleAfter).staleAfterMs;
  const initialAction = resolveInitialSyncAction(config?.sync?.initialDelay);

  let indexState: IndexState = "loading";
  let indexError = "";
  let shuttingDown = false;
  let syncTimer: ReturnType<typeof setInterval> | null = null;
  const pendingTimers = new Set<ReturnType<typeof setTimeout>>();

  function failIndex(message: string, prefix: string): void {
    if (indexState === "failed") return;
    indexState = "failed";
    indexError = message;
    if (syncTimer) {
      clearInterval(syncTimer);
      syncTimer = null;
    }
    logErr(`${prefix}: ${message}`);
  }

  const service: IndexService = existsSync(INDEX_WORKER_FILE)
    ? spawnIndexWorker(INDEX_WORKER_FILE, indexOptions, (err) => {
        failIndex(err.message, "index worker crashed");
      })
    : createIndexService(indexOptions);

  const refresher = new Refresher((callbacks) => service.sync(callbacks));

  // Non-blocking startup: open index immediately, then kick off background sync.
  const loadPromise = (async () => {
    try {
      await service.load();
      if (shuttingDown) return;
      indexState = "warming";

      if (initialAction.skip) {
        indexState = "ready";
      } else {
        const startInitialSync = () => {
          if (shuttingDown || indexState === "failed") return;
          void refresher
            .run({
              onError: (msg) => logErr(`sync warning: ${msg}`),
            })
            .catch((err: any) => {
              if (!shuttingDown) logErr(`initial sync failed: ${err?.message ?? err}`);
            })
            .finally(() => {
              if (indexState === "warming") indexState = "ready";
            });
        };

        const delayMs = initialAction.delayMs ?? DEFAULT_INITIAL_DELAY_MS;
        if (delayMs > 0) {
          const handle = setTimeout(() => {
            pendingTimers.delete(handle);
            startInitialSync();
          }, delayMs);
          handle.unref();
          pendingTimers.add(handle);
        } else {
          startInitialSync();
        }
      }

      if (syncAction.mode === "timer") {
        syncTimer = setInterval(() => {
          if (shuttingDown || indexState === "failed") return;
          void refresher.run().catch(() => {});
        }, syncAction.intervalMs);
        syncTimer.unref();
      }
    } catch (err: any) {
      failIndex(err?.message ?? String(err), "init failed");
    }
  })();

  const toolCtx: ToolRuntimeContext = {
    getUsableIndex() {
      if (indexState === "failed") return `Session index unavailable: ${indexError}`;
      if (indexState === "off" || indexState === "loading") {
        return "Session index warming (loading the saved index). Try again in a moment.";
      }
      return service;
    },
    isWarming: () => indexState === "warming",
    async refreshBeforeAnswer() {
      if (syncAction.mode !== "on-demand" || indexState === "failed" || indexState === "off") {
        return "";
      }
      const outcome = await refresher.refreshIfStale(staleAfterMs, ON_DEMAND_WAIT_MS);
      if (indexState === "warming" && outcome !== "timeout") {
        indexState = "ready";
      }
      return outcome === "timeout" ? `${REFRESH_PENDING_NOTE}\n\n` : "";
    },
    getAllowedRoots: () => getAllowedSessionRoots(config),
  };

  async function callTool(
    name: string,
    args: Record<string, unknown>,
  ): Promise<ToolCallOutput> {
    await loadPromise;
    switch (name) {
      case "session_search":
        return executeSessionSearch(args, toolCtx);
      case "session_list":
        return executeSessionList(args, toolCtx);
      case "session_read":
        return executeSessionRead(args, toolCtx);
      default:
        throw new UnknownToolError(name);
    }
  }

  const inflight = new Set<Promise<void>>();

  function track(p: Promise<void>): void {
    inflight.add(p);
    void p.finally(() => inflight.delete(p));
  }

  function handleLine(rawLine: string): void {
    const trimmed = rawLine.trim();
    if (!trimmed) return;

    let msg: any;
    try {
      msg = JSON.parse(trimmed);
    } catch {
      sendError(null, -32700, "Parse error");
      return;
    }

    if (!msg || typeof msg !== "object" || Array.isArray(msg) || msg.jsonrpc !== "2.0" || typeof msg.method !== "string") {
      const id = msg && typeof msg === "object" && "id" in msg ? (msg.id as JsonRpcId) : null;
      sendError(id, -32600, "Invalid Request");
      return;
    }

    const hasId = Object.prototype.hasOwnProperty.call(msg, "id") && msg.id !== undefined;
    if (!hasId) {
      // Notifications (e.g. notifications/initialized) must not receive a response.
      return;
    }

    const id = msg.id as JsonRpcId;
    const params = msg.params;

    switch (msg.method) {
      case "initialize": {
        const protocolVersion =
          params && typeof params === "object" && typeof params.protocolVersion === "string" && params.protocolVersion
            ? params.protocolVersion
            : "2024-11-05";
        sendResult(id, {
          protocolVersion,
          capabilities: { tools: {} },
          serverInfo: {
            name: "pi-session-search",
            version: getPackageVersion(),
          },
        });
        break;
      }

      case "ping": {
        sendResult(id, {});
        break;
      }

      case "tools/list": {
        sendResult(id, { tools: MCP_TOOL_DEFINITIONS });
        break;
      }

      case "tools/call": {
        if (!params || typeof params !== "object" || Array.isArray(params) || typeof params.name !== "string") {
          sendError(id, -32602, "Invalid params: expected { name, arguments? }");
          break;
        }
        const rawArgs = params.arguments === undefined ? {} : params.arguments;
        if (!rawArgs || typeof rawArgs !== "object" || Array.isArray(rawArgs)) {
          sendError(id, -32602, "Invalid params: arguments must be an object");
          break;
        }

        const toolName = params.name;
        track(
          (async () => {
            try {
              const out = await callTool(toolName, rawArgs as Record<string, unknown>);
              const res: Record<string, unknown> = { content: out.content };
              if (out.isError) res.isError = true;
              sendResult(id, res);
            } catch (err: any) {
              if (err instanceof UnknownToolError) {
                sendError(id, -32602, err.message);
                return;
              }
              sendResult(id, {
                content: [{ type: "text", text: err?.message ?? String(err) }],
                isError: true,
              });
            }
          })(),
        );
        break;
      }

      default: {
        sendError(id, -32601, `Method not found: ${msg.method}`);
        break;
      }
    }
  }

  let shutdownPromise: Promise<void> | null = null;
  function shutdown(exitCode: number): Promise<void> {
    if (shutdownPromise) return shutdownPromise;
    shuttingDown = true;
    shutdownPromise = (async () => {
      if (syncTimer) {
        clearInterval(syncTimer);
        syncTimer = null;
      }
      for (const h of pendingTimers) clearTimeout(h);
      pendingTimers.clear();
      await service.close().catch(() => {});
      process.exit(exitCode);
    })();
    return shutdownPromise;
  }

  let buffer = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk: string) => {
    buffer += chunk;
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      handleLine(line);
    }
  });

  process.stdin.on("end", () => {
    if (buffer.trim()) {
      handleLine(buffer);
      buffer = "";
    }
    void Promise.allSettled([...inflight]).then(() => shutdown(0));
  });

  process.on("SIGINT", () => {
    void shutdown(0);
  });
  process.on("SIGTERM", () => {
    void shutdown(0);
  });
}

class UnknownToolError extends Error {
  constructor(name: string) {
    super(`Unknown tool: ${name}`);
  }
}

main();
