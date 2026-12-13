import { afterEach, beforeEach, describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";
import { loadConfig, saveConfig } from "../config";
import { createIndexService } from "../index-service";
import {
  executeSessionList,
  executeSessionRead,
  executeSessionSearch,
  getAllowedSessionRoots,
  isPathWithinAllowedRoots,
} from "../tools";
import type { ToolRuntimeContext } from "../tools";

const TMP_ROOT = join(import.meta.dirname, "__tmp_tools_mcp__");
const DIST_MCP = fileURLToPath(new URL("../../dist/mcp.js", import.meta.url));

function writePiSession(
  sessionsRoot: string,
  slug: string,
  id: string,
  cwd: string,
  userMsg: string,
  startedAt = "2026-12-10T10:00:00Z",
): string {
  const dir = join(sessionsRoot, slug);
  mkdirSync(dir, { recursive: true });
  const file = join(dir, `${id}.jsonl`);
  const lines = [
    { type: "session", version: 1, id, timestamp: startedAt, cwd },
    {
      type: "message",
      id: "m1",
      parentId: null,
      timestamp: startedAt,
      message: { role: "user", content: [{ type: "text", text: userMsg }] },
    },
    {
      type: "message",
      id: "m2",
      parentId: "m1",
      timestamp: startedAt,
      message: {
        role: "assistant",
        provider: "anthropic",
        model: "claude-sonnet",
        content: [{ type: "text", text: "Completed pi task." }],
      },
    },
  ];
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n", "utf8");
  return file;
}

function writeAgySession(
  agyRoot: string,
  uuid: string,
  title: string,
  cwd: string,
  userPrompt: string,
  startedAt = "2026-12-13T12:00:00Z",
): string {
  const brainDir = join(agyRoot, "brain");
  const logDir = join(brainDir, uuid, ".system_generated", "logs");
  mkdirSync(logDir, { recursive: true });
  const file = join(logDir, "transcript.jsonl");
  const lines = [
    {
      type: "USER_INPUT",
      created_at: startedAt,
      content: `<USER_REQUEST>\n${userPrompt}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nlocal time\n</ADDITIONAL_METADATA>`,
    },
    {
      type: "PLANNER_RESPONSE",
      created_at: startedAt,
      model: "gemini-4-neon-medium",
      input_tokens: 120,
      output_tokens: 30,
      content: "Investigated AGY session.",
      tool_calls: [
        { name: "read_file", args: { Path: JSON.stringify(`${cwd}/src/main.rs`) } },
      ],
    },
    {
      type: "GENERIC",
      created_at: startedAt,
      content: "read_file tool output details",
    },
  ];
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n", "utf8");

  const db = new DatabaseSync(join(agyRoot, "conversation_summaries.db"));
  db.exec(`
    CREATE TABLE IF NOT EXISTS conversation_summaries (
      conversation_id TEXT PRIMARY KEY,
      title TEXT NOT NULL DEFAULT "",
      workspace_uris TEXT NOT NULL DEFAULT "",
      agent_name TEXT NOT NULL DEFAULT "",
      parent_conversation_id TEXT NOT NULL DEFAULT "",
      nesting_depth INTEGER NOT NULL DEFAULT 0
    );
  `);
  db.prepare(
    "INSERT OR REPLACE INTO conversation_summaries (conversation_id, title, workspace_uris) VALUES (?, ?, ?)",
  ).run(uuid, title, JSON.stringify([`file://${cwd}`]));
  db.close();

  return file;
}

class McpTestClient {
  private proc: ReturnType<typeof spawn>;
  private stdoutLines: string[] = [];
  private stderrChunks: string[] = [];
  private buffer = "";
  private waiters: ((line: string) => void)[] = [];

  constructor(args: string[], env: NodeJS.ProcessEnv) {
    this.proc = spawn(process.execPath, [DIST_MCP, ...args], {
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.proc.stdout!.setEncoding("utf8");
    this.proc.stdout!.on("data", (chunk: string) => {
      this.buffer += chunk;
      const lines = this.buffer.split("\n");
      this.buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const waiter = this.waiters.shift();
        if (waiter) waiter(line);
        else this.stdoutLines.push(line);
      }
    });
    this.proc.stderr!.setEncoding("utf8");
    this.proc.stderr!.on("data", (chunk: string) => {
      this.stderrChunks.push(chunk);
    });
  }

  sendRaw(line: string): void {
    this.proc.stdin!.write(line + "\n");
  }

  send(msg: Record<string, unknown>): void {
    this.sendRaw(JSON.stringify(msg));
  }

  async nextLine(timeoutMs = 10_000): Promise<any> {
    const raw =
      this.stdoutLines.length > 0
        ? this.stdoutLines.shift()!
        : await new Promise<string>((resolvePromise, reject) => {
            const timer = setTimeout(() => {
              const idx = this.waiters.indexOf(onLine);
              if (idx !== -1) this.waiters.splice(idx, 1);
              reject(
                new Error(
                  `Timed out waiting for MCP stdout line. stderr=${this.stderrChunks.join("")}`,
                ),
              );
            }, timeoutMs);
            const onLine = (line: string) => {
              clearTimeout(timer);
              resolvePromise(line);
            };
            this.waiters.push(onLine);
          });
    // Every stdout line MUST be valid JSON-RPC
    return JSON.parse(raw);
  }

  async request(id: number | string, method: string, params?: unknown): Promise<any> {
    const msg: Record<string, unknown> = { jsonrpc: "2.0", id, method };
    if (params !== undefined) msg.params = params;
    this.send(msg);
    const resp = await this.nextLine();
    assert.equal(resp.id, id);
    return resp;
  }

  async close(): Promise<number | null> {
    this.proc.stdin!.end();
    return await new Promise((resolvePromise) => {
      this.proc.once("exit", (code) => resolvePromise(code));
    });
  }

  stderr(): string {
    return this.stderrChunks.join("");
  }
}

describe("config antigravity fields, shared tools & allowedRoots guard", () => {
  const savedEnv = {
    HOME: process.env.HOME,
    PI_SESSION_DIR: process.env.PI_SESSION_DIR,
    PI_SESSION_ARCHIVE_DIR: process.env.PI_SESSION_ARCHIVE_DIR,
    ANTIGRAVITY_BRAIN_DIRS: process.env.ANTIGRAVITY_BRAIN_DIRS,
  };

  beforeEach(() => {
    rmSync(TMP_ROOT, { recursive: true, force: true });
    mkdirSync(TMP_ROOT, { recursive: true });
  });

  afterEach(() => {
    for (const [k, v] of Object.entries(savedEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
    rmSync(TMP_ROOT, { recursive: true, force: true });
  });

  it("loads antigravityDirs, antigravityEnabled, and includeSubagents from config.json", () => {
    const proj = join(TMP_ROOT, "proj");
    const base = join(TMP_ROOT, "base");
    mkdirSync(join(proj, ".pi"), { recursive: true });
    writeFileSync(
      join(proj, ".pi", "settings.json"),
      JSON.stringify({ "pi-session-search": { localPath: base } }),
    );
    saveConfig(
      {
        antigravityDirs: ["/tmp/agy-a/brain", " /tmp/agy-b/brain "],
        antigravityEnabled: false,
        includeSubagents: true,
      },
      proj,
    );

    const cfg = loadConfig(proj);
    assert.ok(cfg);
    assert.deepEqual(cfg.antigravityDirs, ["/tmp/agy-a/brain", "/tmp/agy-b/brain"]);
    assert.equal(cfg.antigravityEnabled, false);
    assert.equal(cfg.includeSubagents, true);
  });

  it("getAllowedSessionRoots and isPathWithinAllowedRoots cover all roots and block traversal/symlinks", () => {
    const home = join(TMP_ROOT, "home");
    const sessionDir = join(TMP_ROOT, "cfg-sessions");
    const archiveDir = join(TMP_ROOT, "cfg-archive");
    const envSessionDir = join(TMP_ROOT, "env-sessions");
    const envArchiveDir = join(TMP_ROOT, "env-archive");
    const extraSessionDir = join(TMP_ROOT, "extra-sessions");
    const extraArchiveDir = join(TMP_ROOT, "extra-archive");
    const agyBrainDir = join(TMP_ROOT, "agy-root", "brain");
    const secretFile = join(TMP_ROOT, "outside-secret.txt");

    mkdirSync(sessionDir, { recursive: true });
    mkdirSync(archiveDir, { recursive: true });
    mkdirSync(agyBrainDir, { recursive: true });
    writeFileSync(secretFile, "secret", "utf8");

    const okFile = join(sessionDir, "ok.jsonl");
    writeFileSync(okFile, "{}\n", "utf8");
    const symlinkEscape = join(sessionDir, "escape.jsonl");
    symlinkSync(secretFile, symlinkEscape);

    process.env.HOME = home;
    process.env.PI_SESSION_DIR = envSessionDir;
    process.env.PI_SESSION_ARCHIVE_DIR = envArchiveDir;

    const roots = getAllowedSessionRoots({
      extraSessionDirs: [extraSessionDir],
      extraArchiveDirs: [extraArchiveDir],
      sessionDir,
      archiveDir,
      antigravityDirs: [agyBrainDir],
    });

    for (const expected of [
      resolve(home, ".pi", "agent", "sessions"),
      resolve(home, ".pi", "agent", "sessions-archive"),
      resolve(envSessionDir),
      resolve(envArchiveDir),
      resolve(sessionDir),
      resolve(archiveDir),
      resolve(extraSessionDir),
      resolve(extraArchiveDir),
      resolve(agyBrainDir),
    ]) {
      assert.ok(roots.includes(expected), `expected ${expected} in allowedRoots`);
    }

    assert.equal(isPathWithinAllowedRoots(okFile, roots), true);
    assert.equal(isPathWithinAllowedRoots(join(agyBrainDir, "x/.system_generated/logs/transcript.jsonl"), roots), true);
    assert.equal(isPathWithinAllowedRoots(join(sessionDir, "..", "outside-secret.txt"), roots), false);
    assert.equal(isPathWithinAllowedRoots(symlinkEscape, roots), false);
  });

  it("shared tools format [pi] / [agy], enforce source filter, and guard session_read", async () => {
    const piDir = join(TMP_ROOT, "pi-sessions");
    const piArch = join(TMP_ROOT, "pi-arch");
    const agyRoot = join(TMP_ROOT, "agy");
    const agyBrain = join(agyRoot, "brain");
    const indexDir = join(TMP_ROOT, "index");

    const piFile = writePiSession(
      piDir,
      "--workspace-chronicler-engine--",
      "pi-shared-1",
      "/workspace/chronicler-engine",
      "shared tool query token",
    );
    const agyFile = writeAgySession(
      agyRoot,
      "agy-shared-1",
      "AGY Shared Title",
      "/workspace/chronicler-engine",
      "shared tool query token",
    );

    const svc = createIndexService({
      indexDir,
      extraSessionDirs: [],
      extraArchiveDirs: [],
      sessionDir: piDir,
      archiveDir: piArch,
      antigravityDirs: [agyBrain],
    });
    await svc.load();
    await svc.sync();

    const ctx: ToolRuntimeContext = {
      getUsableIndex: () => svc,
      isWarming: () => false,
      refreshBeforeAnswer: async () => "",
      getAllowedRoots: () => [piDir, piArch, agyBrain],
    };

    try {
      const searchAll = await executeSessionSearch({ query: "shared" }, ctx);
      assert.match(searchAll.content[0].text, /\[pi\]/);
      assert.match(searchAll.content[0].text, /\[agy\]/);

      const searchAgy = await executeSessionSearch({ query: "shared", source: "agy" }, ctx);
      assert.match(searchAgy.content[0].text, /\[agy\]/);
      assert.doesNotMatch(searchAgy.content[0].text, /\[pi\]/);

      const listPi = await executeSessionList({ source: "pi" }, ctx);
      assert.match(listPi.content[0].text, /\[pi\]/);
      assert.doesNotMatch(listPi.content[0].text, /\[agy\]/);

      const readAgy = await executeSessionRead({ session: "agy-shared-1" }, ctx);
      assert.equal(readAgy.isError, undefined);
      assert.match(readAgy.content[0].text, /AGY Shared Title/);
      assert.match(readAgy.content[0].text, /shared tool query token/);

      const readPi = await executeSessionRead({ session: piFile }, ctx);
      assert.equal(readPi.isError, undefined);
      assert.match(readPi.content[0].text, /Completed pi task\./);

      const denied = await executeSessionRead({ session: join(TMP_ROOT, "nope.jsonl") }, ctx);
      assert.equal(denied.isError, true);
      assert.match(denied.content[0].text, /Access denied/);
      assert.ok(agyFile);
    } finally {
      await svc.close();
    }
  });

  it("end-to-end MCP stdio server handles initialize, tools/list, tools/call, and errors", { timeout: 20_000 }, async () => {
    const piDir = join(TMP_ROOT, "mcp-pi");
    const piArch = join(TMP_ROOT, "mcp-arch");
    const agyRoot = join(TMP_ROOT, "mcp-agy");
    const agyBrain = join(agyRoot, "brain");
    const indexDir = join(TMP_ROOT, "mcp-index");
    const workCwd = join(TMP_ROOT, "mcp-cwd");
    mkdirSync(workCwd, { recursive: true });
    mkdirSync(piArch, { recursive: true });

    writePiSession(
      piDir,
      "--workspace-chronicler-engine--",
      "mcp-pi-1",
      "/workspace/chronicler-engine",
      "fix chronicler turn budget",
      "2026-12-11T10:00:00Z",
    );
    const agyFile = writeAgySession(
      agyRoot,
      "mcp-agy-1",
      "Chronicler MCP Check",
      "/workspace/chronicler-engine",
      "verify chronicler turn budget in agy",
      "2026-12-13T14:00:00Z",
    );

    const client = new McpTestClient(
      ["--cwd", workCwd, "--index-dir", indexDir],
      {
        ...process.env,
        PI_SESSION_DIR: piDir,
        PI_SESSION_ARCHIVE_DIR: piArch,
        ANTIGRAVITY_BRAIN_DIRS: agyBrain,
      },
    );

    try {
      // 1. initialize
      const init = await client.request(1, "initialize", {
        protocolVersion: "2025-03-26",
        capabilities: {},
        clientInfo: { name: "test-client", version: "1.0.0" },
      });
      assert.equal(init.result.protocolVersion, "2025-03-26");
      assert.deepEqual(init.result.capabilities, { tools: {} });
      assert.equal(init.result.serverInfo.name, "pi-session-search");

      // 2. notifications/initialized (must not reply)
      client.send({ jsonrpc: "2.0", method: "notifications/initialized" });

      // 3. ping
      const pong = await client.request(2, "ping");
      assert.deepEqual(pong.result, {});

      // 4. tools/list
      const toolsList = await client.request(3, "tools/list");
      const names = toolsList.result.tools.map((t: any) => t.name);
      assert.deepEqual(names, ["session_search", "session_list", "session_read"]);

      // 5. session_list across both sources
      const listAll = await client.request(4, "tools/call", {
        name: "session_list",
        arguments: { limit: 10 },
      });
      assert.equal(listAll.result.isError, undefined);
      const listAllText = listAll.result.content[0].text;
      assert.match(listAllText, /2 sessions \(2 total indexed\)/);
      assert.match(listAllText, /\[agy\].*Chronicler MCP Check/);
      assert.match(listAllText, /\[pi\]/);

      // 6. session_search with source filter
      const searchAgy = await client.request(5, "tools/call", {
        name: "session_search",
        arguments: { query: "chronicler budget", source: "agy", project: "chronicler-engine" },
      });
      assert.match(searchAgy.result.content[0].text, /ID: mcp-agy-1/);
      assert.doesNotMatch(searchAgy.result.content[0].text, /ID: mcp-pi-1/);

      const searchPi = await client.request(6, "tools/call", {
        name: "session_search",
        arguments: { query: "chronicler budget", source: "pi" },
      });
      assert.match(searchPi.result.content[0].text, /ID: mcp-pi-1/);
      assert.doesNotMatch(searchPi.result.content[0].text, /ID: mcp-agy-1/);

      // 7. session_read AGY by UUID + include_tools
      const readAgy = await client.request(7, "tools/call", {
        name: "session_read",
        arguments: { session: "mcp-agy-1", include_tools: true },
      });
      assert.equal(readAgy.result.isError, undefined);
      assert.match(readAgy.result.content[0].text, /Chronicler MCP Check/);
      assert.match(readAgy.result.content[0].text, /read_file tool output details/);

      // 8. session_read AGY by direct path & pi by UUID
      const readAgyPath = await client.request(8, "tools/call", {
        name: "session_read",
        arguments: { session: agyFile },
      });
      assert.match(readAgyPath.result.content[0].text, /Path="\/workspace\/chronicler-engine\/src\/main\.rs"/);

      const readPi = await client.request(9, "tools/call", {
        name: "session_read",
        arguments: { session: "mcp-pi-1" },
      });
      assert.match(readPi.result.content[0].text, /fix chronicler turn budget/);

      // 9. Invalid inputs & protocol errors
      const badSource = await client.request(10, "tools/call", {
        name: "session_list",
        arguments: { source: "invalid-source" },
      });
      assert.equal(badSource.result.isError, true);

      const missingQuery = await client.request(11, "tools/call", {
        name: "session_search",
        arguments: { query: "" },
      });
      assert.equal(missingQuery.result.isError, true);

      const traversal = await client.request(12, "tools/call", {
        name: "session_read",
        arguments: { session: "/etc/passwd" },
      });
      assert.equal(traversal.result.isError, true);
      assert.match(traversal.result.content[0].text, /Access denied/);

      const unknownTool = await client.request(13, "tools/call", {
        name: "no_such_tool",
        arguments: {},
      });
      assert.equal(unknownTool.error.code, -32602);

      const unknownMethod = await client.request(14, "nonexistent/method");
      assert.equal(unknownMethod.error.code, -32601);

      client.sendRaw("{not valid json");
      const parseErr = await client.nextLine();
      assert.equal(parseErr.error.code, -32700);
    } finally {
      const code = await client.close();
      assert.equal(code, 0, `MCP exited with ${code}; stderr=${client.stderr()}`);
    }
  });
});
