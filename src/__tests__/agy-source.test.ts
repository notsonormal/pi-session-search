import { afterEach, beforeEach, describe, it } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { delimiter, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { Embedder } from "../embedder";
import { FtsSessionIndex } from "../fts-index";
import { discoverSessionFiles, parseSession, readSessionId } from "../parser";
import { readSessionConversation } from "../reader";
import { SessionIndex } from "../session-index";
import {
  discoverAgySessionFiles,
  extractAgySystemPrompt,
  extractAgyUserRequest,
  loadAgyMetadataMap,
  parseAgySession,
  resolveAntigravityDirs,
  unwrapAgyArg,
} from "../sources/agy";
import { cwdToProjectSlug, slugToProject } from "../utils";

const TMP_ROOT = join(import.meta.dirname, "__tmp_agy_source__");

function makeAgyTranscript(
  brainRoot: string,
  uuid: string,
  lines: Record<string, unknown>[],
): string {
  const dir = join(brainRoot, uuid, ".system_generated", "logs");
  mkdirSync(dir, { recursive: true });
  const file = join(dir, "transcript.jsonl");
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n", "utf8");
  return file;
}

function makePiSession(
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
        content: [{ type: "text", text: "Done." }],
      },
    },
  ];
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n", "utf8");
  return file;
}

function createSummariesDb(
  agyRoot: string,
  rows: {
    conversation_id: string;
    title?: string;
    workspace_uris?: string;
    agent_name?: string;
    parent_conversation_id?: string;
    nesting_depth?: number;
  }[],
): void {
  mkdirSync(agyRoot, { recursive: true });
  const db = new DatabaseSync(join(agyRoot, "conversation_summaries.db"));
  db.exec(`
    CREATE TABLE conversation_summaries (
      conversation_id TEXT PRIMARY KEY,
      title TEXT NOT NULL DEFAULT "",
      workspace_uris TEXT NOT NULL DEFAULT "",
      agent_name TEXT NOT NULL DEFAULT "",
      parent_conversation_id TEXT NOT NULL DEFAULT "",
      nesting_depth INTEGER NOT NULL DEFAULT 0,
      raw_summary BLOB
    );
    CREATE VIRTUAL TABLE conversations_fts USING fts5(conversation_id UNINDEXED, title);
  `);
  const ins = db.prepare(`
    INSERT INTO conversation_summaries
      (conversation_id, title, workspace_uris, agent_name, parent_conversation_id, nesting_depth, raw_summary)
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `);
  const insFts = db.prepare(
    "INSERT INTO conversations_fts (rowid, conversation_id, title) VALUES (?, ?, ?)",
  );
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    ins.run(
      r.conversation_id,
      r.title ?? "",
      r.workspace_uris ?? "",
      r.agent_name ?? "",
      r.parent_conversation_id ?? "",
      r.nesting_depth ?? 0,
      Buffer.from([0xde, 0xad, 0xbe, 0xef]),
    );
    // Big int64 rowid in conversations_fts that would overflow JS number if touched
    insFts.run(BigInt("9007199254740999") + BigInt(i), r.conversation_id, r.title ?? "");
  }
  db.close();
}

const stubEmbedder: Embedder = {
  async embed(text: string) {
    const vec = new Array(8).fill(0);
    for (let i = 0; i < text.length; i++) {
      vec[i % 8] += (text.charCodeAt(i) % 19) / 19;
    }
    return vec;
  },
  async embedBatch(texts: string[]) {
    return Promise.all(texts.map((t) => this.embed(t)));
  },
};

describe("Antigravity source adapter & unified indexing", () => {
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

  it("cwdToProjectSlug matches pi's --<slug>-- convention and round-trips with slugToProject", () => {
    assert.equal(cwdToProjectSlug("/workspace/chronicler-engine"), "--workspace-chronicler-engine--");
    assert.equal(cwdToProjectSlug("/workspace/chronicler-engine/"), "--workspace-chronicler-engine--");
    assert.equal(slugToProject(cwdToProjectSlug("/workspace/app")), "workspace/app");
    assert.equal(slugToProject(cwdToProjectSlug("/workspace/chronicler-engine")), "workspace/chronicler/engine");
    assert.equal(cwdToProjectSlug(""), "unknown");
  });

  it("enforces test-isolation rule on resolveAntigravityDirs and discoverSessionFiles", () => {
    const fakeHome = join(TMP_ROOT, "home");
    const defaultAgyBrain = join(fakeHome, ".gemini", "antigravity-cli", "brain");
    const customPiDir = join(TMP_ROOT, "custom-pi");
    const explicitAgyBrain = join(TMP_ROOT, "explicit-agy", "brain");

    makeAgyTranscript(defaultAgyBrain, "host-agy-1", [
      { type: "USER_INPUT", created_at: "2026-12-13T10:00:00Z", content: "<USER_REQUEST>host session</USER_REQUEST>" },
    ]);
    makeAgyTranscript(explicitAgyBrain, "explicit-agy-1", [
      { type: "USER_INPUT", created_at: "2026-12-13T10:00:00Z", content: "<USER_REQUEST>explicit session</USER_REQUEST>" },
    ]);
    makePiSession(customPiDir, "--workspace-foo--", "pi-1", "/workspace/foo", "hello pi");

    process.env.HOME = fakeHome;
    delete process.env.PI_SESSION_DIR;
    delete process.env.ANTIGRAVITY_BRAIN_DIRS;

    // 1. Default unset sessionDir + unset PI_SESSION_DIR -> discovers host AGY
    assert.deepEqual(resolveAntigravityDirs(), [
      join(fakeHome, ".gemini", "antigravity-cli", "brain"),
      join(fakeHome, ".gemini", "antigravity", "brain"),
    ]);
    const defaultDiscovered = discoverSessionFiles([], [], undefined, undefined);
    assert.ok(defaultDiscovered.some((d) => d.file.includes("host-agy-1")));

    // 2. Explicit sessionDir WITHOUT antigravityDirs -> isolates away host AGY
    assert.deepEqual(resolveAntigravityDirs({ sessionDir: customPiDir }), []);
    const isolatedByParam = discoverSessionFiles([], [], customPiDir, join(TMP_ROOT, "arch"));
    assert.equal(isolatedByParam.some((d) => d.file.includes("host-agy-1")), false);
    assert.equal(isolatedByParam.length, 1);

    // 3. Explicit PI_SESSION_DIR env WITHOUT antigravityDirs -> isolates away host AGY
    process.env.PI_SESSION_DIR = customPiDir;
    assert.deepEqual(resolveAntigravityDirs(), []);
    const isolatedByEnv = discoverSessionFiles([], []);
    assert.equal(isolatedByEnv.some((d) => d.file.includes("host-agy-1")), false);

    // 4. Explicit antigravityDirs overrides isolation
    const withExplicitParam = discoverSessionFiles([], [], customPiDir, join(TMP_ROOT, "arch"), {
      antigravityDirs: [explicitAgyBrain],
    });
    assert.ok(withExplicitParam.some((d) => d.file.includes("explicit-agy-1")));
    assert.equal(withExplicitParam.some((d) => d.file.includes("host-agy-1")), false);

    // 5. ANTIGRAVITY_BRAIN_DIRS env (delimiter-separated + dedup) overrides isolation
    process.env.ANTIGRAVITY_BRAIN_DIRS = `${explicitAgyBrain}${delimiter}${explicitAgyBrain}`;
    assert.deepEqual(resolveAntigravityDirs({ sessionDir: customPiDir }), [explicitAgyBrain]);
    const withEnv = discoverSessionFiles([], [], customPiDir, join(TMP_ROOT, "arch"));
    assert.equal(withEnv.filter((d) => d.file.includes("explicit-agy-1")).length, 1);

    // 6. antigravityEnabled=false disables AGY even when ANTIGRAVITY_BRAIN_DIRS is set
    assert.deepEqual(resolveAntigravityDirs({ antigravityEnabled: false }), []);
    const disabled = discoverSessionFiles([], [], customPiDir, join(TMP_ROOT, "arch"), {
      antigravityEnabled: false,
      antigravityDirs: [explicitAgyBrain],
    });
    assert.equal(disabled.some((d) => d.source === "agy"), false);
  });

  it("reads conversation_summaries.db safely and excludes subagents unless includeSubagents is true", () => {
    const agyRoot = join(TMP_ROOT, "agy");
    const brainRoot = join(agyRoot, "brain");

    createSummariesDb(agyRoot, [
      {
        conversation_id: "main-conv",
        title: "Implement feature X",
        workspace_uris: JSON.stringify(["file:///workspace/chronicler-engine"]),
        nesting_depth: 0,
      },
      {
        conversation_id: "sub-depth",
        title: "",
        workspace_uris: JSON.stringify(["file:///workspace/chronicler-engine"]),
        agent_name: "scout",
        parent_conversation_id: "main-conv",
        nesting_depth: 1,
      },
      {
        conversation_id: "sub-parent",
        title: "",
        workspace_uris: JSON.stringify(["file:///workspace/chronicler-engine"]),
        agent_name: "implementer",
        parent_conversation_id: "main-conv",
        nesting_depth: 0,
      },
    ]);

    makeAgyTranscript(brainRoot, "main-conv", [
      { type: "USER_INPUT", created_at: "2026-12-13T12:00:00Z", content: "<USER_REQUEST>Build feature X</USER_REQUEST>" },
    ]);
    makeAgyTranscript(brainRoot, "sub-depth", [
      {
        type: "SYSTEM_MESSAGE",
        created_at: "2026-12-13T12:01:00Z",
        content: "<SYSTEM_MESSAGE>\n[Message] timestamp=2026-12-13T12:01:00Z sender=main-conv priority=HIGH content=Investigate module Y thoroughly\n</SYSTEM_MESSAGE>",
      },
    ]);
    makeAgyTranscript(brainRoot, "sub-parent", [
      {
        type: "SYSTEM_MESSAGE",
        created_at: "2026-12-13T12:02:00Z",
        content: "<SYSTEM_MESSAGE>Implement patch Z</SYSTEM_MESSAGE>",
      },
    ]);

    const meta = loadAgyMetadataMap(brainRoot);
    assert.equal(meta.size, 3);
    assert.equal(meta.get("main-conv")?.title, "Implement feature X");

    // Default: subagents excluded
    const defaultDiscovered = discoverAgySessionFiles({ antigravityDirs: [brainRoot] });
    assert.equal(defaultDiscovered.length, 1);
    assert.ok(defaultDiscovered[0].file.includes("main-conv"));

    // includeSubagents: true includes subagents and extracts SYSTEM_MESSAGE kickoff prompt
    const allDiscovered = discoverAgySessionFiles({
      antigravityDirs: [brainRoot],
      includeSubagents: true,
    });
    assert.equal(allDiscovered.length, 3);

    const subEntry = allDiscovered.find((d) => d.file.includes("sub-depth"))!;
    const parsedSub = parseSession(subEntry.file, false, {
      agyMeta: subEntry.agyMeta,
      hasAgyMeta: subEntry.hasAgyMeta,
      includeSubagents: true,
    });
    assert.ok(parsedSub);
    assert.equal(parsedSub.userMessageCount, 1);
    assert.equal(parsedSub.firstUserMessage, "Investigate module Y thoroughly");
    assert.equal(parsedSub.cwd, "/workspace/chronicler-engine");
  });

  it("tolerates missing or corrupt conversation_summaries.db and falls back to longest common dir", () => {
    const agyRoot = join(TMP_ROOT, "agy-nodb");
    const brainRoot = join(agyRoot, "brain");

    const file = makeAgyTranscript(brainRoot, "no-db-conv", [
      { type: "USER_INPUT", created_at: "2026-12-13T10:00:00Z", content: "Raw prompt without tags" },
      {
        type: "PLANNER_RESPONSE",
        created_at: "2026-12-13T10:00:05Z",
        model: "gemini-4-neon-medium",
        input_tokens: 100,
        output_tokens: 50,
        content: "Checking files",
        tool_calls: [
          { name: "read_file", args: { Path: JSON.stringify("/workspace/app/src/a.ts") } },
          { name: "edit_file", args: { Path: JSON.stringify("/workspace/app/tests/b.ts") } },
        ],
      },
    ]);

    // Missing DB
    assert.equal(loadAgyMetadataMap(brainRoot).size, 0);
    const parsed = parseAgySession(file);
    assert.ok(parsed);
    assert.equal(parsed.cwd, "/workspace/app");
    assert.equal(parsed.projectSlug, "--workspace-app--");
    assert.equal(parsed.firstUserMessage, "Raw prompt without tags");

    // Corrupt DB
    writeFileSync(join(agyRoot, "conversation_summaries.db"), "not a sqlite file", "utf8");
    assert.equal(loadAgyMetadataMap(brainRoot).size, 0);
  });

  it("readSessionId resolves AGY UUID in O(1) without touching disk", () => {
    const fakePath = join(
      TMP_ROOT,
      "does-not-exist",
      "brain",
      "12345678-abcd-ef00-1111-222233334444",
      ".system_generated",
      "logs",
      "transcript.jsonl",
    );
    assert.equal(readSessionId(fakePath), "12345678-abcd-ef00-1111-222233334444");
  });

  it("parses AGY transcripts: USER_REQUEST, double-JSON args, TargetFile, tokens, CHECKPOINT, and 50k cap", () => {
    const agyRoot = join(TMP_ROOT, "agy-parse");
    const brainRoot = join(agyRoot, "brain");
    const uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";

    createSummariesDb(agyRoot, [
      {
        conversation_id: uuid,
        title: "Refactor Wayfinder Parser",
        workspace_uris: JSON.stringify(["file:///workspace/chronicler-engine"]),
      },
    ]);

    const hugeAssistant = "A".repeat(60_000);
    const file = makeAgyTranscript(brainRoot, uuid, [
      {
        type: "USER_INPUT",
        created_at: "2026-12-13T11:00:00Z",
        content: [
          "<USER_REQUEST>",
          "Fix parser bug and add tests",
          "</USER_REQUEST>",
          "<ADDITIONAL_METADATA>",
          "The current local time is: 2026-12-13T11:00:00Z.",
          "/chief-of-staff is a [Slash Command]:",
          "<SKILL>Inlined skill instructions that must be stripped</SKILL>",
          "</ADDITIONAL_METADATA>",
        ].join("\n"),
      },
      {
        type: "PLANNER_RESPONSE",
        created_at: "2026-12-13T11:00:05Z",
        model: "gemini-4-neon-medium",
        input_tokens: 1000,
        output_tokens: 250,
        content: hugeAssistant,
        tool_calls: [
          { name: "read_file", args: { Path: JSON.stringify("/workspace/chronicler-engine/src/lib.rs") } },
          { name: "edit_file", args: { Path: JSON.stringify("/workspace/chronicler-engine/src/game.rs") } },
          { name: "write_file", args: { TargetFile: JSON.stringify("/workspace/chronicler-engine/tests/new.rs") } },
          { name: "read_file", args: { Path: "/workspace/chronicler-engine/README.md" } },
        ],
      },
      {
        type: "CHECKPOINT",
        created_at: "2026-12-13T11:05:00Z",
        content: "Compacted summary of parser changes",
      },
    ]);

    assert.equal(unwrapAgyArg(JSON.stringify("/tmp/x")), "/tmp/x");
    assert.equal(unwrapAgyArg("/tmp/plain"), "/tmp/plain");
    assert.equal(
      extractAgyUserRequest("<USER_REQUEST>\nHello\n</USER_REQUEST>\n<SKILL>secret</SKILL>"),
      "Hello",
    );
    assert.equal(
      extractAgySystemPrompt("<SYSTEM_MESSAGE>\n[Message] timestamp=t sender=s content=Do X\n</SYSTEM_MESSAGE>"),
      "Do X",
    );

    const parsed = parseSession(file, false);
    assert.ok(parsed);
    assert.equal(parsed.id, uuid);
    assert.equal(parsed.source, "agy");
    assert.equal(parsed.archived, false);
    assert.equal(parsed.name, "Refactor Wayfinder Parser");
    assert.equal(parsed.cwd, "/workspace/chronicler-engine");
    assert.equal(parsed.projectSlug, "--workspace-chronicler-engine--");
    assert.equal(parsed.startedAt, "2026-12-13T11:00:00Z");
    assert.equal(parsed.endedAt, "2026-12-13T11:05:00Z");
    assert.equal(parsed.userMessageCount, 1);
    assert.equal(parsed.assistantMessageCount, 1);
    assert.equal(parsed.firstUserMessage, "Fix parser bug and add tests");
    assert.deepEqual(parsed.userMessages, ["Fix parser bug and add tests"]);
    assert.equal(parsed.assistantText.length, 50_000);
    assert.deepEqual(parsed.models, ["gemini-4-neon-medium"]);
    assert.equal(parsed.totalTokens, 1250);
    assert.deepEqual(parsed.filesRead, [
      "/workspace/chronicler-engine/src/lib.rs",
      "/workspace/chronicler-engine/README.md",
    ]);
    assert.deepEqual(parsed.filesModified, [
      "/workspace/chronicler-engine/src/game.rs",
      "/workspace/chronicler-engine/tests/new.rs",
    ]);
    assert.deepEqual(parsed.compactionSummaries, ["Compacted summary of parser changes"]);
    assert.deepEqual(parsed.toolCalls, [
      { name: "read_file", count: 2 },
      { name: "edit_file", count: 1 },
      { name: "write_file", count: 1 },
    ]);
  });

  it("renders AGY conversations with unwrapped tool args, [Compaction Summary], includeTools, and pagination", () => {
    const agyRoot = join(TMP_ROOT, "agy-read");
    const brainRoot = join(agyRoot, "brain");
    const uuid = "bbbbbbbb-1111-2222-3333-444444444444";

    createSummariesDb(agyRoot, [
      {
        conversation_id: uuid,
        title: "Debug Session",
        workspace_uris: JSON.stringify(["file:///workspace/chronicler-engine"]),
      },
    ]);

    const file = makeAgyTranscript(brainRoot, uuid, [
      {
        type: "SYSTEM_MESSAGE",
        created_at: "2026-12-13T10:00:00Z",
        content: "<SYSTEM_MESSAGE>System boot context</SYSTEM_MESSAGE>",
      },
      {
        type: "USER_INPUT",
        created_at: "2026-12-13T10:00:01Z",
        content: "<USER_REQUEST>Inspect main.rs</USER_REQUEST><ADDITIONAL_METADATA>ignored</ADDITIONAL_METADATA>",
      },
      {
        type: "PLANNER_RESPONSE",
        created_at: "2026-12-13T10:00:02Z",
        model: "gemini-4-neon-medium",
        content: "Reading main.rs now.",
        tool_calls: [
          { name: "read_file", args: { Path: JSON.stringify("/workspace/chronicler-engine/src/main.rs") } },
          { name: "run_command", args: { CommandLine: JSON.stringify("cargo test") } },
        ],
      },
      {
        type: "GENERIC",
        created_at: "2026-12-13T10:00:03Z",
        content: "GENERIC TOOL OUTPUT PAYLOAD",
      },
      {
        type: "CHECKPOINT",
        created_at: "2026-12-13T10:00:04Z",
        content: "Milestone reached",
      },
    ]);

    // Default includeTools=false excludes SYSTEM_MESSAGE and GENERIC
    const page1 = readSessionConversation(file, { offset: 0, limit: 2, includeTools: false });
    assert.match(page1, /Session: bbbbbbbb-1111-2222-3333-444444444444 \(Debug Session\)/);
    assert.match(page1, /Source: agy/);
    assert.match(page1, /CWD: \/workspace\/chronicler-engine/);
    assert.match(page1, /Total entries: 3 \(showing 1-2\)/);
    assert.match(page1, /Inspect main\.rs/);
    assert.doesNotMatch(page1, /ADDITIONAL_METADATA|ignored/);
    assert.match(page1, /Path="\/workspace\/chronicler-engine\/src\/main\.rs"/);
    assert.match(page1, /CommandLine="cargo test"/);
    assert.doesNotMatch(page1, /GENERIC TOOL OUTPUT PAYLOAD|System boot context/);
    assert.match(page1, /1 more entries\. Use offset=2 to continue\./);

    const page2 = readSessionConversation(file, { offset: 2, limit: 2, includeTools: false });
    assert.match(page2, /\[Compaction Summary\]/);
    assert.match(page2, /Milestone reached/);

    // includeTools=true includes GENERIC and SYSTEM_MESSAGE
    const withTools = readSessionConversation(file, { offset: 0, limit: 10, includeTools: true });
    assert.match(withTools, /Total entries: 5/);
    assert.match(withTools, /System boot context/);
    assert.match(withTools, /GENERIC TOOL OUTPUT PAYLOAD/);
  });

  it("unifies pi and agy in FtsSessionIndex and SessionIndex with source filtering and zero-migration legacy compatibility", async () => {
    const piDir = join(TMP_ROOT, "pi-sessions");
    const piArch = join(TMP_ROOT, "pi-archive");
    const agyRoot = join(TMP_ROOT, "agy-unified");
    const agyBrain = join(agyRoot, "brain");
    const ftsIndexDir = join(TMP_ROOT, "fts-index");
    const vecIndexDir = join(TMP_ROOT, "vec-index");

    makePiSession(
      piDir,
      "--workspace-chronicler-engine--",
      "pi-ce-1",
      "/workspace/chronicler-engine",
      "debug narrator token budget issue",
      "2026-12-10T10:00:00Z",
    );
    makePiSession(
      piDir,
      "--workspace-other--",
      "pi-other-1",
      "/workspace/other",
      "unrelated css tweak",
      "2026-12-09T10:00:00Z",
    );

    createSummariesDb(agyRoot, [
      {
        conversation_id: "agy-ce-1",
        title: "Wayfinder Narrator Budget",
        workspace_uris: JSON.stringify(["file:///workspace/chronicler-engine"]),
      },
    ]);
    makeAgyTranscript(agyBrain, "agy-ce-1", [
      {
        type: "USER_INPUT",
        created_at: "2026-12-13T10:00:00Z",
        content: "<USER_REQUEST>investigate narrator token budget in chronicler</USER_REQUEST>",
      },
      {
        type: "PLANNER_RESPONSE",
        created_at: "2026-12-13T10:00:05Z",
        model: "gemini-4-neon-medium",
        content: "Checking narrator budget.",
      },
    ]);

    // 1. Seed a legacy row lacking `source` in FTS5 DB to verify zero-migration compatibility
    const seedFts = new FtsSessionIndex(ftsIndexDir, [], [], piDir, piArch, {
      antigravityDirs: [agyBrain],
    });
    await seedFts.load();
    await seedFts.sync();
    seedFts.close();

    const db = new DatabaseSync(join(ftsIndexDir, "sessions-fts.db"));
    const mode = (db.prepare("PRAGMA journal_mode").get() as any).journal_mode;
    assert.equal(String(mode).toLowerCase(), "wal");

    // Verify column schema unchanged (12 columns) and insert a legacy row missing `source`
    const legacySession = {
      file: "/legacy/pi.jsonl",
      id: "legacy-pi-1",
      startedAt: "2026-12-01T10:00:00Z",
      endedAt: "2026-12-01T10:05:00Z",
      cwd: "/workspace/chronicler-engine",
      archived: false,
      projectSlug: "--workspace-chronicler-engine--",
      models: [],
      userMessageCount: 1,
      assistantMessageCount: 1,
      toolCalls: [],
      filesRead: [],
      filesModified: [],
      firstUserMessage: "legacy narrator budget session",
      userMessages: ["legacy narrator budget session"],
      assistantText: "",
      compactionSummaries: [],
      branchSummaries: [],
      totalCost: 0,
      totalTokens: 0,
    };
    db.prepare(
      "INSERT INTO sessions (id, file, archived, startedAt, projectSlug, cwd, mtimeMs, sizeBytes, json, summary, name, content) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    ).run(
      legacySession.id,
      legacySession.file,
      0,
      legacySession.startedAt,
      legacySession.projectSlug,
      legacySession.cwd,
      1,
      10,
      JSON.stringify(legacySession),
      "legacy summary",
      "",
      "legacy narrator budget session",
    );
    db.close();

    // Open FtsSessionIndex WITHOUT dropping/rebuilding legacy row (load() does not sync/drop)
    const fts = new FtsSessionIndex(ftsIndexDir, [], [], piDir, piArch, {
      antigravityDirs: [agyBrain],
    });
    await fts.load();
    try {
      const allNarrator = await fts.search("narrator", 10, undefined, "chronicler-engine");
      assert.deepEqual(
        allNarrator.map((r) => r.session.id).sort(),
        ["agy-ce-1", "legacy-pi-1", "pi-ce-1"],
      );

      const piOnly = await fts.search("narrator", 10, undefined, "chronicler-engine", "pi");
      assert.deepEqual(piOnly.map((r) => r.session.id).sort(), ["legacy-pi-1", "pi-ce-1"]);

      const agyOnly = await fts.search("narrator", 10, undefined, "chronicler-engine", "agy");
      assert.deepEqual(agyOnly.map((r) => r.session.id), ["agy-ce-1"]);

      assert.deepEqual(
        fts.list({ project: "chronicler-engine" }).map((s) => s.id),
        ["agy-ce-1", "pi-ce-1", "legacy-pi-1"],
      );
      assert.deepEqual(
        fts.list({ source: "pi" }).map((s) => s.id),
        ["pi-ce-1", "pi-other-1", "legacy-pi-1"],
      );
      assert.deepEqual(
        fts.list({ source: "agy" }).map((s) => s.id),
        ["agy-ce-1"],
      );
    } finally {
      fts.close();
    }

    // 2. Hybrid SessionIndex with both pi & agy + legacy entry lacking `source`
    const vec = new SessionIndex(stubEmbedder, vecIndexDir, [], [], piDir, piArch, "rrf", {
      antigravityDirs: [agyBrain],
    });
    await vec.load();
    await vec.sync();
    vec.close();

    // Inject a legacy session-index.json entry missing `source` to test backward compatibility
    const vecJsonPath = join(vecIndexDir, "session-index.json");
    const vecData = JSON.parse(readFileSync(vecJsonPath, "utf8"));
    const piClone = structuredClone(vecData.sessions["pi-ce-1"]);
    delete piClone.session.source;
    piClone.session.id = "legacy-vec-pi-1";
    piClone.session.firstUserMessage = "legacy narrator vector session";
    vecData.sessions["legacy-vec-pi-1"] = piClone;
    writeFileSync(vecJsonPath, JSON.stringify(vecData), "utf8");

    // Verify search & list filtering on SessionIndex
    const vec2 = new SessionIndex(stubEmbedder, vecIndexDir, [], [], piDir, piArch, "rrf", {
      antigravityDirs: [agyBrain],
    });
    await vec2.load();
    try {
      const bothProj = await vec2.search("narrator", 10, undefined, "chronicler-engine");
      assert.deepEqual(
        bothProj.map((r) => r.session.id).sort(),
        ["agy-ce-1", "legacy-vec-pi-1", "pi-ce-1"],
      );

      const vecPi = await vec2.search("narrator", 10, undefined, "chronicler-engine", "pi");
      assert.deepEqual(vecPi.map((r) => r.session.id).sort(), ["legacy-vec-pi-1", "pi-ce-1"]);

      const vecAgy = await vec2.search("narrator", 10, undefined, "chronicler-engine", "agy");
      assert.deepEqual(vecAgy.map((r) => r.session.id), ["agy-ce-1"]);

      assert.deepEqual(vec2.list({ source: "agy" }).map((s) => s.id), ["agy-ce-1"]);
      assert.deepEqual(
        vec2.list({ source: "pi" }).map((s) => s.id).sort(),
        ["legacy-vec-pi-1", "pi-ce-1", "pi-other-1"],
      );
    } finally {
      vec2.close();
    }
  });
});
