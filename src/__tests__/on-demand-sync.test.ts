/**
 * Sync modes as the extension runs them: by default no timer, and the tools
 * refresh first when the index is stale; an explicit `sync.interval > 0`
 * keeps the periodic timer; `-1` does neither.
 *
 * Runs the index in-process (deterministic, no worker thread).
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { join } from "node:path";
import extension, { _setIndexWorkerEnabled } from "../index";
import { createFakeHost, untilWarm, writeSession } from "./helpers/fake-pi";
import type { FakeHost } from "./helpers/fake-pi";

_setIndexWorkerEnabled(false);

const ROOT = join(import.meta.dirname, "__tmp_on_demand_sync__");

/** Whether the session is indexed, read from the DB without going through a tool. */
function indexed(host: FakeHost, id: string): boolean {
  const db = new DatabaseSync(join(host.indexDir, "sessions-fts.db"));
  try {
    return db.prepare("SELECT 1 FROM session_meta WHERE id = ? AND ftsRowid IS NOT NULL").get(id) !== undefined;
  } finally {
    db.close();
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function startWarm(config: Record<string, unknown>): Promise<FakeHost> {
  const host = createFakeHost(ROOT, extension, config);
  writeSession(host.sessionsDir, "first", "alpha parser");
  await host.start();
  await untilWarm(host, 5000);
  return host;
}

describe("sync modes", () => {
  it("default: no timer; a tool call refreshes a stale index first", async () => {
    // No sync.interval: on-demand. staleAfter 0: every call is stale.
    const host = await startWarm({ sync: { staleAfter: 0 } });
    try {
      writeSession(host.sessionsDir, "second", "beta lambda");
      await sleep(300);
      assert.equal(indexed(host, "second"), false, "nothing syncs without a tool call");

      const found = await host.tool("session_search", { query: "lambda" });
      assert.match(found, /ID: second/);

      writeSession(host.sessionsDir, "third", "gamma");
      assert.match(await host.tool("session_list", {}), /3 sessions \(3 total indexed\)/);

      writeSession(host.sessionsDir, "fourth", "delta");
      assert.doesNotMatch(await host.tool("session_read", { session: "fourth" }), /Session not found/);
    } finally {
      await host.shutdown();
      host.cleanup();
    }
  });

  it("default: a fresh index answers without a refresh", async () => {
    // The startup sync counts as the last refresh; 1 h threshold keeps it fresh.
    const host = await startWarm({ sync: { staleAfter: 3_600_000 } });
    try {
      writeSession(host.sessionsDir, "second", "beta lambda");
      const found = await host.tool("session_search", { query: "lambda" });
      assert.doesNotMatch(found, /ID: second/);
      assert.equal(indexed(host, "second"), false);
    } finally {
      await host.shutdown();
      host.cleanup();
    }
  });

  it("explicit sync.interval > 0 keeps the periodic timer", async () => {
    const host = await startWarm({ sync: { interval: 50 } });
    try {
      writeSession(host.sessionsDir, "second", "beta lambda");
      const deadline = Date.now() + 3000;
      while (!indexed(host, "second")) {
        assert.ok(Date.now() < deadline, "timer did not index the new session");
        await sleep(20);
      }
    } finally {
      await host.shutdown();
      host.cleanup();
    }
  });

  it("sync.interval -1: no timer and no on-demand refresh", async () => {
    const host = await startWarm({ sync: { interval: -1, staleAfter: 0 } });
    try {
      writeSession(host.sessionsDir, "second", "beta lambda");
      await sleep(200);
      assert.doesNotMatch(await host.tool("session_search", { query: "lambda" }), /ID: second/);
      assert.equal(indexed(host, "second"), false);
    } finally {
      await host.shutdown();
      host.cleanup();
    }
  });
});
