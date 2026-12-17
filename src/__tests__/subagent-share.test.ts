/**
 * In-process sub-agents (pi-inline-subagents) run in the main session's
 * process. Their copy of the extension must register the three tools and
 * answer them from the main session's index: no index, worker, sync or primer
 * of its own.
 */
import { afterEach, describe, it } from "node:test";
import assert from "node:assert/strict";
import { join } from "node:path";
import extension, { _setIndexWorkerEnabled } from "../index";
import { isSubagentSession, NO_MAIN_INDEX } from "../subagent-share";
import { createFakeHost, createFakeSubagent, untilWarm, writeSession } from "./helpers/fake-pi";

_setIndexWorkerEnabled(false);

const ROOT = join(import.meta.dirname, "__tmp_subagent_share__");
const IDS = Symbol.for("pi.subagentSessionIds");
const markSubagent = (id: string) => {
  const g = globalThis as any;
  (g[IDS] ??= new Set<string>()).add(id);
};

afterEach(() => {
  delete (globalThis as any)[IDS];
});

describe("sub-agent sessions share the main session's index", () => {
  it("answers its tools from the main index and does not start an index, sync or primer", async () => {
    const main = createFakeHost(ROOT, extension);
    try {
      writeSession(main.sessionsDir, "share-a", "alpha refactor of the parser");
      await main.start();
      await untilWarm(main, 5000);

      markSubagent("child-1");
      const child = createFakeSubagent(extension, "child-1");
      assert.deepEqual(child.toolNames().sort(), ["session_list", "session_read", "session_search"]);
      await child.start();

      const found = await child.tool("session_search", { query: "alpha" });
      assert.match(found, /ID: share-a/);
      assert.match(await child.tool("session_list", {}), /share-a/);
      assert.match(await child.tool("session_read", { session: "share-a" }), /alpha refactor/);

      assert.deepEqual(child.sent, [], "no primer");
      assert.deepEqual(child.notes, [], "no sync notices");

      await child.shutdown();
      assert.match(await main.tool("session_list", {}), /share-a/, "the child's shutdown leaves the main index open");
    } finally {
      await main.shutdown();
      main.cleanup();
    }
  });

  it("answers 'unavailable' once the main session ended, and has no index of its own", async () => {
    const main = createFakeHost(ROOT, extension);
    try {
      await main.start();
      await untilWarm(main, 5000);
      markSubagent("child-2");
      const child = createFakeSubagent(extension, "child-2");
      await child.start();
      await main.shutdown();
      assert.match(await child.tool("session_list", {}), new RegExp(NO_MAIN_INDEX));
    } finally {
      main.cleanup();
    }
  });
});

describe("isSubagentSession", () => {
  it("is true only for ids the host marked", () => {
    assert.equal(isSubagentSession("x"), false);
    assert.equal(isSubagentSession(undefined), false);
    markSubagent("x");
    assert.equal(isSubagentSession("x"), true);
    assert.equal(isSubagentSession("y"), false);
  });
});
