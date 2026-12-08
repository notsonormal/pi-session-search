/**
 * Tests for resolveSyncAction — the pure decision function that maps
 * raw sync.interval config values to a sync mode (on-demand, timer, disabled).
 *
 * This isolates the logic from the ExtensionAPI so we can assert that
 * setInterval isn't scheduled when intervalMs === -1 without needing
 * a full pi runtime mock.
 */
import { describe, it, afterEach } from "node:test";
import assert from "node:assert/strict";
import { resolveSyncAction, resolveStaleAfter, resolveInitialSyncAction, isChildProcess } from "../index";

describe("resolveSyncAction", () => {
  it("returns disabled for -1", () => {
    assert.deepEqual(resolveSyncAction(-1), { mode: "disabled" });
  });

  it("returns a timer for positive values (explicit interval keeps the old timer)", () => {
    assert.deepEqual(resolveSyncAction(900_000), { mode: "timer", intervalMs: 900_000 });
  });

  it("falls back to on-demand for 0 with warning flag", () => {
    assert.deepEqual(resolveSyncAction(0), { mode: "on-demand", fallback: true });
  });

  it("falls back to on-demand for any negative value other than -1", () => {
    assert.deepEqual(resolveSyncAction(-2), { mode: "on-demand", fallback: true });
  });

  it("defaults to on-demand when undefined (no config), without a warning", () => {
    assert.deepEqual(resolveSyncAction(undefined), { mode: "on-demand" });
  });
});

describe("resolveStaleAfter", () => {
  it("defaults to 60 s without a warning", () => {
    assert.deepEqual(resolveStaleAfter(undefined), { staleAfterMs: 60_000 });
  });

  it("accepts 0 (refresh before every call) and positive values", () => {
    assert.deepEqual(resolveStaleAfter(0), { staleAfterMs: 0 });
    assert.deepEqual(resolveStaleAfter(5_000), { staleAfterMs: 5_000 });
  });

  it("falls back to the default for negative values with a warning flag", () => {
    assert.deepEqual(resolveStaleAfter(-1), { staleAfterMs: 60_000, fallback: true });
  });
});

describe("resolveInitialSyncAction", () => {
  it("returns skip: true for -1", () => {
    const result = resolveInitialSyncAction(-1);
    assert.equal(result.skip, true);
    assert.equal(result.delayMs, undefined);
    assert.equal(result.fallback, undefined);
  });

  it("returns immediate (delayMs: 0) for 0", () => {
    const result = resolveInitialSyncAction(0);
    assert.equal(result.skip, false);
    assert.equal(result.delayMs, 0);
    assert.equal(result.fallback, undefined);
  });

  it("returns delay for positive values", () => {
    const result = resolveInitialSyncAction(30_000);
    assert.equal(result.skip, false);
    assert.equal(result.delayMs, 30_000);
    assert.equal(result.fallback, undefined);
  });

  it("falls back to default for any negative value other than -1", () => {
    const result = resolveInitialSyncAction(-2);
    assert.equal(result.skip, false);
    assert.equal(result.delayMs, 0);
    assert.equal(result.fallback, true);
  });

  it("returns silent default when undefined (no config) — no fallback warning", () => {
    const result = resolveInitialSyncAction(undefined);
    assert.equal(result.skip, false);
    assert.equal(result.delayMs, 0);
    assert.equal(result.fallback, undefined); // absent config must not warn
  });
});

describe("isChildProcess", () => {
  const origDepth = process.env.PI_SUBAGENT_DEPTH;
  const origStdinIsTty = process.stdin.isTTY;

  afterEach(() => {
    // Restore environment.
    if (origDepth === undefined) {
      delete process.env.PI_SUBAGENT_DEPTH;
    } else {
      process.env.PI_SUBAGENT_DEPTH = origDepth;
    }
    // Restore stdin.isTTY via Object.defineProperty (it's a getter).
    Object.defineProperty(process.stdin, "isTTY", {
      value: origStdinIsTty,
      writable: false,
      enumerable: true,
      configurable: true,
    });
  });

  it("returns true when PI_SUBAGENT_DEPTH > 0", () => {
    process.env.PI_SUBAGENT_DEPTH = "1";
    assert.equal(isChildProcess(), true);
  });

  it("returns true when PI_SUBAGENT_DEPTH is deeply nested", () => {
    process.env.PI_SUBAGENT_DEPTH = "3";
    assert.equal(isChildProcess(), true);
  });

  it("returns false when PI_SUBAGENT_DEPTH is 0 and stdin is TTY", () => {
    process.env.PI_SUBAGENT_DEPTH = "0";
    Object.defineProperty(process.stdin, "isTTY", {
      value: true,
      writable: false,
      enumerable: true,
      configurable: true,
    });
    assert.equal(isChildProcess(), false);
  });

  it("returns true when stdin.isTTY is false (non-interactive)", () => {
    delete process.env.PI_SUBAGENT_DEPTH;
    Object.defineProperty(process.stdin, "isTTY", {
      value: false,
      writable: false,
      enumerable: true,
      configurable: true,
    });
    assert.equal(isChildProcess(), true);
  });

  it("returns false when both signals are absent (normal interactive session)", () => {
    delete process.env.PI_SUBAGENT_DEPTH;
    Object.defineProperty(process.stdin, "isTTY", {
      value: true,
      writable: false,
      enumerable: true,
      configurable: true,
    });
    assert.equal(isChildProcess(), false);
  });
});
