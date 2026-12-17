/**
 * How an in-process sub-agent shares the main session's index.
 *
 * An in-process sub-agent (pi-inline-subagents) runs in the main session's
 * process, so the env and TTY checks of `isChildProcess` do not see it. Two
 * process-wide slots on `globalThis` (`Symbol.for`, so every copy of this
 * module sees the same ones, whatever loads it) carry the hand-off:
 *
 * - The host of the sub-agents adds the session id of each sub-agent session to
 *   `SUBAGENT_SESSION_IDS` before the session's extensions start, and removes it
 *   when the session ends.
 * - The main session publishes its tool context. A sub-agent's copy of this
 *   extension registers the same three tools but answers them from that context:
 *   no index, no worker, no sync, no primer of its own.
 */
import type { ToolRuntimeContext } from "./tools";

/** The set of session ids of live sub-agent sessions. Written by the host, read here. */
const SUBAGENT_SESSION_IDS = Symbol.for("pi.subagentSessionIds");

/** The tool context of the main session of this process, while its index is open. */
const MAIN_TOOL_CONTEXT = Symbol.for("pi-session-search.mainToolContext");

type Slots = { [SUBAGENT_SESSION_IDS]?: Set<string>; [MAIN_TOOL_CONTEXT]?: ToolRuntimeContext };

const slots = (): Slots => globalThis as unknown as Slots;

/** True when `sessionId` belongs to an in-process sub-agent session. */
export function isSubagentSession(sessionId: string | undefined): boolean {
  return sessionId !== undefined && slots()[SUBAGENT_SESSION_IDS]?.has(sessionId) === true;
}

/** Publishes the main session's tool context. Returns a function that withdraws it, if it is still the published one. */
export function publishMainToolContext(context: ToolRuntimeContext): () => void {
  slots()[MAIN_TOOL_CONTEXT] = context;
  return () => {
    if (slots()[MAIN_TOOL_CONTEXT] === context) delete slots()[MAIN_TOOL_CONTEXT];
  };
}

/** The published tool context of the main session, if there is one. */
export function mainToolContext(): ToolRuntimeContext | undefined {
  return slots()[MAIN_TOOL_CONTEXT];
}

/** What a sub-agent's tools answer when the main session's index is not there. */
export const NO_MAIN_INDEX = "Session index unavailable: the main session has no open index.";

/** A tool context that forwards to the main session's, looked up on each call so it follows the main session's index. */
export function forwardingToolContext(): ToolRuntimeContext {
  return {
    getUsableIndex: () => mainToolContext()?.getUsableIndex() ?? NO_MAIN_INDEX,
    isWarming: () => mainToolContext()?.isWarming() ?? false,
    refreshBeforeAnswer: async () => (await mainToolContext()?.refreshBeforeAnswer()) ?? "",
    getAllowedRoots: () => mainToolContext()?.getAllowedRoots() ?? [],
  };
}
