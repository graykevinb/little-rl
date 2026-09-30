import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { existsSync, realpathSync } from "node:fs";
import { dirname, isAbsolute, relative, resolve } from "node:path";

// Installed explicitly on every controller-owned session. Never allow researchers
// to bypass the single GPU worker through exec, eval, nested agents, or xd://.
export default function (pi: ExtensionAPI) {
  const newTests = new Set<string>();
  pi.on("tool_call", (event, ctx) => {
    const role = process.env.OMP_RESEARCH_ROLE;
    const readOnly: Record<string, true> = { read: true, find: true, grep: true, glob: true };
    const allowed: Record<string, true> = role === "researcher"
      ? { ...readOnly, edit: true, write: true }
      : readOnly;
    if (!allowed[event.toolName]) {
      return { block: true, reason: "Research controller owns execution, Git, queueing, and reports." };
    }
    if (event.toolName !== "edit" && event.toolName !== "write") return;
    const input = event.input as Record<string, unknown>;
    const paths: string[] = [];
    if (event.toolName === "write") {
      if (typeof input.path !== "string") return { block: true, reason: "Missing ordinary file path." };
      paths.push(input.path);
    } else {
      if (typeof input.input !== "string") return { block: true, reason: "Only hashline edits are permitted." };
      paths.push(...Array.from(input.input.matchAll(/^\[([^#\r\n]+)#[0-9A-F]{4}\]$/gm), m => m[1]));
      if (!paths.length || /^(MV |REM\s*$)/m.test(input.input)) {
        return { block: true, reason: "Only source edits; no moves or file deletion." };
      }
    }
    const root = realpathSync(ctx.cwd);
    for (const path of paths) {
      if (path.includes(":") || path.includes("\0")) return { block: true, reason: "Internal URLs and archive writes are forbidden." };
      const target = resolve(root, path);
      let ancestor = target;
      while (true) {
        try { ancestor = realpathSync(ancestor); break; }
        catch { const parent = dirname(ancestor); if (parent === ancestor) return { block: true, reason: "Unresolvable path." }; ancestor = parent; }
      }
      const rel = relative(root, target);
      const physical = relative(root, ancestor);
      const implementation = /^(sim|train)\//.test(rel) && rel.endsWith(".py");
      const newRegression = /^tests\/test_[^/]+\.py$/.test(rel)
        && (newTests.has(target) || (event.toolName === "write" && !existsSync(target)));
      if (isAbsolute(rel) || rel.startsWith("..") || physical.startsWith("..") || isAbsolute(physical)
          || (!implementation && !newRegression)) {
        return { block: true, reason: "Only sim/train Python edits or new behavior-regression test files are permitted; existing tests are immutable." };
      }
      if (newRegression) newTests.add(target);
    }
  });
}
