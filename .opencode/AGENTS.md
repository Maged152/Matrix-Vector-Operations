# Project Rules

- Do not run `git commit` or `git push` unless the user explicitly instructs you to do so.
- It is fine to edit files and run builds/tests without committing.
- Naming convention: use PascalCase for function names and snake_case for variable names.
- Keep each variable declaration and its initialization on one line.
- API parameter order: inputs (vectors/matrices) first, then outputs (vectors/matrices), then control parameters (e.g. `Norm_t`), and `cudaStream_t stream` last.
- For every new function/operation, always add all of the following and verify them before considering the work complete:
  - Scalar/CPU reference implementation
  - Unit test
  - Benchmark
  - Documentation (update the relevant file under `docs/`)

## Rule: Always Improving (Proactive Skill Creation)

While working on tasks, monitor for opportunities where creating or updating an OpenCode skill would make future work faster, more accurate, or more consistent.

### When to suggest a skill
Propose a new skill (or an update to an existing one) only when you notice a genuinely reusable pattern, such as:
- A multi-step workflow repeated across tasks (e.g., scaffolding modules, release checklists, migrations, testing routines).
- Project-specific conventions, commands, or pitfalls that took real trial-and-error to figure out.
- Specialized domain logic or formatting rules that should be followed consistently.

Require evidence that the pattern is worth capturing: it should have recurred multiple times or represent a non-trivial project pitfall. Prefer updating an existing skill over creating an overlapping one. Do NOT suggest a skill for one-off fixes, trivial commands, or tasks already covered by an existing skill.

### Required approval flow (Ask first)
Never create or modify a skill automatically. When you spot a strong candidate:
1. Finish the current task first (or wait for a natural pause) so you don't interrupt the workflow.
2. Check existing skills across all discovered locations to avoid duplicates: project `.opencode/skills/`, global `~/.config/opencode/skills/`, compatibility directories `.claude/skills/` and `.agents/skills/`, and any explicit `skills` entries in `opencode.json(c)`.
3. Ask the user concisely using this format:
   - **Why:** 1–2 sentences explaining what pattern makes a skill worthwhile.
   - **Proposed skill:** `<kebab-case-name>` and whether it should be **project-scoped** (`.opencode/skills/<name>/SKILL.md`) or **global** (`~/.config/opencode/skills/<name>/SKILL.md`).
   - **What it will include:** 2–4 bullet points summarizing the workflow steps.
   - **Question:** Ask if they want you to create it now.

When updating an existing skill, preserve its curated content unless the user approves a rewrite. If the user declines, do not suggest that same skill again in the current session.

### Skill creation/update format (After approval)
Once the user approves, create or update `<target-dir>/<kebab-case-name>/SKILL.md` with:
- Valid YAML frontmatter containing `name` (display label) and a specific `description` stating when OpenCode should trigger the skill. The directory name is the skill ID and must be lowercase kebab-case.
- Clear, step-by-step instructions and verification checks in the Markdown body, updated to match the current codebase conventions.
- Optional supporting files (`references/`, `scripts/`, or templates) in the same skill directory only if needed.
- After writing, verify the file exists, frontmatter is valid, and the ID matches the directory name.

Example structure:
---
name: Example Skill
description: Use when performing [specific trigger condition] to ensure [expected outcome]
---

## Workflow
1. [Step 1]
2. [Step 2]
