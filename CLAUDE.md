# Vectyped

## Library reference (`lib-docs`)

Don't rely on memory for what the project's own libraries export. Read it from the generated reference instead:

- `.claude/lib-docs/<package>.md` - one file per library: version, import paths, and every type declaration (signatures and doc comments). Generated from the installed `node_modules` by `scripts/lib-docs.mjs`, run on `pnpm install` (`postinstall`), or on demand with `pnpm lib-docs`. Gitignored. Packages with scoped names use `__` in place of `/`.
- The allowlist is the `claudeLibDocs` array in `package.json`. Add a dependency's name there to get it documented.
- `node_modules/<package>/README.md` has usage prose and examples. READMEs can be wrong or stale; the declarations are the source of truth.
- If `.claude/lib-docs/` is missing or looks out of date, run `pnpm lib-docs` first.

**Before writing any utility, maths or guard by hand, search the relevant `lib-docs` file for an existing one.** Some of these files are large (niall-utils is the biggest), so search them by name and read the matching section instead of loading the whole file. `node_modules` is not in the codebase graph, so use Read/Grep on these files.
