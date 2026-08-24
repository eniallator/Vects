# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.1] - 2026-08-24

### Fixed

- `Matrix.fromRows`/`Matrix.fromColumns` no longer require explicit `<R, C>` type arguments — dimensions
  are now inferred from the passed `Vector` arguments

## [1.2.0] - 2026-08-24

### Added

- `Matrix<R, C>` class with the same operation surface as `Vector` (arithmetic, structural,
  functional/iteration) plus linear-algebra-specific operations: `transpose`, `product` (true matrix
  product), `transform`, `trace`/`determinant`/`inverse` (square matrices up to 4x4), and rotation
  constructors (`rotation2D`, `rotation3D`, `rotationInPlane`)
- `Vector.transform(matrix)`, `Vector.outer(vector)`, and `Vector.toMatrix(orientation?)` for
  `Vector`/`Matrix` interoperability
- Arithmetic methods on both `Vector` and `Matrix` now also accept raw tuple/array representations
  directly, not just class instances (e.g. `v.add([1, 2, 3])`, `m.multiply([[1, 2], [3, 4]])`)
- `src/tensor/` module housing the dimension/tuple type machinery (`TensorArg`, `Components`,
  `MinSize`/`MaxSize`, `AddOpts`) shared by both `Vector` and `Matrix`
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running tests, publint, and attw
- Dev container configuration (`.devcontainer/`)

### Changed

- Switched package manager from Yarn to pnpm
- Switched linting from ESLint to oxlint (with `oxlint-tsgolint` for type-aware rules); formatting is now
  handled separately by Prettier via `pnpm format`/`pnpm format:check`
- `pnpm typecheck` now also checks test files (`tsconfig.test.json`), not just `src`
- 100% test coverage (statements/branches/functions/lines, per file) is now enforced via `vitest.config.js`
- Switched test environment from jsdom to happy-dom
- Bumped TypeScript to 7.x and other tooling dependencies to match niall-utils
- Standardised `package.json` fields (`exports`, `files`, `sideEffects`, `repository`, `bugs`, `keywords`)
- Release scripts converted from PowerShell to bash, matching niall-utils

### Fixed

- `pnpm typecheck` previously only checked `tsconfig.json`, which excludes `*.test.ts` — a readonly/mutable
  type mismatch in a test file was going undetected until caught by the editor's TS server

## [1.1.0] - 2026-05-16

### Added

- `clamp()` method on `Vector`

## [1.0.0] - 2026-04-10

### Added

- Initial release: `Vector<N>` class with arithmetic, geometric, functional/iteration, and guard operations
