# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.1] - 2026-12-13

### Fixed

- The functional operations keep a tagged array's type. Anything added to an array type, such as a
  niall-utils `Tagged` brand, is now kept in the result (`SameShape` and `SameMatrixShape`, and so every
  operation that returns the kind of array it was given), where before it was dropped

## [2.0.0] - 2026-12-13

### Added

- `vectyped/functional`: a functional, pipeable API over plain numeric arrays, exported as the `vector` and
  `matrix` namespaces. Any numeric array is a vector (plain arrays, readonly arrays, tuples and every
  non-BigInt typed array), a list of numeric arrays is a matrix, nothing is mutated, and a result keeps the
  kind of array it was given (each row keeps its own kind in a matrix). Every operation takes its operands
  data-first or data-last, so it works inside niall-utils' `pipe`
- `vector` operations: `add`, `sub`, `multiply`, `divide`, `pow`, `mod`, `positiveMod`, `min`, `max`,
  `clamp`, `lerp`, `sum`, `dot`, `getSquaredMagnitude`, `getMagnitude`, `normalise`, `setMagnitude`,
  `sqrDistTo`, `distTo`, `abs`, `floor`, `ceil`, `getSign`, `getMin`, `getMax`, `round`, `getAngle`,
  `setAngle`, `rotate`, `crossProduct`, `with`, `concat`, `equals`, `inBounds`, `transform` and `outer`
- `matrix` operations: the element-wise operations above applied cell-wise, plus `sum`, `getMin`, `getMax`,
  `rowSize`, `columnSize`, `isSquare`, `row`, `column`, `setRow`, `setColumn`, `valueAt`, `with`,
  `concatRows`, `concatColumns`, `equals`, `transpose`, `product`, `transform`, `trace`, `determinant` and
  `inverse` (square matrices up to 4x4), and the constructors `fill`, `zero`, `one`, `identity`,
  `randomNormalised`, `fromVector`, `rotation2D`, `rotation3D` and `rotationInPlane`
- Result sizes are tracked in the types: array and matrix literals are inferred as tuples without
  `as const`, computed sizes (`concat`, `transform`, `outer`, `transpose`, `product`, `identity`, ...) are
  computed in the type, and operations reject operands of a size the compiler can see does not fit
- `isNumericArray` and `isNumericMatrix` guards, and the `NumericArray`, `NumericMatrix`, `NumericArg`,
  `MatrixArg`, `SameShape`, `SameMatrixShape`, `ElementwiseOp`, `MatrixElementwiseOp` and `MeasureOp` types

### Changed

- **Breaking:** the package no longer has a root export. The classes moved to `vectyped/classes`, so
  `import { Vector } from "vectyped"` becomes `import { Vector } from "vectyped/classes"`
- `Vector` and `Matrix` now delegate to the functional operations, so the two APIs behave identically. This
  changes a few error cases:
  - `Vector.with` with a bad index throws `OutOfBounds` instead of the built-in `RangeError`
  - A flat matrix operand whose length is neither the row nor the column count throws `IncompatibleVector`
    (it used to produce `NaN`s)
  - `Matrix.product`, `Matrix.concatRows` and `Matrix.concatColumns` throw `IncompatibleMatrix` on
    mismatched shapes
  - `Vector.transform` throws `IncompatibleMatrix` when the matrix row count differs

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
