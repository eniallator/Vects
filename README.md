# Vectyped

Lightweight, TypeScript-first vector and matrix utilities, in two flavours: `Vector` and `Matrix` classes
with a shared operation surface and full interoperability between the two, and a functional, pipeable API
that works directly on plain numeric arrays. Both offer element-wise arithmetic, linear algebra, and strict
runtime guards for safe usage.

## Overview

- **Purpose:** Provide small, well-tested `Vector`/`Matrix` abstractions with arithmetic, geometric, and
  linear-algebra operations for N-dimensional vectors and R×C matrices.
- **Key features:** Creation helpers, element-wise arithmetic, magnitude/normalization, dot/cross products,
  rotation (2D/3D), transpose/matrix-product/inverse, Vector↔Matrix interoperability, conversion to/from
  strings, and useful static presets (`RIGHT`, `LEFT`, `UP`, `DOWN`).
- **Two APIs, one implementation:** the classes delegate to the functional operations, so both behave
  identically.

## Entry points

The package has no root export. Import from one of two subpaths:

| Import                | What it gives you                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------- |
| `vectyped/classes`    | The mutable, chainable `Vector` and `Matrix` classes.                                       |
| `vectyped/functional` | The `vector` and `matrix` function namespaces, which work on plain arrays and never mutate. |

```typescript
import { Matrix, Vector } from "vectyped/classes";
import { matrix, vector } from "vectyped/functional";
```

### Migrating from 1.x

Before 2.0.0 the classes were exported from the package root. That export is gone, so change the import path
and nothing else:

```diff
- import { Matrix, Vector } from "vectyped";
+ import { Matrix, Vector } from "vectyped/classes";
```

Behaviour that changed along the way: `Vector.with` throws `OutOfBounds` for a bad index instead of the
built-in `RangeError`, a flat matrix operand whose length is neither the row nor the column count throws
`IncompatibleVector` (it used to produce `NaN`s), `Matrix.product`/`concatRows`/`concatColumns` throw
`IncompatibleMatrix` on mismatched shapes, and `Vector.transform` throws `IncompatibleMatrix` when the matrix
row count differs.

## Quick example

```typescript
import { Matrix, Vector } from "vectyped/classes";

const v = Vector.create(1, 2); // Vector<2>
v.add(3).multiply(0.5); // in-place arithmetic
const copy = v.copy(); // duplicate
const norm = v.getNorm(); // returns a normalized vector
console.log(v.toString(2)); // Vector<2>[...]

const m = Matrix.identity(2); // Matrix<2, 2>
const rotated = m.product(Matrix.rotation2D(Math.PI / 2)); // true matrix product
const transformed = v.transform(rotated); // Vector<2>, treated as a row vector
```

Arithmetic methods on both classes also accept a plain number, another `Vector`/`Matrix`, or the raw
tuple/array representation directly — `v.add([1, 2])` and `m.multiply([[1, 0], [0, 1]])` work without
constructing an intermediate instance.

## Vector API

- **Creation & presets**
  - `Vector.create(...components)` — create a vector of any size.
  - `Vector.fill(size, value)`, `Vector.zero(size)`, `Vector.one(size)`, `Vector.randomNormalised(size)` —
    convenience methods.
  - `Vector.(RIGHT|LEFT|UP|DOWN)` — common 2D unit vectors.
  - `Vector.parseString(str)` — parse a `Vector<N>[...]` formatted string.

- **Arithmetic & component-wise ops (mutating)**
  - `add(...)`, `sub(...)`, `multiply(...)`, `divide(...)`, `pow(...)`, `mod(...)`, `positiveMod(...)` —
    accept a number, another `Vector`, a `Matrix<N,1>`/`Matrix<1,N>`, or a raw tuple for component-wise
    operations.
  - `min(arg)`, `max(arg)` — component-wise min/max.

- **Interpolation & sums**
  - `lerp(t, arg)` — linear interpolation towards a number or `Vector`.
  - `sum()` — sum of all components.

- **Rounding & sign helpers (mutating)**
  - `abs()`, `floor()`, `ceil()`, `round(digits?)` — per-component numeric helpers.
  - `getSign()` — returns a new vector of component signs.

- **Component min/max**
  - `getMin()`, `getMax()` — scalar min/max across components.

- **Geometry & metrics**
  - `getSquaredMagnitude()`, `getMagnitude()` — squared and Euclidean magnitude.
  - `getNorm()`, `normalise()` — return a normalised vector or normalise in-place.
  - `setMagnitude(magnitude)` — scale vector to a specific magnitude.
  - `dot(arg)` — dot product with a number or `Vector`.
  - `sqrDistTo(arg)`, `distTo(arg)` — squared distance and Euclidean distance to another vector/number.

- **2D-specific operations**
  - `getAngle()` — returns angle in radians for 2D vectors.
  - `setAngle(angle)` — set vector angle (keeps magnitude).
  - `rotate(pivot, angle)` — rotate this 2D vector about `pivot` by `angle`.

- **3D-specific operations**
  - `crossProduct(other)` — cross product for 3D vectors.

- **Matrix interoperability**
  - `transform(matrix)` — transform this vector by a `Matrix<N, O>`, treated as a row vector (`v * M`).
  - `outer(other)` — outer product with another `Vector`, returning a `Matrix<N, M>`.
  - `toMatrix(orientation?)` — convert to a single-row (default) or single-column `Matrix`.

- **Copying & mutation helpers**
  - `copy()` — duplicate this vector.
  - `setHead(...components | [vector])` — overwrite all components from an array or another `Vector` (size
    must match).
  - `with(index, value)` — return a new vector with the value at `index` replaced.
  - `concat(other)` — concatenate components with another `Vector`.

- **Accessors & indexing**
  - `size()` — number of components.
  - `x(), y(), z(), w()` — positional accessors (throw if the vector is too small).
  - `valueOf(i)` — indexed access with bounds guard.
  - `toArray()` — return components as an array.
  - `toString(digits?)` — formatted `Vector<N>[...]` string.

- **Functional & iteration**
  - `forEach(fn)`, `map(fn)`, `reduce(fn, initial?)` — array-style helpers; `map` returns a new `Vector`.
  - `every(fn)`, `some(fn)`, `includes(value)` — predicates and membership.
  - `Symbol.iterator`, `Symbol.isConcatSpreadable`, and `Symbol.toStringTag` — native iteration and concat
    behaviour.

- **Guards, comparisons & bounds**
  - `isSize(size)` — runtime size guard.
  - `equals(other | components...)` — deep equality by size and component values.
  - `inBounds(dimensions, positions = 0)` — inclusive start / exclusive end bounds check.

## Matrix API

`Matrix<R, C>` mirrors `Vector`'s operations wherever a matrix analogue applies, plus linear algebra. A
`MatrixArg<R,C>` operand can be a number, another `Matrix`, a `Vector<C>`/`Vector<R>` (broadcast across rows
or columns respectively), or a raw tuple.

- **Creation**
  - `Matrix.create(...rows)` — create a matrix from row arrays.
  - `Matrix.fill(rows, cols, value)`, `Matrix.zero(rows, cols)`, `Matrix.one(rows, cols)`,
    `Matrix.randomNormalised(rows, cols)` — convenience methods (`randomNormalised` returns a
    Frobenius-unit matrix).
  - `Matrix.identity(size)` — square identity matrix.
  - `Matrix.parseString(str)` — parse a `Matrix<R,C>[[...],[...]]` formatted string.
  - `Matrix.fromRows(...vectors)`, `Matrix.fromColumns(...vectors)` — build from `Vector`s.
  - `Matrix.fromVector(vector, orientation?)` — build a single-row or single-column matrix from a `Vector`.

- **Rotation constructors**
  - `Matrix.rotation2D(angle)` — 2D rotation matrix.
  - `Matrix.rotation3D(axis, angle)` — 3D rotation about an arbitrary axis, via Rodrigues' formula.
  - `Matrix.rotationInPlane(size, axis1, axis2, angle)` — general N-dimensional rotation within the plane
    spanned by two axes.

- **Arithmetic & component-wise ops (mutating)**
  - `add(...)`, `sub(...)`, `multiply(...)`, `divide(...)`, `pow(...)`, `mod(...)`, `positiveMod(...)` —
    cell-wise operations, mirroring `Vector`.
  - `min(arg)`, `max(arg)`, `clamp(min, max)` — cell-wise min/max/clamp.

- **Interpolation, sums, rounding & sign**
  - `lerp(t, arg)`, `sum()`, `abs()`, `floor()`, `ceil()`, `round(digits?)`, `getMin()`, `getMax()`,
    `getSign()` — same semantics as `Vector`, applied cell-wise across the whole matrix.

- **Structural**
  - `copy()` — duplicate this matrix.
  - `rowSize()`, `columnSize()` — dimensions.
  - `row(i)`, `column(i)` — get a row/column as a `Vector`.
  - `setRow(i, row)`, `setColumn(i, col)` — overwrite a row/column with a `Vector` or broadcast number.
  - `valueOf(row, col)` — indexed access with bounds guard.
  - `with(row, col, value)` — return a new matrix with the cell replaced.
  - `toArray()` — return cells as a 2D array.
  - `toString(digits?)` — formatted `Matrix<R,C>[[...],[...]]` string.

- **Functional & iteration**
  - `forEach(fn)`, `map(fn)`, `reduce(fn, initial?)` — array-style helpers over `(value, row, col, matrix)`.
  - `every(fn)`, `some(fn)`, `includes(value)` — predicates and membership.
  - `concatRows(other)`, `concatColumns(other)` — concatenate two matrices along an axis.
  - `Symbol.iterator` (yields each row as a `Vector`) and `Symbol.toStringTag`.

- **Guards & comparisons**
  - `isSize(rows, cols)` — runtime shape guard.
  - `equals(other | rows...)` — deep equality by shape and cell values.
  - `isSquare()` — whether row and column counts match.

- **Linear algebra**
  - `transpose()` — transpose this matrix.
  - `product(other)` — true matrix product (as opposed to `multiply`, which is cell-wise).
  - `transform(vector)` — transform a `Vector<C>` by this matrix (`M * v`).
  - `trace()`, `determinant()`, `inverse()` — square matrices up to 4×4 only; `inverse()` throws on a
    singular matrix.

## Interoperability

`Vector` and `Matrix` interoperate directly, without manual conversion:

```typescript
import { Matrix, Vector } from "vectyped/classes";

const v = Vector.create(1, 2, 3);
const m = Matrix.identity(3);

v.transform(m); // Vector<3> — v treated as a row vector, v * M
m.transform(v); // Vector<3> — M * v

v.outer(Vector.create(4, 5)); // Matrix<3, 2> outer product
v.toMatrix("column"); // Matrix<3, 1>
Matrix.fromVector(v, "row"); // Matrix<1, 3>

m.add(v); // Vector<C>/Vector<R> broadcasts across rows/columns
v.add([1, 1, 1]); // raw tuples work as arguments too
```

## Functional API

`vectyped/functional` exports two namespaces, `vector` and `matrix`, of plain functions. There is nothing to
construct: any numeric array is a vector, and a list of numeric arrays is a matrix.

```typescript
import { pipe } from "niall-utils/functional";
import { matrix, vector } from "vectyped/functional";

vector.add([1, 2, 3], 10); // [11, 12, 13]
vector.add([1, 2, 3], [10, 20, 30]); // [11, 22, 33]

matrix.product(
  [
    [1, 2],
    [3, 4],
  ],
  [
    [5, 6],
    [7, 8],
  ]
); // [[19, 22], [43, 50]]
```

### Principles

- **Any numeric array is a vector.** Plain arrays, readonly arrays and tuples, and every non-BigInt typed
  array (`Int8Array` through `Float64Array`) are accepted.
- **Nothing is mutated.** Every function returns a new array and leaves its inputs alone.
- **The result keeps the input's kind.** A `Float32Array` in gives a `Float32Array` out, with that type's own
  number rules (so a `Uint8Array` wraps and a `Uint8ClampedArray` clamps). In a matrix every row keeps its own
  kind, even when the rows differ.
- **Tuple sizes are kept in the types.** `vector.sub([5, 7], 1)` is `[number, number]`, no `as const`
  needed. Where the result size is computed (`concat`, `transform`, `outer`, `transpose`, `product`,
  `identity`, ...) the type is computed too. Sizes the compiler cannot see fall back to plain `number[]`.
- **Mismatched sizes are caught twice.** When both sizes are known, `vector.add([1, 2], [1, 2, 3])` is a type
  error, and every function also checks at runtime, throwing `IncompatibleVector`, `IncompatibleMatrix`,
  `IncompatibleOperation`, `OutOfBounds` or `SingularMatrix` (identified by their `name`).

### Pipeable

Every function that takes an operand works in two styles. Pass everything and you get the result; pass only
the operands and you get a function waiting for the array, which is what makes chains read top to bottom
with [niall-utils](https://github.com/eniallator/niall-utils)' `pipe`:

```typescript
const addTen = vector.add(10);
addTen([1, 2]); // [11, 12]

const result = pipe(
  new Float64Array([3, 4]),
  vector.add([1, 1]), // [4, 5]
  vector.multiply(2), // [8, 10]
  vector.clamp(0, 9), // [8, 9]
  vector.lerp(0.5, [0, 0]) // [4, 4.5]
); // Float64Array [4, 4.5]

pipe([3, 4], vector.getMagnitude); // 5
```

Functions with an optional argument (`round(digits?)`) must be called inside `pipe`: write `vector.round()`
or `vector.round(1)`, not a bare `vector.round`.

### Operands

The operand of an element-wise operation can be a single number, used for every component, or an array with
one number per component. Matrix operations also accept a flat array: it is broadcast along the rows when its
length is the column count, or down the columns when it is the row count (along the rows if the matrix is
square). Anything else throws.

```typescript
const grid = [
  [1, 2, 3],
  [4, 5, 6],
];
matrix.sub(grid, [1, 2, 3]); // [[0, 0, 0], [3, 3, 3]]
matrix.sub(grid, [1, 2]); // [[0, 1, 2], [2, 3, 4]]
```

### `vector`

- **Element-wise** (number or array operand): `add`, `sub`, `multiply`, `divide`, `pow`, `mod`,
  `positiveMod`, `min`, `max`, `clamp(min, max)`, `lerp(t, operand)`.
- **Per component:** `abs`, `floor`, `ceil`, `getSign`, `round(digits?)`.
- **Reductions:** `sum`, `dot`, `getMin`, `getMax`, `getSquaredMagnitude`, `getMagnitude`, `sqrDistTo`,
  `distTo`.
- **Magnitude:** `normalise` (a zero vector becomes `NaN`s) and `setMagnitude`.
- **2D:** `getAngle`, `setAngle`, `rotate(pivot, angle)`. **3D:** `crossProduct`.
- **Structure:** `with(index, value)`, `concat`, `equals`, `inBounds(dimensions, positions)`. Unlike the class
  method, `positions` is required: pass `0` for bounds starting at the origin.
- **Matrix interoperability:** `transform(matrix)` (row vector times matrix, `v * M`) and `outer(other)`.

### `matrix`

- **Element-wise:** the same list as `vector`, applied to every cell: `add`, `sub`, `multiply` (cell-wise,
  see `product`), `divide`, `pow`, `mod`, `positiveMod`, `min`, `max`, `clamp`, `lerp`, and `abs`, `floor`,
  `ceil`, `getSign`, `round`.
- **Reductions:** `sum`, `getMin`, `getMax`.
- **Shape:** `rowSize`, `columnSize`, `isSquare`.
- **Structure:** `row`, `column`, `setRow`, `setColumn`, `valueAt`, `with`, `concatRows`, `concatColumns`,
  `equals`.
- **Linear algebra:** `transpose`, `product` (the true matrix product), `transform(vector)` (matrix times
  column vector, `M * v`), and `trace`, `determinant`, `inverse` for square matrices up to 4×4 (`inverse`
  throws `SingularMatrix` when there is none).
- **Constructors:** `fill`, `zero`, `one`, `identity`, `randomNormalised` (Frobenius norm 1), `fromVector`,
  `rotation2D`, `rotation3D` and `rotationInPlane`.

### Types

`vectyped/functional` also exports the guards `isNumericArray` and `isNumericMatrix`, and the types
`NumericArray`, `NumericMatrix`, `NumericArg`, `MatrixArg`, `SameShape`, `SameMatrixShape`, `ElementwiseOp`,
`MatrixElementwiseOp` and `MeasureOp`, for writing your own operations on top of the same shapes.

See [examples/functional.ts](examples/functional.ts) for a runnable tour.
