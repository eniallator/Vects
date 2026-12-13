import { isNumber } from "deep-guards";
import { raise } from "niall-utils/core";
import { zip } from "niall-utils/data";
import { pipeable } from "niall-utils/functional";
import {
  clamp as clampNumber,
  positiveMod as positiveModNumber,
} from "niall-utils/math";

import { incompatibleMatrix, singularMatrix } from "../classes/Matrix/error.ts";
import type { AnyRows, MatrixComponents } from "../classes/Matrix/types.ts";
import { outOfBounds } from "../classes/tensor/error.ts";
import type {
  AnyComponents,
  Components,
  MaxSize,
} from "../classes/tensor/types.ts";
import {
  componentAccessor,
  mapNumeric,
  reduceNumeric,
  type KnownSize,
  type NumericArg,
  type NumericArgOf,
  type NumericArray,
  type NumericOfSize,
  type SameShape,
} from "./numericArray.ts";
import {
  columnSize,
  isNumericMatrix,
  mapMatrix,
  matrixAccessor,
  reduceMatrix,
  type MatrixArg,
  type MatrixArgOf,
  type MatrixDataFor,
  type MatrixWithColumns,
  type MatrixWithRows,
  type NumericMatrix,
  type SameMatrixShape,
} from "./numericMatrix.ts";
import { matrixElementwise } from "./ops.ts";
import * as vector from "./vector.ts";

export { columnSize, rowSize } from "./numericMatrix.ts";

// Like the vector operations, every operation returns a new matrix and never mutates its inputs. Each
// row of the result is the same kind of numeric array as the matching row of the input.

/** Adds the operand to each cell. */
export const add = matrixElementwise((cell, arg) => cell + arg);

/** Subtracts the operand from each cell. */
export const sub = matrixElementwise((cell, arg) => cell - arg);

/** Multiplies each cell by the operand (cell-wise, see `product` for the matrix product). */
export const multiply = matrixElementwise((cell, arg) => cell * arg);

/** Divides each cell by the operand. */
export const divide = matrixElementwise((cell, arg) => cell / arg);

/** Raises each cell to the power of the operand. */
export const pow = matrixElementwise((cell, arg) => cell ** arg);

/** Signed modulus: the result takes the sign of the cell. */
export const mod = matrixElementwise((cell, arg) => cell % arg);

/** Positive modulus: the result is never negative for a positive operand. */
export const positiveMod = matrixElementwise(positiveModNumber);

/** The smaller of each cell and the operand. */
export const min = matrixElementwise(Math.min);

/** The larger of each cell and the operand. */
export const max = matrixElementwise(Math.max);

/** A pipeable cell-wise clamp: `clamp(matrix, min, max)` or `clamp(min, max)(matrix)`. */
export interface ClampOp {
  <const M extends NumericMatrix>(
    data: M,
    min: MatrixArgOf<NoInfer<M>["length"], NoInfer<M>[number]["length"]>,
    max: MatrixArgOf<NoInfer<M>["length"], NoInfer<M>[number]["length"]>
  ): SameMatrixShape<M>;
  <const B extends MatrixArg, const C extends MatrixArg>(
    min: B,
    max: C
  ): <const M extends MatrixDataFor<B> & MatrixDataFor<C>>(
    data: M
  ) => SameMatrixShape<M>;
}

/** Clamps each cell between `min` and `max`, each of which takes any operand. */
export const clamp = pipeable<ClampOp>(
  (data: NumericMatrix, min: MatrixArg, max: MatrixArg) => {
    const minAt = matrixAccessor(data, min);
    const maxAt = matrixAccessor(data, max);
    return mapMatrix(data, (cell, row, column) =>
      clampNumber(cell, minAt(row, column), maxAt(row, column))
    );
  }
);

/** A pipeable interpolation: `lerp(matrix, t, arg)` or `lerp(t, arg)(matrix)`. */
export interface LerpOp {
  <const M extends NumericMatrix>(
    data: M,
    t: number,
    arg: MatrixArgOf<NoInfer<M>["length"], NoInfer<M>[number]["length"]>
  ): SameMatrixShape<M>;
  <const B extends MatrixArg>(
    t: number,
    arg: B
  ): <const M extends MatrixDataFor<B>>(data: M) => SameMatrixShape<M>;
}

/**
 * Linear interpolation from each cell towards the operand.
 * @param t `0` keeps the input, `1` is the operand
 */
export const lerp = pipeable<LerpOp>(
  (data: NumericMatrix, t: number, arg: MatrixArg) => {
    const argAt = matrixAccessor(data, arg);
    return mapMatrix(
      data,
      (cell, row, column) => cell - (cell - argAt(row, column)) * t
    );
  }
);

/** Sum of all cells (`0` for an empty matrix). */
export const sum = (data: NumericMatrix): number =>
  reduceMatrix(data, (total, cell) => total + cell, 0);

/** Absolute value of each cell. */
export const abs = <const M extends NumericMatrix>(
  data: M
): SameMatrixShape<M> => mapMatrix(data, Math.abs);

/** Each cell rounded down. */
export const floor = <const M extends NumericMatrix>(
  data: M
): SameMatrixShape<M> => mapMatrix(data, Math.floor);

/** Each cell rounded up. */
export const ceil = <const M extends NumericMatrix>(
  data: M
): SameMatrixShape<M> => mapMatrix(data, Math.ceil);

/** The sign of each cell: `-1`, `0` or `1`. */
export const getSign = <const M extends NumericMatrix>(
  data: M
): SameMatrixShape<M> => mapMatrix(data, Math.sign);

/** A pipeable `round`: `round(matrix, digits?)` or `round(digits?)(matrix)`. */
export interface RoundOp {
  <const M extends NumericMatrix>(data: M, digits?: number): SameMatrixShape<M>;
  (
    digits?: number
  ): <const M extends NumericMatrix>(data: M) => SameMatrixShape<M>;
}

/**
 * Rounds each cell to `digits` decimal places (`0` by default). `digits` is optional, so argument count
 * cannot tell the call styles apart: a call is data-first exactly when its first argument is a matrix.
 * In `pipe`, call it (`round()`) rather than passing it bare.
 */
export const round = pipeable<RoundOp>(
  (data: NumericMatrix, digits = 0) => {
    const base = 10 ** digits;
    return mapMatrix(data, cell => Math.round(cell * base) / base);
  },
  args => isNumericMatrix(args[0])
);

/** The smallest cell (`Infinity` for an empty matrix). */
export const getMin = (data: NumericMatrix): number =>
  Math.min(...data.map(row => Math.min(...row)));

/** The largest cell (`-Infinity` for an empty matrix). */
export const getMax = (data: NumericMatrix): number =>
  Math.max(...data.map(row => Math.max(...row)));

/** Whether the matrix has as many rows as columns. */
export const isSquare = (data: NumericMatrix): boolean =>
  data.length === columnSize(data);

const rowAt = (data: NumericMatrix, index: number): NumericArray =>
  data[index] ?? raise(outOfBounds(index, data.length));

const assertColumn = (data: NumericMatrix, index: number) => {
  if (!Number.isInteger(index) || index < 0 || index >= columnSize(data)) {
    throw outOfBounds(index, columnSize(data));
  }
};

/** A pipeable `row`: `row(matrix, index)` or `row(index)(matrix)`. */
export interface RowOp {
  <const M extends NumericMatrix>(data: M, index: number): SameShape<M[number]>;
  (
    index: number
  ): <const M extends NumericMatrix>(data: M) => SameShape<M[number]>;
}

/** A copy of one row, as the same kind of array the row is. */
export const row = pipeable<RowOp>((data: NumericMatrix, index: number) =>
  mapNumeric(rowAt(data, index), value => value)
);

/** A pipeable `column`: `column(matrix, index)` or `column(index)(matrix)`. */
export interface ColumnOp {
  <const M extends NumericMatrix>(
    data: M,
    index: number
  ): Components<KnownSize<M["length"]>>;
  (
    index: number
  ): <const M extends NumericMatrix>(
    data: M
  ) => Components<KnownSize<M["length"]>>;
}

/** One column as a plain array. */
export const column = pipeable<ColumnOp>(
  (data: NumericMatrix, index: number) => {
    assertColumn(data, index);
    return data.map(cells => cells[index] as number) as AnyComponents;
  }
);

/** A pipeable `setRow`: `setRow(matrix, index, row)` or `setRow(index, row)(matrix)`. */
export interface SetRowOp {
  <const M extends NumericMatrix>(
    data: M,
    index: number,
    row: NumericArgOf<NoInfer<M>[number]["length"]>
  ): SameMatrixShape<M>;
  <const B extends NumericArg>(
    index: number,
    row: B
  ): <const M extends NumericMatrix>(
    data: M &
      (B extends NumericArray ? MatrixWithColumns<B["length"]> : unknown)
  ) => SameMatrixShape<M>;
}

/** Replaces one row with the given row, or fills it with a number. */
export const setRow = pipeable<SetRowOp>(
  (data: NumericMatrix, index: number, newRow: NumericArg) => {
    const target = rowAt(data, index);
    if (!isNumber(newRow) && newRow.length !== target.length) {
      throw incompatibleMatrix(data.length, newRow.length);
    }
    const newAt = componentAccessor(target.length, newRow);
    return mapMatrix(data, (cell, r, c) => (r === index ? newAt(c) : cell));
  }
);

/** A pipeable `setColumn`: `setColumn(matrix, index, column)` or `setColumn(index, column)(matrix)`. */
export interface SetColumnOp {
  <const M extends NumericMatrix>(
    data: M,
    index: number,
    column: NumericArgOf<NoInfer<M>["length"]>
  ): SameMatrixShape<M>;
  <const B extends NumericArg>(
    index: number,
    column: B
  ): <const M extends NumericMatrix>(
    data: M & (B extends NumericArray ? MatrixWithRows<B["length"]> : unknown)
  ) => SameMatrixShape<M>;
}

/** Replaces one column with the given column, or fills it with a number. */
export const setColumn = pipeable<SetColumnOp>(
  (data: NumericMatrix, index: number, newColumn: NumericArg) => {
    assertColumn(data, index);
    if (!isNumber(newColumn) && newColumn.length !== data.length) {
      throw incompatibleMatrix(newColumn.length, columnSize(data));
    }
    const newAt = componentAccessor(data.length, newColumn);
    return mapMatrix(data, (cell, r, c) => (c === index ? newAt(r) : cell));
  }
);

/** A pipeable `valueAt`: `valueAt(matrix, row, column)` or `valueAt(row, column)(matrix)`. */
export interface ValueAtOp {
  (data: NumericMatrix, row: number, column: number): number;
  (row: number, column: number): (data: NumericMatrix) => number;
}

/** The cell at a row and column. */
export const valueAt = pipeable<ValueAtOp>(
  (data: NumericMatrix, r: number, c: number) => {
    const cells = rowAt(data, r);
    return cells[c] ?? raise(outOfBounds(c, cells.length));
  }
);

/** A pipeable `with`: `with(matrix, row, column, value)` or `with(row, column, value)(matrix)`. */
export interface WithOp {
  <const M extends NumericMatrix>(
    data: M,
    row: number,
    column: number,
    value: number
  ): SameMatrixShape<M>;
  (
    row: number,
    column: number,
    value: number
  ): <const M extends NumericMatrix>(data: M) => SameMatrixShape<M>;
}

/** A copy with the cell at a row and column replaced. */
const withValue = pipeable<WithOp>(
  (data: NumericMatrix, r: number, c: number, value: number) => {
    rowAt(data, r);
    assertColumn(data, c);
    return mapMatrix(data, (cell, row, column) =>
      row === r && column === c ? value : cell
    );
  }
);
export { withValue as with };

/** A pipeable `concatRows`: `concatRows(matrix, other)` or `concatRows(other)(matrix)`. */
export interface ConcatRowsOp {
  <const A extends NumericMatrix, const B extends NumericMatrix>(
    data: A,
    other: B & MatrixWithColumns<NoInfer<A>[number]["length"]>
  ): [...SameMatrixShape<A>, ...SameMatrixShape<B>];
  <const B extends NumericMatrix>(
    other: B
  ): <const A extends NumericMatrix>(
    data: A & MatrixWithColumns<B[number]["length"]>
  ) => [...SameMatrixShape<A>, ...SameMatrixShape<B>];
}

/** The rows of the matrix followed by the rows of the other, which needs the same column count. */
export const concatRows = pipeable<ConcatRowsOp>(
  (data: NumericMatrix, other: NumericMatrix) => {
    if (columnSize(other) !== columnSize(data)) {
      throw incompatibleMatrix(other.length, columnSize(other));
    }
    return [
      ...mapMatrix(data, cell => cell),
      ...mapMatrix(other, cell => cell),
    ];
  }
);

/** The result type of `concatColumns`: each row of `A` with the matching row of `B` appended. */
export type ConcatColumnsShape<
  A extends NumericMatrix,
  B extends NumericMatrix,
> = {
  -readonly [K in keyof A]: A[K] extends NumericArray
    ? vector.ConcatShape<A[K], B[number]>
    : never;
};

/** A pipeable `concatColumns`: `concatColumns(matrix, other)` or `concatColumns(other)(matrix)`. */
export interface ConcatColumnsOp {
  <const A extends NumericMatrix, const B extends NumericMatrix>(
    data: A,
    other: B & MatrixWithRows<NoInfer<A>["length"]>
  ): ConcatColumnsShape<A, B>;
  <const B extends NumericMatrix>(
    other: B
  ): <const A extends NumericMatrix>(
    data: A & MatrixWithRows<B["length"]>
  ) => ConcatColumnsShape<A, B>;
}

/** Each row of the matrix with the matching row of the other appended, which needs the same row count. */
export const concatColumns = pipeable<ConcatColumnsOp>(
  (data: NumericMatrix, other: NumericMatrix) => {
    if (other.length !== data.length) {
      throw incompatibleMatrix(other.length, columnSize(other));
    }
    return zip(data, other).map(([cells, extra]) =>
      vector.concat(cells, extra)
    );
  }
);

/** A pipeable `equals`: `equals(matrix, other)` or `equals(other)(matrix)`. */
export interface EqualsOp {
  (data: NumericMatrix, other: NumericMatrix): boolean;
  (other: NumericMatrix): (data: NumericMatrix) => boolean;
}

/** Whether both matrices have the same shape and cells, whatever kind of array each row is. */
export const equals = pipeable<EqualsOp>(
  (data: NumericMatrix, other: NumericMatrix) =>
    data.length === other.length &&
    zip(data, other).every(([cells, otherCells]) =>
      vector.equals(cells, otherCells)
    )
);

/** The matrix flipped over its diagonal, as plain arrays. */
export const transpose = <const M extends NumericMatrix>(
  data: M
): MatrixComponents<KnownSize<M[number]["length"]>, KnownSize<M["length"]>> =>
  Array.from({ length: columnSize(data) }, (_, c) =>
    data.map(cells => cells[c] as number)
  ) as MatrixComponents<KnownSize<M[number]["length"]>, KnownSize<M["length"]>>;

/** A pipeable `product`: `product(matrix, other)` or `product(other)(matrix)`. */
export interface ProductOp {
  <const A extends NumericMatrix, const B extends NumericMatrix>(
    data: A,
    other: B & MatrixWithRows<NoInfer<A>[number]["length"]>
  ): MatrixComponents<KnownSize<A["length"]>, KnownSize<B[number]["length"]>>;
  <const B extends NumericMatrix>(
    other: B
  ): <const A extends NumericMatrix>(
    data: A & MatrixWithColumns<B["length"]>
  ) => MatrixComponents<KnownSize<A["length"]>, KnownSize<B[number]["length"]>>;
}

/** The true matrix product, which needs as many rows in the other matrix as columns in this one. */
export const product = pipeable<ProductOp>(
  (data: NumericMatrix, other: NumericMatrix) => {
    if (columnSize(data) !== other.length) {
      throw incompatibleMatrix(other.length, columnSize(other));
    }
    return data.map(cells =>
      Array.from({ length: columnSize(other) }, (_, c) =>
        reduceNumeric(
          cells,
          (total, cell, k) =>
            total + cell * ((other[k] as NumericArray)[c] as number),
          0
        )
      )
    ) as AnyRows<undefined>;
  }
);

/** A pipeable `transform`: `transform(matrix, vector)` or `transform(vector)(matrix)`. */
export interface TransformOp {
  <const M extends NumericMatrix>(
    data: M,
    vector: NumericOfSize<NoInfer<M>[number]["length"]>
  ): Components<KnownSize<M["length"]>>;
  <const V extends NumericArray>(
    vector: V
  ): <const M extends NumericMatrix>(
    data: M & MatrixWithColumns<V["length"]>
  ) => Components<KnownSize<M["length"]>>;
}

/** Transforms a column vector by the matrix (M * v). See `vector.transform` for v * M. */
export const transform = pipeable<TransformOp>(
  (data: NumericMatrix, operand: NumericArray) =>
    data.map(cells => vector.dot(cells, operand)) as AnyComponents
);

/** The largest size of square matrix that `trace`, `determinant` and `inverse` accept. */
export const SQUARE_OP_CAP = 4;

/** The size `M` has if it is square, and `never` if it is not. */
type SquareSize<M extends NumericMatrix> =
  M["length"] extends M[number]["length"]
    ? M[number]["length"] extends M["length"]
      ? M["length"]
      : never
    : never;

/**
 * The functional counterpart of the class API's `CapSquareOp`: a matrix of known size has to be square and
 * no larger than `SQUARE_OP_CAP`, otherwise nothing is accepted. A size that is not known allows any.
 */
export type CappedSquare<M extends NumericMatrix> = undefined extends
  KnownSize<M["length"]> | KnownSize<M[number]["length"]>
  ? NumericMatrix
  : [MaxSize<typeof SQUARE_OP_CAP, SquareSize<M>>] extends [never]
    ? never
    : NumericMatrix;

const assertSquareWithinCap = (data: NumericMatrix) => {
  if (!isSquare(data) || data.length > SQUARE_OP_CAP) {
    throw incompatibleMatrix(data.length, columnSize(data));
  }
};

const determinantOf = (cells: readonly (readonly number[])[]): number => {
  const [first = [], second = []] = cells;
  if (cells.length === 0) return 1;
  if (cells.length === 1) return first[0] as number;
  if (cells.length === 2) {
    return (
      (first[0] as number) * (second[1] as number) -
      (first[1] as number) * (second[0] as number)
    );
  }
  return first.reduce((total, value, column) => {
    const minor = cells
      .slice(1)
      .map(cellsRow => cellsRow.filter((_, c) => c !== column));
    return total + (column % 2 === 0 ? 1 : -1) * value * determinantOf(minor);
  }, 0);
};

const toCells = (data: NumericMatrix): number[][] =>
  data.map(cells => Array.from(cells));

/** Sum of the diagonal cells. Square matrices up to 4x4 only. */
export const trace = <const M extends NumericMatrix>(
  data: M & CappedSquare<NoInfer<M>>
): number => {
  assertSquareWithinCap(data);
  return data.reduce((total, cells, i) => total + (cells[i] as number), 0);
};

/** The determinant, by cofactor expansion. Square matrices up to 4x4 only. */
export const determinant = <const M extends NumericMatrix>(
  data: M & CappedSquare<NoInfer<M>>
): number => {
  assertSquareWithinCap(data);
  return determinantOf(toCells(data));
};

/**
 * The inverse, by the classical adjoint method. Square matrices up to 4x4 only, and a singular matrix
 * throws `SingularMatrix`.
 */
export const inverse = <const M extends NumericMatrix>(
  data: M & CappedSquare<NoInfer<M>>
): MatrixComponents<KnownSize<M["length"]>, KnownSize<M["length"]>> => {
  assertSquareWithinCap(data);
  const cells = toCells(data);
  const det = determinantOf(cells);
  if (det === 0) throw singularMatrix();

  const cofactor = (r: number, c: number) => {
    const minor = cells
      .filter((_, i) => i !== r)
      .map(cellsRow => cellsRow.filter((_, j) => j !== c));
    return ((r + c) % 2 === 0 ? 1 : -1) * determinantOf(minor);
  };
  return cells.map((_, r) =>
    cells.map((_, c) => cofactor(c, r) / det)
  ) as MatrixComponents<KnownSize<M["length"]>, KnownSize<M["length"]>>;
};

/** A matrix of the given size with every cell set to `value`. */
export const fill = <R extends number, C extends number>(
  rows: R,
  columns: C,
  value: number
): MatrixComponents<KnownSize<R>, KnownSize<C>> =>
  Array.from({ length: rows }, () =>
    Array.from({ length: columns }, () => value)
  ) as MatrixComponents<KnownSize<R>, KnownSize<C>>;

/** A matrix of the given size of zeros. */
export const zero = <R extends number, C extends number>(
  rows: R,
  columns: C
): MatrixComponents<KnownSize<R>, KnownSize<C>> => fill(rows, columns, 0);

/** A matrix of the given size of ones. */
export const one = <R extends number, C extends number>(
  rows: R,
  columns: C
): MatrixComponents<KnownSize<R>, KnownSize<C>> => fill(rows, columns, 1);

/** The square identity matrix of the given size. */
export const identity = <N extends number>(
  size: N
): MatrixComponents<KnownSize<N>, KnownSize<N>> =>
  Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => (r === c ? 1 : 0))
  ) as MatrixComponents<KnownSize<N>, KnownSize<N>>;

/** A random matrix with a Frobenius norm of 1. */
export const randomNormalised = <R extends number, C extends number>(
  rows: R,
  columns: C
): MatrixComponents<KnownSize<R>, KnownSize<C>> => {
  const raw = Array.from({ length: rows }, () =>
    Array.from({ length: columns }, () => Math.random() - 0.5)
  );
  const norm = Math.hypot(...raw.flat());
  return raw.map(cells => cells.map(cell => cell / norm)) as MatrixComponents<
    KnownSize<R>,
    KnownSize<C>
  >;
};

/** A single-row (default) or single-column matrix from a vector. */
export function fromVector<const A extends NumericArray>(
  data: A,
  orientation?: "row"
): MatrixComponents<1, KnownSize<A["length"]>>;
export function fromVector<const A extends NumericArray>(
  data: A,
  orientation: "column"
): MatrixComponents<KnownSize<A["length"]>, 1>;
export function fromVector(
  data: NumericArray,
  orientation: "row" | "column" = "row"
): number[][] {
  return orientation === "row"
    ? [Array.from(data)]
    : Array.from(data, cell => [cell]);
}

/** A rotation matrix that rotates within the plane spanned by two axes. */
export const rotationInPlane = <N extends number>(
  size: N,
  axis1: number,
  axis2: number,
  angle: number
): MatrixComponents<KnownSize<N>, KnownSize<N>> => {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => {
      if (r === axis1 && c === axis1) return cos;
      if (r === axis1 && c === axis2) return -sin;
      if (r === axis2 && c === axis1) return sin;
      if (r === axis2 && c === axis2) return cos;
      return r === c ? 1 : 0;
    })
  ) as MatrixComponents<KnownSize<N>, KnownSize<N>>;
};

/** A 2D rotation matrix. */
export const rotation2D = (angle: number): MatrixComponents<2, 2> => {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return [
    [cos, -sin],
    [sin, cos],
  ];
};

/** A 3D rotation matrix about an arbitrary axis, using Rodrigues' formula. */
export const rotation3D = (
  axis: NumericArg,
  angle: number
): MatrixComponents<3, 3> => {
  const axisAt = componentAccessor(3, axis);
  const magnitude = Math.hypot(axisAt(0), axisAt(1), axisAt(2));
  const [x, y, z] = [
    axisAt(0) / magnitude,
    axisAt(1) / magnitude,
    axisAt(2) / magnitude,
  ] as const;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const t = 1 - cos;
  return [
    [t * x * x + cos, t * x * y - sin * z, t * x * z + sin * y],
    [t * x * y + sin * z, t * y * y + cos, t * y * z - sin * x],
    [t * x * z - sin * y, t * y * z + sin * x, t * z * z + cos],
  ];
};
