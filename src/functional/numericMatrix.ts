import { isArrayOf, isNumber, type TypeFromGuard } from "deep-guards";
import type { FillTuple } from "niall-utils";

import { incompatibleMatrix } from "../classes/Matrix/error.ts";
import { incompatibleVector } from "../classes/Vector/error.ts";
import {
  isNumericArray,
  mapNumeric,
  reduceNumeric,
  type KnownSize,
  type NumericArray,
  type NumericOfSize,
  type SameShape,
} from "./numericArray.ts";

/**
 * A list of rows, each any numeric array, that all have the same length. The list itself is a plain
 * array, and the rows are free to be different kinds of numeric array from one another.
 */
export const isNumericMatrix = (
  value: unknown
): value is readonly NumericArray[] =>
  isArrayOf(isNumericArray)(value) &&
  value.every(row => row.length === value[0]?.length);
export type NumericMatrix = TypeFromGuard<typeof isNumericMatrix>;

/**
 * What a matrix operation accepts as its operand: one number for every cell, a flat numeric array
 * broadcast along the rows (when its length is the column count) or down the columns (when it is the
 * row count), or a matrix of the same shape.
 */
export type MatrixArg = number | NumericArray | NumericMatrix;

/** The result type for an input matrix `M`: every row keeps its own kind (see `SameShape`). */
export type SameMatrixShape<M extends NumericMatrix> = {
  -readonly [K in keyof M]: M[K] extends NumericArray ? SameShape<M[K]> : never;
};

/** The matrices with exactly `N` rows, whatever their rows are. A size that is not a literal allows any. */
export type MatrixWithRows<N extends number> =
  undefined extends KnownSize<N>
    ? NumericMatrix
    : Readonly<FillTuple<NumericArray, N>>;

/** The matrices whose rows all have exactly `N` components. A size that is not a literal allows any. */
export type MatrixWithColumns<N extends number> =
  undefined extends KnownSize<N> ? NumericMatrix : readonly NumericOfSize<N>[];

/** The matrices of exactly `R` rows by `C` columns. A size that is not a literal allows any. */
export type MatrixOfSize<
  R extends number,
  C extends number,
> = undefined extends KnownSize<R> | KnownSize<C>
  ? NumericMatrix
  : Readonly<FillTuple<NumericOfSize<C>, R>>;

/**
 * The functional counterpart of the class API's `MatrixArg<R, C>`: a number, an array broadcast along the
 * rows (`C` components) or down the columns (`R` components), or a matrix of the same shape.
 */
export type MatrixArgOf<R extends number, C extends number> = undefined extends
  KnownSize<R> | KnownSize<C>
  ? MatrixArg
  : number | NumericOfSize<C> | NumericOfSize<R> | MatrixOfSize<R, C>;

/** The matrices an operand `B` can be applied to: any for a number or a flat array, else the same shape. */
export type MatrixDataFor<B extends MatrixArg> = B extends NumericMatrix
  ? MatrixOfSize<B["length"], B[number]["length"]>
  : NumericMatrix;

export const rowSize = (matrix: NumericMatrix): number => matrix.length;

export const columnSize = (matrix: NumericMatrix): number =>
  matrix[0]?.length ?? 0;

/** Maps every cell into a new matrix whose rows are the same kinds as the input's. */
export const mapMatrix = <M extends NumericMatrix>(
  matrix: M,
  mapper: (value: number, row: number, column: number) => number
): SameMatrixShape<M> =>
  matrix.map((row, r) =>
    mapNumeric(row, (value, c) => mapper(value, r, c))
  ) as SameMatrixShape<M>;

/** Reduces every cell, row by row, into one number starting from `initial`. */
export const reduceMatrix = (
  matrix: NumericMatrix,
  reducer: (
    total: number,
    value: number,
    row: number,
    column: number
  ) => number,
  initial: number
): number =>
  matrix.reduce(
    (total, row, r) =>
      reduceNumeric(row, (acc, value, c) => reducer(acc, value, r, c), total),
    initial
  );

/**
 * Reads an operand cell-by-cell. A flat array is broadcast along the rows if its length is the column
 * count, otherwise down the columns if its length is the row count; a matrix must have the same shape.
 */
export const matrixAccessor = (
  matrix: NumericMatrix,
  arg: MatrixArg
): ((row: number, column: number) => number) => {
  if (isNumber(arg)) return () => arg;
  if (isNumericArray(arg)) {
    if (arg.length === columnSize(matrix)) {
      return (_row, column) => arg[column] as number;
    }
    if (arg.length === rowSize(matrix)) return row => arg[row] as number;
    throw incompatibleVector(arg.length);
  }
  if (
    arg.length !== rowSize(matrix) ||
    columnSize(arg) !== columnSize(matrix)
  ) {
    throw incompatibleMatrix(arg.length, columnSize(arg));
  }
  return (row, column) => arg[row]?.[column] as number;
};
