import { isAnyArray, isArrayOf, isNumber, type Guard } from "deep-guards";
import { raise } from "niall-utils";

import type { AnyComponents } from "../tensor/types.ts";
import { Vector } from "../Vector/index.ts";
import { incompatibleMatrix } from "./error.ts";
import { Matrix } from "./index.ts";
import type { AnyRows, MatrixArg } from "./types.ts";

export const isAnyRows = (value: unknown): value is AnyRows<undefined> => {
  if (!isArrayOf(isArrayOf(isNumber))(value) || value.length < 1) return false;
  const rowLength = (value[0] as AnyComponents).length;
  return rowLength >= 1 && value.every(row => row.length === rowLength);
};

export const toMatrixComponents = <C extends number | undefined>(
  rows: AnyRows<C>
) => rows;

export const isAnyMatrix: Guard<Matrix> = value => value instanceof Matrix;

export const isMatrix =
  <R extends number | undefined, C extends number | undefined>(
    rows: R,
    cols: C
  ) =>
  (value: unknown): value is Matrix<R, C> =>
    isAnyMatrix(value) &&
    (rows === undefined || value.rowSize() === rows) &&
    (cols === undefined || value.columnSize() === cols);

export const isSameShape = <
  AR extends number | undefined,
  AC extends number | undefined,
  BR extends number | undefined,
  BC extends number | undefined,
>(
  a: Matrix<AR, AC>,
  b: Matrix<BR, BC>
): boolean => a.rowSize() === b.rowSize() && a.columnSize() === b.columnSize();

export const resolveMatrixAccessor = <
  R extends number | undefined,
  C extends number | undefined,
>(
  rowSize: number,
  colSize: number,
  arg: MatrixArg<R, C>
): ((row: number, col: number) => number) => {
  if (isNumber(arg)) {
    return () => arg;
  } else if (arg instanceof Matrix) {
    return arg.rowSize() === rowSize && arg.columnSize() === colSize
      ? (row, col) => arg.valueOf(row, col)
      : raise(incompatibleMatrix(arg.rowSize(), arg.columnSize()));
  } else if (arg instanceof Vector) {
    // arg is a Vector<C> | Vector<R> broadcast. colSize is checked first so
    // a square matrix's ambiguous Vector<N> arg resolves to row-broadcast,
    // not column-broadcast.
    return arg.size() === colSize
      ? (_row, col) => arg.valueOf(col)
      : (row, _col) => arg.valueOf(row);
  } else if (isAnyArray((arg as unknown[])[0])) {
    const rows = arg as AnyRows<undefined>;
    return rows.length === rowSize && rows[0].length === colSize
      ? (row, col) => (rows[row] as AnyComponents)[col] as number
      : raise(incompatibleMatrix(rows.length, rows[0].length));
  } else {
    // arg is a raw Components<C> | Components<R> broadcast tuple - same
    // ordering rationale as the Vector broadcast branch above.
    const cmps = arg as AnyComponents;
    return cmps.length === colSize
      ? (_row, col) => cmps[col] as number
      : (row, _col) => cmps[row] as number;
  }
};
