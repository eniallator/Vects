import { isArrayOf, isNumber, type Guard } from "deep-guards";

import type { AnyComponents } from "../tensor/types.ts";
import { Matrix } from "./index.ts";
import type { AnyRows } from "./types.ts";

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
