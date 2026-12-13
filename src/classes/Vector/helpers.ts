import { isAnyArray, isArrayOf, isNumber, type Guard } from "deep-guards";
import { raise } from "niall-utils";

import type { NumericArg } from "../../functional/numericArray.ts";
import { Matrix } from "../Matrix/index.ts";
import type { AnyRows } from "../Matrix/types.ts";
import type { AnyComponents } from "../tensor/types.ts";
import { incompatibleVector } from "./error.ts";
import { Vector } from "./index.ts";
import type { VectorArg } from "./types.ts";

export const isAnyComponents = (value: unknown): value is AnyComponents =>
  isArrayOf(isNumber)(value) && value.length >= 1;

export const toAnyComponents = (components: AnyComponents) => components;

export const isAnyVector: Guard<Vector> = value => value instanceof Vector;

export const isVector =
  <N extends number | undefined>(size: N) =>
  (value: unknown): value is Vector<N> =>
    isAnyVector(value) && (size === undefined || value.size() === size);

/** Turns an argument of any accepted kind into what the functional operations take. */
export const toNumericArg = <N extends number | undefined>(
  size: number,
  arg: VectorArg<N>
): NumericArg => {
  if (isNumber(arg)) return arg;
  const argAt = resolveVectorAccessor(size, arg);
  return Array.from({ length: size }, (_, i) => argAt(i));
};

export const resolveVectorAccessor = <N extends number | undefined>(
  size: number,
  arg: VectorArg<N>
): ((i: number) => number) => {
  if (isNumber(arg)) {
    return () => arg;
  } else if (arg instanceof Vector) {
    return arg.size() === size
      ? i => arg.valueOf(i)
      : raise(incompatibleVector(arg.size()));
  } else if (arg instanceof Matrix) {
    // arg is a Matrix<N,1> | Matrix<1,N> - exactly N cells, unambiguous order
    return arg.rowSize() === 1
      ? i => arg.valueOf(0, i)
      : i => arg.valueOf(i, 0);
  } else if (isAnyArray((arg as unknown[])[0])) {
    // arg is a raw MatrixComponents<N,1> | MatrixComponents<1,N> tuple
    const rows = arg as AnyRows<undefined>;
    const asRow = rows.length === 1;
    const cellCount = asRow ? rows[0].length : rows.length;
    return cellCount === size
      ? asRow
        ? i => rows[0][i] as number
        : i => (rows[i] as AnyComponents)[0]
      : raise(incompatibleVector(cellCount));
  } else {
    // arg is a raw Components<N> tuple
    const cmps = arg as AnyComponents;
    return cmps.length === size
      ? i => cmps[i] as number
      : raise(incompatibleVector(cmps.length));
  }
};
