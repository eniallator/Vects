import type { FillTuple } from "niall-utils";

import type { Components, MaxSize, TensorArg } from "../tensor/types.ts";
import type { Vector } from "../Vector/index.ts";

export type AnyRows<C extends number | undefined> = [
  Components<C>,
  ...Components<C>[],
];

export type MatrixComponents<
  R extends number | undefined,
  C extends number | undefined,
> = undefined extends R
  ? AnyRows<C>
  : FillTuple<Components<C>, NonNullable<R>, [Components<C>]>;

export type MatrixArg<
  R extends number | undefined,
  C extends number | undefined,
> = TensorArg<R, C, C> | Vector<R> | Components<R>;

export type MatrixCallback<R, A extends number[][] = number[][]> = (
  value: number,
  row: number,
  col: number,
  matrix: A
) => R;

export type MatrixReduceCallback<R, A extends number[][] = number[][]> = (
  accumulator: number,
  value: number,
  row: number,
  col: number,
  matrix: A
) => R;

export type Square<
  R extends number | undefined,
  C extends number | undefined,
> = R extends C ? (C extends R ? R : never) : never;

export type SquareMaxSize<
  R extends number | undefined,
  C extends number | undefined,
  Cap extends number,
> = MaxSize<Cap, Square<R, C>>;
