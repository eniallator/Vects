import type { Matrix } from "../Matrix/index.ts";
import type { MatrixComponents } from "../Matrix/types.ts";
import type { TensorArg } from "../tensor/types.ts";

export type VectorArg<N extends number | undefined> =
  TensorArg<N, 1, N> | Matrix<1, N> | MatrixComponents<1, N>;

export type VectorCallback<R, A extends number[] = number[]> = (
  value: number,
  index: number,
  array: A
) => R;

export type VectorReduceCallback<R, A extends number[] = number[]> = (
  accumulator: number,
  value: number,
  index: number,
  array: A
) => R;
