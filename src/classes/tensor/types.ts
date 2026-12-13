import type { Add, FillTuple } from "niall-utils";

import type { Matrix } from "../Matrix/index.ts";
import type { MatrixComponents } from "../Matrix/types.ts";
import type { Vector } from "../Vector/index.ts";

export type AnyComponents = [number, ...number[]];

export type Components<N extends number | undefined> = undefined extends N
  ? AnyComponents
  : FillTuple<number, NonNullable<N>, [number]>;

export type MinSize<S extends number, N extends number | undefined> =
  Components<N> extends [...Components<S>, ...number[]] ? N : never;

export type MaxSize<
  S extends number,
  N extends number | undefined,
> = undefined extends N
  ? never
  : Components<S> extends [...Components<N & number>, ...number[]]
    ? N
    : never;

export type AddOpts<
  A extends number | undefined,
  B extends number | undefined,
> = A extends number ? (B extends number ? Add<A, B> : undefined) : undefined;

export type TensorArg<
  R extends number | undefined,
  C extends number | undefined,
  N extends number | undefined,
> = Matrix<R, C> | Vector<N> | number | MatrixComponents<R, C> | Components<N>;
