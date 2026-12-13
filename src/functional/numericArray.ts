import {
  isArrayOf,
  isInstance,
  isNumber,
  isUnionOf,
  type TypeFromGuard,
} from "deep-guards";
import type { FillTuple } from "niall-utils";

import type { Components } from "../classes/tensor/types.ts";
import { incompatibleVector } from "../classes/Vector/error.ts";

/**
 * BigInt typed arrays are deliberately excluded: they do not hold `number`s. The first member is a
 * hand-written guard because `isArrayOf` only narrows to a mutable `number[]`, and readonly arrays and
 * tuples need to be accepted too.
 */
export const isNumericArray = isUnionOf(
  (value: unknown): value is readonly number[] => isArrayOf(isNumber)(value),
  isInstance(Int8Array),
  isInstance(Uint8Array),
  isInstance(Uint8ClampedArray),
  isInstance(Int16Array),
  isInstance(Uint16Array),
  isInstance(Int32Array),
  isInstance(Uint32Array),
  isInstance(Float32Array),
  isInstance(Float64Array)
);
export type NumericArray = TypeFromGuard<typeof isNumericArray>;

/** What an operation accepts as its second operand: one number, or one number per component. */
export type NumericArg = number | NumericArray;

/** Every numeric array that is not a plain or readonly array, so every typed array. */
export type NumericTypedArray = Exclude<NumericArray, readonly number[]>;

/**
 * The arrays of exactly `N` components, like the class API's `Components<N>`. A typed array's length is
 * not in its type, so any typed array qualifies. Like `Components`, a size that is not a literal falls
 * back to any numeric array.
 */
export type NumericOfSize<N extends number> =
  undefined extends KnownSize<N>
    ? NumericArray
    : NumericTypedArray | Readonly<Components<N>>;

/** The functional counterpart of the class API's `VectorArg<N>`: a number, or an array of `N` components. */
export type NumericArgOf<N extends number> = number | NumericOfSize<N>;

/** The data an operand `B` can be applied to: any array for a number, otherwise one of the same size. */
export type DataFor<B extends NumericArg> = B extends NumericArray
  ? NumericOfSize<B["length"]>
  : NumericArray;

/** The members of `T` that are not part of its array structure. */
export type NonArrayMembers<T> = {
  [K in keyof T as K extends keyof number[] | `${number}` ? never : K]: T[K];
};

/** `Result` with the non-array members of `Source` kept. */
export type KeepNonArrayMembers<Source, Result> = [
  keyof NonArrayMembers<Source>,
] extends [never]
  ? Result
  : Result & NonArrayMembers<Source>;

/** The array structure of `A`, rebuilt from its length when non-array members stop it being read directly. */
type ArrayPart<A extends readonly number[]> = [
  keyof NonArrayMembers<A>,
] extends [never]
  ? A
  : number extends A["length"]
    ? number[]
    : FillTuple<number, A["length"]>;

type MutableNumbers<T extends readonly number[]> = {
  -readonly [K in keyof T]: number;
};

/**
 * The result type for an input array `A`: typed arrays keep their own type, and plain arrays/tuples
 * become mutable arrays/tuples of the same length. Non-array members are kept.
 */
export type SameShape<A extends NumericArray> = A extends readonly number[]
  ? KeepNonArrayMembers<A, MutableNumbers<ArrayPart<A>>>
  : A;

/**
 * An array's `length` as the size the tensor types (`Components`, `MatrixComponents`, `AddOpts`) expect:
 * those mark an unknown size with `undefined`, whereas `length` is `number` for it.
 */
export type KnownSize<N extends number> = number extends N ? undefined : N;

/**
 * Maps every component into a new array of the same kind as the input. Typed arrays map into the same
 * typed array, so their own coercion applies (e.g. `Uint8Array` truncates and wraps).
 */
export const mapNumeric = <A extends NumericArray>(
  array: A,
  mapper: (value: number, index: number) => number
): SameShape<A> =>
  (array as { map: (fn: typeof mapper) => unknown }).map(
    mapper
  ) as SameShape<A>;

/** Whether every component passes the test. */
export const everyNumeric = (
  array: NumericArray,
  predicate: (value: number, index: number) => boolean
): boolean =>
  (array as { every: (fn: typeof predicate) => boolean }).every(predicate);

/** Reduces every component into one number, starting from `initial`. */
export const reduceNumeric = (
  array: NumericArray,
  reducer: (total: number, value: number, index: number) => number,
  initial: number
): number =>
  (array as { reduce: (fn: typeof reducer, initial: number) => number }).reduce(
    reducer,
    initial
  );

/**
 * Reads an operand component-by-component. A number applies to every component, an array must have
 * exactly `size` components.
 */
export const componentAccessor = (
  size: number,
  arg: NumericArg
): ((index: number) => number) => {
  if (isNumber(arg)) return () => arg;
  if (arg.length !== size) throw incompatibleVector(arg.length);
  return index => arg[index] as number;
};
