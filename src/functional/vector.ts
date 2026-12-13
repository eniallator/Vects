import { pipeable } from "niall-utils/functional";
import {
  cartesianToPolar,
  clamp as clampNumber,
  polarToCartesian,
  positiveMod as positiveModNumber,
} from "niall-utils/math";

import { incompatibleMatrix } from "../classes/Matrix/error.ts";
import type { AnyRows, MatrixComponents } from "../classes/Matrix/types.ts";
import { incompatibleOperation, outOfBounds } from "../classes/tensor/error.ts";
import type {
  AddOpts,
  AnyComponents,
  Components,
} from "../classes/tensor/types.ts";
import { incompatibleVector } from "../classes/Vector/error.ts";
import {
  componentAccessor,
  everyNumeric,
  isNumericArray,
  mapNumeric,
  reduceNumeric,
  type DataFor,
  type KnownSize,
  type NumericArg,
  type NumericArgOf,
  type NumericArray,
  type NumericOfSize,
  type SameShape,
} from "./numericArray.ts";
import {
  columnSize,
  type MatrixWithRows,
  type NumericMatrix,
} from "./numericMatrix.ts";
import { elementwise, type MeasureOp, type NumberOp } from "./ops.ts";

// Every operation returns a new array of the input's own kind and never mutates its inputs. Typed arrays
// keep their own coercion, so integer typed arrays truncate (or wrap/clamp) what they are given.

/** Adds the operand to each component. */
export const add = elementwise((component, arg) => component + arg);

/** Subtracts the operand from each component. */
export const sub = elementwise((component, arg) => component - arg);

/** Multiplies each component by the operand. */
export const multiply = elementwise((component, arg) => component * arg);

/** Divides each component by the operand. */
export const divide = elementwise((component, arg) => component / arg);

/** Raises each component to the power of the operand. */
export const pow = elementwise((component, arg) => component ** arg);

/** Signed modulus: the result takes the sign of the component. */
export const mod = elementwise((component, arg) => component % arg);

/** Positive modulus: the result is never negative for a positive operand. */
export const positiveMod = elementwise(positiveModNumber);

/** The smaller of each component and the operand. */
export const min = elementwise(Math.min);

/** The larger of each component and the operand. */
export const max = elementwise(Math.max);

/** A pipeable component-wise clamp: `clamp(array, min, max)` or `clamp(min, max)(array)`. */
export interface ClampOp {
  <const A extends NumericArray>(
    data: A,
    min: NumericArgOf<NoInfer<A>["length"]>,
    max: NumericArgOf<NoInfer<A>["length"]>
  ): SameShape<A>;
  <const B extends NumericArg, const C extends NumericArg>(
    min: B,
    max: C
  ): <const A extends DataFor<B> & DataFor<C>>(data: A) => SameShape<A>;
}

/** Clamps each component between `min` and `max`, each a number or one number per component. */
export const clamp = pipeable<ClampOp>(
  (data: NumericArray, min: NumericArg, max: NumericArg) => {
    const minAt = componentAccessor(data.length, min);
    const maxAt = componentAccessor(data.length, max);
    return mapNumeric(data, (component, index) =>
      clampNumber(component, minAt(index), maxAt(index))
    );
  }
);

/** A pipeable interpolation: `lerp(array, t, arg)` or `lerp(t, arg)(array)`. */
export interface LerpOp {
  <const A extends NumericArray>(
    data: A,
    t: number,
    arg: NumericArgOf<NoInfer<A>["length"]>
  ): SameShape<A>;
  <const B extends NumericArg>(
    t: number,
    arg: B
  ): <const A extends DataFor<B>>(data: A) => SameShape<A>;
}

/**
 * Linear interpolation from each component towards the operand.
 * @param t `0` keeps the input, `1` is the operand
 */
export const lerp = pipeable<LerpOp>(
  (data: NumericArray, t: number, arg: NumericArg) => {
    const argAt = componentAccessor(data.length, arg);
    return mapNumeric(
      data,
      (component, index) => component - (component - argAt(index)) * t
    );
  }
);

/** Sum of all components (`0` for an empty array). */
export const sum = (data: NumericArray): number =>
  reduceNumeric(data, (total, component) => total + component, 0);

/** Dot product of the array and the operand. A number operand is used for every component. */
export const dot = pipeable<MeasureOp>(
  (data: NumericArray, arg: NumericArg) => {
    const argAt = componentAccessor(data.length, arg);
    return reduceNumeric(
      data,
      (total, component, index) => total + component * argAt(index),
      0
    );
  }
);

/** Squared length of the array as a vector. */
export const getSquaredMagnitude = (data: NumericArray): number =>
  reduceNumeric(data, (total, component) => total + component ** 2, 0);

/** Length of the array as a vector. */
export const getMagnitude = (data: NumericArray): number => Math.hypot(...data);

/** Scales the array to a magnitude of `1`. A zero vector has no direction, so it becomes `NaN`s. */
export const normalise = <const A extends NumericArray>(
  data: A
): SameShape<A> => {
  const magnitude = getMagnitude(data);
  return mapNumeric(data, component => component / magnitude);
};

/** Scales the array to the given magnitude, keeping its direction. */
export const setMagnitude = pipeable<NumberOp>(
  (data: NumericArray, magnitude: number) => {
    const ratio = magnitude / getMagnitude(data);
    return mapNumeric(data, component => component * ratio);
  }
);

/** Squared distance between the array and the operand. */
export const sqrDistTo = pipeable<MeasureOp>(
  (data: NumericArray, arg: NumericArg) => {
    const argAt = componentAccessor(data.length, arg);
    return reduceNumeric(
      data,
      (total, component, index) => total + (component - argAt(index)) ** 2,
      0
    );
  }
);

/** Distance between the array and the operand. */
export const distTo = pipeable<MeasureOp>(
  (data: NumericArray, arg: NumericArg) => {
    const argAt = componentAccessor(data.length, arg);
    return Math.hypot(
      ...Array.from(data, (component, index) => component - argAt(index))
    );
  }
);

/** Absolute value of each component. */
export const abs = <const A extends NumericArray>(data: A): SameShape<A> =>
  mapNumeric(data, Math.abs);

/** Each component rounded down. */
export const floor = <const A extends NumericArray>(data: A): SameShape<A> =>
  mapNumeric(data, Math.floor);

/** Each component rounded up. */
export const ceil = <const A extends NumericArray>(data: A): SameShape<A> =>
  mapNumeric(data, Math.ceil);

/** The sign of each component: `-1`, `0` or `1`. */
export const getSign = <const A extends NumericArray>(data: A): SameShape<A> =>
  mapNumeric(data, Math.sign);

/** The smallest component (`Infinity` for an empty array). */
export const getMin = (data: NumericArray): number => Math.min(...data);

/** The largest component (`-Infinity` for an empty array). */
export const getMax = (data: NumericArray): number => Math.max(...data);

/** A pipeable `round`: `round(array, digits?)` or `round(digits?)(array)`. */
export interface RoundOp {
  <const A extends NumericArray>(data: A, digits?: number): SameShape<A>;
  (digits?: number): <const A extends NumericArray>(data: A) => SameShape<A>;
}

/**
 * Rounds each component to `digits` decimal places (`0` by default). `digits` is optional, so argument
 * count cannot tell the call styles apart: a call is data-first exactly when its first argument is an array.
 * In `pipe`, call it (`round()`) rather than passing it bare, as TypeScript picks the last signature of an
 * overloaded function when it is passed as a callback.
 */
export const round = pipeable<RoundOp>(
  (data: NumericArray, digits = 0) => {
    const base = 10 ** digits;
    return mapNumeric(data, component => Math.round(component * base) / base);
  },
  args => isNumericArray(args[0])
);

const assertSize = (data: NumericArray, size: number) => {
  if (data.length !== size) throw incompatibleOperation(size);
};

/** Angle of a 2D vector in radians, between -PI and +PI. */
export const getAngle = (data: NumericOfSize<2>): number => {
  assertSize(data, 2);
  return Math.atan2(data[1], data[0]);
};

/** A pipeable `setAngle`: `setAngle(array, angle)` or `setAngle(angle)(array)`. */
export interface SetAngleOp {
  <const A extends NumericOfSize<2>>(data: A, angle: number): SameShape<A>;
  (angle: number): <const A extends NumericOfSize<2>>(data: A) => SameShape<A>;
}

/** Sets the angle of a 2D vector in radians, keeping its magnitude. */
export const setAngle = pipeable<SetAngleOp>(
  (data: NumericOfSize<2>, angle: number) => {
    assertSize(data, 2);
    const [x, y] = polarToCartesian(getMagnitude(data), angle);
    return mapNumeric(data, (_, index) => (index === 0 ? x : y));
  }
);

/** A pipeable `rotate`: `rotate(array, pivot, angle)` or `rotate(pivot, angle)(array)`. */
export interface RotateOp {
  <const A extends NumericOfSize<2>>(
    data: A,
    pivot: NumericOfSize<2>,
    angle: number
  ): SameShape<A>;
  (
    pivot: NumericOfSize<2>,
    angle: number
  ): <const A extends NumericOfSize<2>>(data: A) => SameShape<A>;
}

/** Rotates a 2D vector about a 2D pivot by an angle in radians. */
export const rotate = pipeable<RotateOp>(
  (data: NumericOfSize<2>, pivot: NumericOfSize<2>, angle: number) => {
    assertSize(data, 2);
    if (pivot.length !== 2) throw incompatibleVector(pivot.length);
    const [x, y] = data as readonly [number, number];
    const [pivotX, pivotY] = pivot as readonly [number, number];
    const [magnitude, offsetAngle] = cartesianToPolar(x - pivotX, y - pivotY);
    const [rotatedX, rotatedY] = polarToCartesian(
      magnitude,
      offsetAngle + angle
    );
    return mapNumeric(data, (_, index) =>
      index === 0 ? rotatedX + pivotX : rotatedY + pivotY
    );
  }
);

/** A pipeable `crossProduct`: `crossProduct(array, other)` or `crossProduct(other)(array)`. */
export interface CrossProductOp {
  <const A extends NumericOfSize<3>>(
    data: A,
    other: NumericOfSize<3>
  ): SameShape<A>;
  (
    other: NumericOfSize<3>
  ): <const A extends NumericOfSize<3>>(data: A) => SameShape<A>;
}

/** Cross product of two 3D vectors. */
export const crossProduct = pipeable<CrossProductOp>(
  (data: NumericOfSize<3>, other: NumericOfSize<3>) => {
    assertSize(data, 3);
    if (other.length !== 3) throw incompatibleVector(other.length);
    const [ax, ay, az] = data as readonly [number, number, number];
    const [bx, by, bz] = other as readonly [number, number, number];
    const result = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
    return mapNumeric(data, (_, index) => result[index] as number);
  }
);

/** A pipeable `with`: `with(array, index, value)` or `with(index, value)(array)`. */
export interface WithOp {
  <const A extends NumericArray>(
    data: A,
    index: number,
    value: number
  ): SameShape<A>;
  (
    index: number,
    value: number
  ): <const A extends NumericArray>(data: A) => SameShape<A>;
}

/** A copy with the component at `index` replaced. */
const withValue = pipeable<WithOp>(
  (data: NumericArray, index: number, value: number) => {
    if (!Number.isInteger(index) || index < 0 || index >= data.length) {
      throw outOfBounds(index, data.length);
    }
    return mapNumeric(data, (component, at) =>
      at === index ? value : component
    );
  }
);
export { withValue as with };

/**
 * The result type of concatenating `B` onto `A`: plain arrays and tuples concatenate into a tuple of the
 * summed size, and a typed array stays its own type.
 */
export type ConcatShape<
  A extends NumericArray,
  B extends NumericArray,
> = A extends readonly number[]
  ? Components<AddOpts<KnownSize<A["length"]>, KnownSize<B["length"]>>>
  : A;

/** A pipeable `concat`: `concat(array, other)` or `concat(other)(array)`. */
export interface ConcatOp {
  <const A extends NumericArray, const B extends NumericArray>(
    data: A,
    other: B
  ): ConcatShape<A, B>;
  <const B extends NumericArray>(
    other: B
  ): <const A extends NumericArray>(data: A) => ConcatShape<A, B>;
}

/** The components of the array followed by those of the other, in an array of the first one's kind. */
export const concat = pipeable<ConcatOp>(
  (data: NumericArray, other: NumericArray) => {
    const Constructor = data.constructor as new (length: number) => number[];
    const result = new Constructor(data.length + other.length);
    for (let index = 0; index < data.length; index++) {
      result[index] = data[index] as number;
    }
    for (let index = 0; index < other.length; index++) {
      result[data.length + index] = other[index] as number;
    }
    return result as AnyComponents;
  }
);

/** A pipeable `equals`: `equals(array, other)` or `equals(other)(array)`. */
export interface EqualsOp {
  (data: NumericArray, other: NumericArray): boolean;
  (other: NumericArray): (data: NumericArray) => boolean;
}

/** Whether both arrays have the same size and components, whatever kind of array each is. */
export const equals = pipeable<EqualsOp>(
  (data: NumericArray, other: NumericArray) =>
    data.length === other.length &&
    everyNumeric(data, (component, index) => component === other[index])
);

/** A pipeable `transform`: `transform(array, matrix)` or `transform(matrix)(array)`. */
export interface TransformOp {
  <const A extends NumericArray, const M extends NumericMatrix>(
    data: A,
    matrix: M & MatrixWithRows<NoInfer<A>["length"]>
  ): Components<KnownSize<M[number]["length"]>>;
  <const M extends NumericMatrix>(
    matrix: M
  ): (
    data: NumericOfSize<M["length"]>
  ) => Components<KnownSize<M[number]["length"]>>;
}

/**
 * Transforms the array as a row vector by a matrix (v * M), which needs as many matrix rows as the array
 * has components. See `matrix.transform` for M * v.
 */
export const transform = pipeable<TransformOp>(
  (data: NumericArray, matrix: NumericMatrix) => {
    if (matrix.length !== data.length) {
      throw incompatibleMatrix(matrix.length, columnSize(matrix));
    }
    return Array.from({ length: columnSize(matrix) }, (_, column) =>
      reduceNumeric(
        data,
        (total, component, row) =>
          total + component * ((matrix[row] as NumericArray)[column] as number),
        0
      )
    ) as AnyComponents;
  }
);

/** A pipeable `outer`: `outer(array, other)` or `outer(other)(array)`. */
export interface OuterOp {
  <const A extends NumericArray, const B extends NumericArray>(
    data: A,
    other: B
  ): MatrixComponents<KnownSize<A["length"]>, KnownSize<B["length"]>>;
  <const B extends NumericArray>(
    other: B
  ): <const A extends NumericArray>(
    data: A
  ) => MatrixComponents<KnownSize<A["length"]>, KnownSize<B["length"]>>;
}

/** The outer product: a matrix with a row per component of the array and a column per component of the other. */
export const outer = pipeable<OuterOp>(
  (data: NumericArray, other: NumericArray) =>
    Array.from(data, a => Array.from(other, b => a * b)) as AnyRows<undefined>
);

/** A pipeable `inBounds`: `inBounds(array, dimensions, positions)` or `inBounds(dimensions, positions)(array)`. */
export interface InBoundsOp {
  <const A extends NumericArray>(
    data: A,
    dimensions: NumericArgOf<NoInfer<A>["length"]>,
    positions: NumericArgOf<NoInfer<A>["length"]>
  ): boolean;
  <const B extends NumericArg, const C extends NumericArg>(
    dimensions: B,
    positions: C
  ): (data: DataFor<B> & DataFor<C>) => boolean;
}

/**
 * Whether every component is within the bounds, where each position is inclusive and each position plus
 * dimension is exclusive. Pass `0` as `positions` for bounds starting at the origin.
 */
export const inBounds = pipeable<InBoundsOp>(
  (data: NumericArray, dimensions: NumericArg, positions: NumericArg) => {
    const dimensionAt = componentAccessor(data.length, dimensions);
    const positionAt = componentAccessor(data.length, positions);
    return everyNumeric(
      data,
      (component, index) =>
        component >= positionAt(index) &&
        component < positionAt(index) + dimensionAt(index)
    );
  }
);
