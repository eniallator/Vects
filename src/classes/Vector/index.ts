import { isArrayOf, isNumber } from "deep-guards";
import { raise } from "niall-utils/core";

import type { NumericArg } from "../../functional/numericArray.ts";
import type { ElementwiseOp } from "../../functional/ops.ts";
import * as vector from "../../functional/vector.ts";
import { Matrix } from "../Matrix/index.ts";
import type { AnyRows } from "../Matrix/types.ts";
import { incompatibleOperation, outOfBounds } from "../tensor/error.ts";
import type {
  AddOpts,
  AnyComponents,
  Components,
  MinSize,
} from "../tensor/types.ts";
import { incompatibleVector } from "./error.ts";
import { isAnyComponents, toAnyComponents, toNumericArg } from "./helpers.ts";
import type {
  VectorArg,
  VectorCallback,
  VectorReduceCallback,
} from "./types.ts";

export class Vector<N extends number | undefined = undefined> {
  private cmps: Components<N>;

  private constructor(cmps: Components<N>) {
    this.cmps = cmps;
  }

  /** Turns an argument of any accepted kind into what the functional operations take. */
  private operand(arg: VectorArg<N>): NumericArg {
    return toNumericArg(toAnyComponents(this.cmps).length, arg);
  }

  private assign(cmps: AnyComponents): this {
    this.cmps = cmps as Components<N>;
    return this;
  }

  private applyOperation(operation: ElementwiseOp, args: VectorArg<N>[]): this {
    return this.assign(
      args.reduce(
        (cmps, arg) => operation(cmps, this.operand(arg)),
        toAnyComponents(this.cmps)
      )
    );
  }

  /**
   * Robust Vector class which has many available operations
   * @param {AnyComponents} cmps The components of the vector, can be any size.
   */
  static create<A extends AnyComponents>(...cmps: A): Vector<A["length"]> {
    return isAnyComponents(cmps)
      ? new Vector(cmps as Components<A["length"]>)
      : raise(new Error(`Unknown vector components ${JSON.stringify(cmps)}`));
  }

  /**
   * Shorthand for creating a vector with [1, 0] as it's components.
   * Useful for doing things with the canvas
   */
  static get RIGHT(): Vector<2> {
    return new Vector([1, 0]);
  }

  /**
   * Shorthand for creating a vector with [-1, 0] as it's components.
   * Useful for doing things with the canvas
   */
  static get LEFT(): Vector<2> {
    return new Vector([-1, 0]);
  }

  /**
   * Shorthand for creating a vector with [0, 1] as it's components.
   * Useful for doing things with the canvas
   */
  static get DOWN(): Vector<2> {
    return new Vector([0, 1]);
  }

  /**
   * Shorthand for creating a vector with [0, -1] as it's components.
   * Useful for doing things with the canvas
   */
  static get UP(): Vector<2> {
    return new Vector([0, -1]);
  }

  /**
   * Creates a new vector filled with a given value
   * @param {number} size How many components the vector should have
   * @param {number} value Value to fill the vector with
   * @returns {Vector<N>} The created vector
   */
  static fill<N extends number>(size: N, value: number): Vector<N> {
    return new Vector(new Array(size).fill(value) as Components<N>);
  }

  /**
   * Creates a new vector filled with 0s
   * @param {number} size How many components the vector should have
   * @returns {Vector<N>} The created vector
   */
  static zero<N extends number>(size: N): Vector<N> {
    return new Vector(new Array(size).fill(0) as Components<N>);
  }

  /**
   * Creates a new vector filled with 1s
   * @param {number} size How many components the vector should have
   * @returns {Vector<N>} The created vector
   */
  static one<N extends number>(size: N): Vector<N> {
    return new Vector(new Array(size).fill(1) as Components<N>);
  }

  /**
   * Returns a random normalised vector with N number of components
   * @param {number} size Number of components to return
   * @returns {Vector<N>} Random normalised vector.
   */
  static randomNormalised<N extends number>(size: N): Vector<N> {
    const cmps = Array.from({ length: size }, () => Math.random() - 0.5);
    const magnitude = Math.hypot(...cmps);
    return new Vector(cmps.map(cmp => cmp / magnitude) as Components<N>);
  }

  /**
   * Parses a string and tries to make a vector out of it
   * @param {string} str Vector string in the format of "Vector<N>[component1, component2, ...]"
   * @returns {(Vector | undefined)} The parsed vector if it's valid, otherwise undefined.
   */
  static parseString(str: string): Vector | undefined {
    const match = /^Vector<\d+>\[(?<cmps>[^\]]+)\]$/.exec(str);
    const cmps = match?.groups?.cmps?.split(",").map(Number);
    if (isAnyComponents(cmps)) return new Vector(cmps);
    else return undefined;
  }

  /**
   * Converts this vector to a string in the format: "Vector<N>[component1, component2, ...]"
   * @param {number} digits optional precision to format the components to
   * @returns {string} the formatted string
   */
  toString(digits?: number): string {
    const cmps = toAnyComponents(this.cmps);
    const cmpsStr = cmps.reduce(
      (acc, cmp) =>
        acc +
        (acc.length > 0 ? ", " : "") +
        (digits != null ? cmp.toFixed(digits) : cmp.toString()),
      ""
    );
    return `Vector<${cmps.length}>[${cmpsStr}]`;
  }

  /**
   * Adds the current components with given operand(s)
   * @param  {...VectorArg<N>} args If given a number, all components are added with this. If given a Vector, the add operation is component-wise
   * @returns {this} this
   */
  add(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.add, args);
  }

  /**
   * Subtracts given operand(s) from the current components
   * @param  {...VectorArg<N>} args If given a number, all components have the number taken away from them. If given a Vector, the subtract operation is component-wise
   * @returns {this} this
   */
  sub(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.sub, args);
  }

  /**
   * Multiplies the current components with given operand(s)
   * @param  {...VectorArg<N>} args If given a number, all components are multiplied by this. If given a Vector, the multiply operation is component-wise
   * @returns {this} this
   */
  multiply(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.multiply, args);
  }

  /**
   * Divides the current components by the given operand(s)
   * @param  {...VectorArg<N>} args If given a number, all components are divided by this. If given a Vector, the divide operation is component-wise
   * @returns {this} this
   */
  divide(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.divide, args);
  }

  /**
   * Raises the current components to given power(s)
   * @param  {...VectorArg<N>} args If given a number, all components are raised to this. If given a Vector, the power operation is component-wise
   * @returns {this} this
   */
  pow(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.pow, args);
  }

  /**
   * Computes the signed modulus of the current components and the given operand(s)
   * @param  {...VectorArg<N>} args If given a number it's used for all components. If given a Vector, the signed modulo operation is component-wise
   * @returns {this} this
   */
  mod(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.mod, args);
  }

  /**
   * Computes the positive modulus of the current components and the given operand(s)
   * @param  {...VectorArg<N>} args If given a number it's used for all components. If given a Vector, the positive modulo operation is component-wise
   * @returns {this} this
   */
  positiveMod(...args: VectorArg<N>[]): this {
    return this.applyOperation(vector.positiveMod, args);
  }

  /**
   * Linear interpolation between this vector and a given other vector
   * @param {number} t Between 0 and 1, where 0 is this current vector and 1 is the supplied other vector
   * @param {VectorArg<N>} arg Vector/number to interpolate to
   * @returns {Vector<N>} Interpolated vector
   */
  lerp(t: number, arg: VectorArg<N>): this {
    return this.assign(
      vector.lerp(toAnyComponents(this.cmps), t, this.operand(arg))
    );
  }

  /**
   * Sets this vector's components to the the min between the incoming arg and this vector's components
   * @param {VectorArg<N>} arg If given a number, it's used for all min operations. If given a Vector, the min operation is component-wise
   * @returns {this} this
   */
  min(arg: VectorArg<N>): this {
    return this.applyOperation(vector.min, [arg]);
  }

  /**
   * Sets this vector's components to the the max between the incoming arg and this vector's components
   * @param {VectorArg<N>} arg If given a number, it's used for all max operations. If given a Vector, the max operation is component-wise
   * @returns {this} this
   */
  max(arg: VectorArg<N>): this {
    return this.applyOperation(vector.max, [arg]);
  }

  /**
   * Sets this vector's components to the the max between the incoming arg and this vector's components
   * @param {VectorArg<N>} min If given a number, it's used for all min clamp operations. If given a Vector, the clamp operation is component-wise
   * @param {VectorArg<N>} max If given a number, it's used for all max clamp operations. If given a Vector, the clamp operation is component-wise
   * @returns {this} this
   */
  clamp(min: VectorArg<N>, max: VectorArg<N>): this {
    return this.assign(
      vector.clamp(
        toAnyComponents(this.cmps),
        this.operand(min),
        this.operand(max)
      )
    );
  }

  /**
   * Compute sum of all components
   * @returns {number}
   */
  sum(): number {
    return vector.sum(toAnyComponents(this.cmps));
  }

  /**
   * Sets each component of this vector to it's absolute value
   * @returns {this} this
   */
  abs(): this {
    return this.assign(vector.abs(toAnyComponents(this.cmps)));
  }

  /**
   * Floors each component
   * @returns {this} this
   */
  floor(): this {
    return this.assign(vector.floor(toAnyComponents(this.cmps)));
  }

  /**
   * Ceils each component
   * @returns {this} this
   */
  ceil(): this {
    return this.assign(vector.ceil(toAnyComponents(this.cmps)));
  }

  /**
   * Rounds each component
   * @param {number} numDigits Digits to round to
   * @returns {this} this
   */
  round(numDigits: number = 0): this {
    return this.assign(vector.round(toAnyComponents(this.cmps), numDigits));
  }

  /**
   * Returns the min of the components, whichever component is smaller
   * @returns {number} the value of the smaller component
   */
  getMin(): number {
    return vector.getMin(toAnyComponents(this.cmps));
  }

  /**
   * Returns the max of the components, whichever component is bigger
   * @returns {number} the value of the bigger component
   */
  getMax(): number {
    return vector.getMax(toAnyComponents(this.cmps));
  }

  /**
   * Get the sign of each component in this vector
   * @returns {Vector<N>} The signs of this vector where the component will be 1 if >= 0, otherwise -1
   */
  getSign(): Vector<N> {
    return new Vector(
      vector.getSign(toAnyComponents(this.cmps)) as Components<N>
    );
  }

  /**
   * Computes the dot product with a supplied vector
   * @param {VectorArg<N>} arg Vector to dot product with
   * @returns {number} Dot product
   */
  dot(arg: VectorArg<N>): number {
    return vector.dot(toAnyComponents(this.cmps), this.operand(arg));
  }

  /**
   * Sets the "head" of the current vector to a given set of components or copies a given vector
   * @param {...Components<N> | Vector<N>} params New components to use, or the vector to copy
   * @returns {this} this
   */
  setHead(...params: Components<N> | readonly [Vector<N>]): this {
    const newCmps = isArrayOf(isNumber)(params)
      ? params
      : ([...params[0].cmps] as Components<N>);
    const newSize = toAnyComponents(newCmps).length;
    if (newSize !== toAnyComponents(this.cmps).length) {
      throw incompatibleVector(newSize);
    }
    this.cmps = newCmps;
    return this;
  }

  /**
   * Computes the squared magnitude of this vector
   * @returns {number} Squared magnitude of this vector
   */
  getSquaredMagnitude(): number {
    return vector.getSquaredMagnitude(toAnyComponents(this.cmps));
  }

  /**
   * Computes the magnitude of this vector
   * @returns {number} Magnitude of this vector
   */
  getMagnitude(): number {
    return vector.getMagnitude(toAnyComponents(this.cmps));
  }

  /**
   * Computes the squared magnitude of the difference between this vector and another vector
   * @param {VectorArg<N>} arg vector to difference with
   * @returns {number} squared magnitude
   */
  sqrDistTo(arg: VectorArg<N>): number {
    return vector.sqrDistTo(toAnyComponents(this.cmps), this.operand(arg));
  }

  /**
   * Computes the magnitude of the difference between this vector and another vector
   * @param {VectorArg<N>} arg vector to difference with
   * @returns {number} magnitude
   */
  distTo(arg: VectorArg<N>): number {
    return vector.distTo(toAnyComponents(this.cmps), this.operand(arg));
  }

  /**
   * Sets the magnitude of this vector
   * @param {number} magnitude New magnitude to set to
   * @returns {this} this
   */
  setMagnitude(magnitude: number): this {
    return this.assign(
      vector.setMagnitude(toAnyComponents(this.cmps), magnitude)
    );
  }

  /**
   * Returns a new normalised version of this vector
   * @returns {Vector<N>} Normalised vector
   */
  getNorm(): Vector<N> {
    return new Vector(
      vector.normalise(toAnyComponents(this.cmps)) as Components<N>
    );
  }

  /**
   * Normalises this vector
   * @returns {this} this
   */
  normalise(): this {
    return this.assign(vector.normalise(toAnyComponents(this.cmps)));
  }

  /**
   * Gets the angle of this vector
   * @type {Vector<2>}
   * @returns {number} Angle between -PI and +PI
   */
  getAngle(this: Vector<2>): number {
    return vector.getAngle(this.cmps);
  }

  /**
   * Sets the angle of this vector
   * @type {Vector<2>}
   * @param {number} angle Angle to set to
   * @returns {this} this
   */
  setAngle(this: Vector<2>, angle: number): Vector<2> {
    this.cmps = vector.setAngle(this.cmps, angle);
    return this;
  }

  /**
   * Rotates this vector about a pivot
   * @type {Vector<2>}
   * @param {Vector<2>} pivot Pivot to rotate around
   * @param {number} angle Angle to rotate by
   * @returns {this} this
   */
  rotate(this: Vector<2>, pivot: Vector<2>, angle: number): Vector<2> {
    this.cmps = vector.rotate(this.cmps, pivot.cmps, angle);
    return this;
  }

  /**
   * Cross product of this vector and another
   * @type {Vector<3>}
   * @param {Vector<3>} other
   * @returns {Vector<3>} The resulting cross product vector of this and the other vector
   */
  crossProduct(this: Vector<3>, other: Vector<3>): Vector<3> {
    return new Vector(vector.crossProduct(this.cmps, other.cmps));
  }

  /**
   * Copies this vector into a duplicate
   * @returns {Vector<N>} Duplicated version of this vector
   */
  copy(): Vector<N> {
    return new Vector([...this.cmps] as Components<N>);
  }

  /**
   * The size of this vector
   * @returns {number}
   */
  size(): number {
    return toAnyComponents(this.cmps).length;
  }

  /**
   * Get the value of the first component in this vector
   * @returns {number}
   */
  x(): number {
    return toAnyComponents(this.cmps)[0];
  }

  /**
   * Get the value of the second component in this vector
   * @returns {number}
   */
  y(this: Vector<MinSize<2, N>>): number {
    const cmps = toAnyComponents(this.cmps);
    return cmps[1] ?? raise(incompatibleOperation(2, true));
  }

  /**
   * Get the value of the third component in this vector
   * @returns {number}
   */
  z(this: Vector<MinSize<3, N>>): number {
    const cmps = toAnyComponents(this.cmps);
    return cmps[2] ?? raise(incompatibleOperation(3, true));
  }

  /**
   * Get the value of the fourth component in this vector
   * @returns {number}
   */
  w(this: Vector<MinSize<4, N>>): number {
    const cmps = toAnyComponents(this.cmps);
    return cmps[3] ?? raise(incompatibleOperation(4, true));
  }

  /**
   * Get the value of a component at a specified index
   * @param {number} index
   * @returns {number}
   */
  valueOf(index: number): number {
    const cmps = toAnyComponents(this.cmps);
    return cmps[index] ?? raise(outOfBounds(index, cmps.length));
  }

  /**
   * Calls array.forEach on the components of this vector
   * @param {Function} callback Function to run for each component
   * @param {unknown} thisArg Optional this argument
   */
  forEach(
    callback: VectorCallback<number, Components<N>>,
    thisArg?: unknown
  ): void {
    const fn = callback as VectorCallback<number>;
    toAnyComponents(this.cmps).forEach(fn, thisArg);
  }

  /**
   * Calls array.map on the components of this vector
   * @param {Function} mapper Function to run for each component
   * @param {unknown} thisArg Optional this argument
   */
  map(
    mapper: VectorCallback<number, Components<N>>,
    thisArg?: unknown
  ): Vector<N> {
    const fn = mapper as VectorCallback<number>;
    const cmps = toAnyComponents(this.cmps);
    return new Vector(cmps.map(fn, thisArg) as Components<N>);
  }

  /**
   * Calls array.reduce on the components of this vector
   * @param {Function} reductionFn Function to run for each component
   * @param {number} initialValue Optional initial value
   */
  reduce(
    reductionFn: VectorReduceCallback<number, Components<N>>,
    initialValue?: number
  ): number {
    const fn = reductionFn as VectorReduceCallback<number>;
    return initialValue != null
      ? toAnyComponents(this.cmps).reduce(fn, initialValue)
      : toAnyComponents(this.cmps).reduce(fn);
  }

  /**
   * Concatenates this vectors components with another vector's components
   * @param {Vector<O>} other The other vector
   * @returns A new vector containing this vector's components followed by the other vector's components
   */
  concat<O extends number | undefined>(
    other: Vector<O>
  ): Vector<AddOpts<N, O>> {
    const cmps = vector.concat(
      toAnyComponents(this.cmps),
      toAnyComponents(other.cmps)
    );
    return new Vector(cmps as Components<AddOpts<N, O>>);
  }

  /**
   * Determines whether all components of this vector pass a specified test
   * @param {Function} predicate function to run for each component
   * @returns {boolean} true if all components pass, false otherwise
   */
  every(predicate: VectorCallback<boolean, Components<N>>): boolean {
    const fn = predicate as VectorCallback<boolean>;
    return toAnyComponents(this.cmps).every(fn);
  }

  /**
   * Determines whether any of the components in this vector pass a specified test
   * @param {Function} predicate function to run for each component
   * @returns {boolean} true if some of the components pass, false otherwise
   */
  some(predicate: VectorCallback<boolean, Components<N>>): boolean {
    const fn = predicate as VectorCallback<boolean>;
    return toAnyComponents(this.cmps).some(fn);
  }

  /**
   * Tests if a given number is is in this vector
   * @param {number} cmp the number to check
   * @returns {boolean} true if the cmp is inside the vector, false otherwise
   */
  includes(cmp: number): boolean {
    return toAnyComponents(this.cmps).includes(cmp);
  }

  /**
   * Converts this vector to an array
   * @returns {Components<N>} This vector's components as an array
   */
  toArray(): Components<N> {
    return [...this.cmps] as Components<N>;
  }

  /**
   * Copies this vector, and overwrites the value at the provided index, with the given value
   * @param {number} index Index to overwrite at
   * @param {number} value New value to set
   * @returns {Vector<N>} The new Vector
   */
  with(index: number, value: number): Vector<N> {
    return new Vector(
      vector.with(toAnyComponents(this.cmps), index, value) as Components<N>
    );
  }

  /**
   * Guard function used to narrow a parsed Vector
   * @param {number} size the size to narrow to
   * @returns {boolean} true if the size of the parsed vector is the given size, false otherwise
   */
  isSize(size: number): boolean {
    return toAnyComponents(this.cmps).length === size;
  }

  /**
   * Tests if this vector and another have equal size and components
   * @param {...[Vector] | AnyComponents} other Vector or components given as arguments
   * @returns {boolean} If they are equal
   */
  // oxlint-disable-next-line typescript/no-explicit-any
  equals(...other: readonly [Vector<any>] | AnyComponents): boolean {
    const otherCmps = isAnyComponents(other)
      ? other
      : toAnyComponents(other[0].cmps);
    return vector.equals(toAnyComponents(this.cmps), otherCmps);
  }

  /** Checks if this vector is within the given bounds, where the position is inclusive
   * and the dimensions are exclusive
   *
   * @param dimensions Dimensions of the bounds
   * @param positions Starting positions of the bounds. Defaults to zero
   * @returns if this vector is within the given bounds
   */
  inBounds(dimensions: VectorArg<N>, positions: VectorArg<N> = 0): boolean {
    return vector.inBounds(
      toAnyComponents(this.cmps),
      this.operand(dimensions),
      this.operand(positions)
    );
  }

  /**
   * Transforms this vector by a matrix, treating it as a row vector (v * M)
   * @param {Matrix<N, O>} matrix Matrix to transform by
   * @returns {Vector<O>} The transformed vector
   */
  transform<O extends number | undefined>(matrix: Matrix<N, O>): Vector<O> {
    const result: AnyComponents = vector.transform(
      toAnyComponents(this.cmps),
      matrix.toArray()
    );
    return Vector.create(...result) as unknown as Vector<O>;
  }

  /**
   * Computes the outer product of this vector and another
   * @param {Vector<M>} other Vector to compute the outer product with
   * @returns {Matrix<N, M>} The resulting outer product matrix
   */
  outer<M extends number | undefined>(other: Vector<M>): Matrix<N, M> {
    const rows = vector.outer(
      toAnyComponents(this.cmps),
      other.toArray()
    ) as AnyRows<undefined>;
    return Matrix.create(...rows) as unknown as Matrix<N, M>;
  }

  /**
   * Converts this vector into a single-row or single-column matrix
   * @param {("row"|"column")} orientation Whether to lay the vector out as a row or column
   * @returns {(Matrix<1, N>|Matrix<N, 1>)} The created matrix
   */
  toMatrix(orientation?: "row"): Matrix<1, N>;
  toMatrix(orientation: "column"): Matrix<N, 1>;
  toMatrix(orientation: "row" | "column" = "row"): Matrix<1, N> | Matrix<N, 1> {
    return orientation === "row"
      ? Matrix.fromVector(this, "row")
      : Matrix.fromVector(this, "column");
  }

  [Symbol.isConcatSpreadable] = true;

  [Symbol.iterator] = (): Iterator<number> => {
    const cmps = toAnyComponents(this.cmps);
    return (function* () {
      for (const cmp of cmps) yield cmp;
    })();
  };

  get [Symbol.toStringTag]() {
    return `Vector<${toAnyComponents(this.cmps).length}>`;
  }
}
