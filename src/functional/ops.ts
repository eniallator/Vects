import { pipeable } from "niall-utils/functional";

import {
  componentAccessor,
  mapNumeric,
  type DataFor,
  type NumericArg,
  type NumericArgOf,
  type NumericArray,
  type SameShape,
} from "./numericArray.ts";
import {
  mapMatrix,
  matrixAccessor,
  type MatrixArg,
  type MatrixArgOf,
  type MatrixDataFor,
  type NumericMatrix,
  type SameMatrixShape,
} from "./numericMatrix.ts";

/**
 * A pipeable component-wise operation: `op(array, arg)` or `op(arg)(array)`. The array's type is kept,
 * so a `Float32Array` stays a `Float32Array` and a tuple keeps its length.
 */
export interface ElementwiseOp {
  <const A extends NumericArray>(
    data: A,
    arg: NumericArgOf<NoInfer<A>["length"]>
  ): SameShape<A>;
  <const B extends NumericArg>(
    arg: B
  ): <const A extends DataFor<B>>(data: A) => SameShape<A>;
}

/** A pipeable operation that reduces an array and an operand to one number: `op(array, arg)` or `op(arg)(array)`. */
export interface MeasureOp {
  <const A extends NumericArray>(
    data: A,
    arg: NumericArgOf<NoInfer<A>["length"]>
  ): number;
  <const B extends NumericArg>(arg: B): (data: DataFor<B>) => number;
}

/** A pipeable operation taking one plain number: `op(array, n)` or `op(n)(array)`. */
export interface NumberOp {
  <const A extends NumericArray>(data: A, n: number): SameShape<A>;
  (n: number): <const A extends NumericArray>(data: A) => SameShape<A>;
}

/**
 * A pipeable cell-wise operation on a matrix: `op(matrix, arg)` or `op(arg)(matrix)`. Every row of the
 * matrix keeps its own kind of array.
 */
export interface MatrixElementwiseOp {
  <const M extends NumericMatrix>(
    data: M,
    arg: MatrixArgOf<NoInfer<M>["length"], NoInfer<M>[number]["length"]>
  ): SameMatrixShape<M>;
  <const B extends MatrixArg>(
    arg: B
  ): <const M extends MatrixDataFor<B>>(data: M) => SameMatrixShape<M>;
}

/**
 * Builds a {@link MatrixElementwiseOp} from a function of one cell and the matching operand cell.
 * Data-first calls are told apart from data-last ones by argument count (`pipeable`'s default).
 */
export const matrixElementwise = (
  operation: (cell: number, arg: number) => number
): MatrixElementwiseOp =>
  pipeable<MatrixElementwiseOp>((data: NumericMatrix, arg: MatrixArg) => {
    const argAt = matrixAccessor(data, arg);
    return mapMatrix(data, (cell, row, column) =>
      operation(cell, argAt(row, column))
    );
  });

/**
 * Builds an {@link ElementwiseOp} from a function of one component and the matching operand component.
 * A number operand is used for every component, an array operand must be the same size as the input.
 * Data-first calls are told apart from data-last ones by argument count (`pipeable`'s default).
 */
export const elementwise = (
  operation: (component: number, arg: number) => number
): ElementwiseOp =>
  pipeable<ElementwiseOp>((data: NumericArray, arg: NumericArg) => {
    const argAt = componentAccessor(data.length, arg);
    return mapNumeric(data, (component, index) =>
      operation(component, argAt(index))
    );
  });
