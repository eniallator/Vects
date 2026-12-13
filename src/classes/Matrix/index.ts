import { isNumber } from "deep-guards";
import { raise } from "niall-utils";

import * as matrix from "../../functional/matrix.ts";
import type { MatrixArg as OperandArg } from "../../functional/numericMatrix.ts";
import type { MatrixElementwiseOp } from "../../functional/ops.ts";
import type { AddOpts, AnyComponents, MaxSize } from "../tensor/types.ts";
import { toNumericArg } from "../Vector/helpers.ts";
import { Vector } from "../Vector/index.ts";
import type { VectorArg } from "../Vector/types.ts";
import { isAnyRows, toMatrixComponents } from "./helpers.ts";
import type {
  AnyRows,
  MatrixArg,
  MatrixCallback,
  MatrixComponents,
  MatrixReduceCallback,
} from "./types.ts";

type CapSquareOp<
  R extends number | undefined,
  C extends number | undefined,
> = MaxSize<
  typeof matrix.SQUARE_OP_CAP,
  R extends C ? (C extends R ? R : never) : never
>;

export class Matrix<
  R extends number | undefined = undefined,
  C extends number | undefined = undefined,
> {
  private rows: MatrixComponents<R, C>;

  private constructor(rows: MatrixComponents<R, C>) {
    this.rows = rows;
  }

  /** Turns an argument of any accepted kind into what the functional operations take. */
  private operand(arg: MatrixArg<R, C>): OperandArg {
    return arg instanceof Matrix || arg instanceof Vector ? arg.toArray() : arg;
  }

  private assign(rows: AnyRows<undefined>): this {
    this.rows = rows as MatrixComponents<R, C>;
    return this;
  }

  private applyOperation(
    operation: MatrixElementwiseOp,
    args: MatrixArg<R, C>[]
  ): this {
    return this.assign(
      args.reduce<AnyRows<undefined>>(
        (rows, arg) => operation(rows, this.operand(arg)),
        toMatrixComponents(this.rows)
      )
    );
  }

  /**
   * Matrix class with as many operations as apply from Vector, plus linear algebra
   * @param {AnyRows<undefined>} rows The rows of the matrix, each of the same length.
   */
  static create<const A extends AnyRows<undefined>>(
    ...rows: A
  ): Matrix<A["length"], A[number]["length"]> {
    return isAnyRows(rows)
      ? new Matrix(rows as MatrixComponents<A["length"], A[number]["length"]>)
      : raise(new Error(`Unknown matrix rows ${JSON.stringify(rows)}`));
  }

  /**
   * Creates a new matrix filled with a given value
   * @param {number} rows How many rows the matrix should have
   * @param {number} cols How many columns the matrix should have
   * @param {number} value Value to fill the matrix with
   * @returns {Matrix<R, C>} The created matrix
   */
  static fill<R extends number, C extends number>(
    rows: R,
    cols: C,
    value: number
  ): Matrix<R, C> {
    return new Matrix(matrix.fill(rows, cols, value) as MatrixComponents<R, C>);
  }

  /**
   * Creates a new matrix filled with 0s
   * @param {number} rows How many rows the matrix should have
   * @param {number} cols How many columns the matrix should have
   * @returns {Matrix<R, C>} The created matrix
   */
  static zero<R extends number, C extends number>(
    rows: R,
    cols: C
  ): Matrix<R, C> {
    return new Matrix(matrix.zero(rows, cols) as MatrixComponents<R, C>);
  }

  /**
   * Creates a new matrix filled with 1s
   * @param {number} rows How many rows the matrix should have
   * @param {number} cols How many columns the matrix should have
   * @returns {Matrix<R, C>} The created matrix
   */
  static one<R extends number, C extends number>(
    rows: R,
    cols: C
  ): Matrix<R, C> {
    return new Matrix(matrix.one(rows, cols) as MatrixComponents<R, C>);
  }

  /**
   * Creates a square identity matrix of the given size
   * @param {number} size How many rows/columns the matrix should have
   * @returns {Matrix<N, N>} The identity matrix
   */
  static identity<N extends number>(size: N): Matrix<N, N> {
    return new Matrix(matrix.identity(size) as MatrixComponents<N, N>);
  }

  /**
   * Returns a random matrix with Frobenius norm 1
   * @param {number} rows Number of rows to return
   * @param {number} cols Number of columns to return
   * @returns {Matrix<R, C>} Random normalised matrix.
   */
  static randomNormalised<R extends number, C extends number>(
    rows: R,
    cols: C
  ): Matrix<R, C> {
    return new Matrix(
      matrix.randomNormalised(rows, cols) as MatrixComponents<R, C>
    );
  }

  /**
   * Parses a string and tries to make a matrix out of it
   * @param {string} str Matrix string in the format of "Matrix<R,C>[[row1...],[row2...]]"
   * @returns {(Matrix | undefined)} The parsed matrix if it's valid, otherwise undefined.
   */
  static parseString(str: string): Matrix | undefined {
    const match = /^Matrix<\d+,\d+>\[(?<body>.*)\]$/.exec(str);
    const body = match?.groups?.body;
    if (body == null) return undefined;
    const rows = body
      .split("],[")
      .map(part => part.replace(/^\[|\]$/g, ""))
      .map(part => part.split(",").map(cmp => Number(cmp.trim())));
    return isAnyRows(rows) ? new Matrix(rows) : undefined;
  }

  /**
   * Builds a matrix from a set of row vectors
   * @param {...Vector<C>} rows Vectors to use as this matrix's rows
   * @returns {Matrix<R, C>} The created matrix
   */
  static fromRows<const V extends readonly Vector<any>[]>(
    ...rows: V
  ): Matrix<V["length"], V extends readonly Vector<infer C>[] ? C : never> {
    return new Matrix(
      rows.map(row => row.toArray()) as MatrixComponents<
        V["length"],
        V extends readonly Vector<infer C>[] ? C : never
      >
    );
  }

  /**
   * Builds a matrix from a set of column vectors
   * @param {...Vector<R>} cols Vectors to use as this matrix's columns
   * @returns {Matrix<R, C>} The created matrix
   */
  static fromColumns<const V extends readonly Vector<any>[]>(
    ...cols: V
  ): Matrix<V extends readonly Vector<infer R>[] ? R : never, V["length"]> {
    const raw = matrix.transpose(cols.map(col => col.toArray()));
    return new Matrix(
      raw as MatrixComponents<
        V extends readonly Vector<infer R>[] ? R : never,
        V["length"]
      >
    );
  }

  /**
   * Builds a single-row or single-column matrix from a vector
   * @param {Vector<N>} vector Vector to convert
   * @param {("row"|"column")} orientation Whether to lay the vector out as a row or column
   * @returns {(Matrix<1, N> | Matrix<N, 1>)} The created matrix
   */
  static fromVector<N extends number | undefined>(
    vector: Vector<N>,
    orientation?: "row"
  ): Matrix<1, N>;
  static fromVector<N extends number | undefined>(
    vector: Vector<N>,
    orientation: "column"
  ): Matrix<N, 1>;
  static fromVector<N extends number | undefined>(
    vector: Vector<N>,
    orientation: "row" | "column" = "row"
  ): Matrix<1, N> | Matrix<N, 1> {
    const cmps = vector.toArray() as AnyComponents;
    return orientation === "row"
      ? new Matrix<1, N>(
          matrix.fromVector(cmps, "row") as MatrixComponents<1, N>
        )
      : new Matrix<N, 1>(
          matrix.fromVector(cmps, "column") as MatrixComponents<N, 1>
        );
  }

  /**
   * Builds a rotation matrix that rotates within the plane spanned by two axes
   * @param {number} size Number of dimensions of the resulting square matrix
   * @param {number} axis1 First axis of the rotation plane
   * @param {number} axis2 Second axis of the rotation plane
   * @param {number} angle Angle to rotate by
   * @returns {Matrix<N, N>} The rotation matrix
   */
  static rotationInPlane<N extends number>(
    size: N,
    axis1: number,
    axis2: number,
    angle: number
  ): Matrix<N, N> {
    return new Matrix(
      matrix.rotationInPlane(size, axis1, axis2, angle) as MatrixComponents<
        N,
        N
      >
    );
  }

  /**
   * Builds a 2D rotation matrix
   * @param {number} angle Angle to rotate by
   * @returns {Matrix<2, 2>} The rotation matrix
   */
  static rotation2D(angle: number): Matrix<2, 2> {
    return new Matrix(matrix.rotation2D(angle));
  }

  /**
   * Builds a 3D rotation matrix about an arbitrary axis, using Rodrigues' formula
   * @param {VectorArg<3>} axis Axis to rotate about
   * @param {number} angle Angle to rotate by
   * @returns {Matrix<3, 3>} The rotation matrix
   */
  static rotation3D(axis: VectorArg<3>, angle: number): Matrix<3, 3> {
    return new Matrix(matrix.rotation3D(toNumericArg(3, axis), angle));
  }

  /**
   * Converts this matrix to a string in the format: "Matrix<R,C>[[row1...],[row2...]]"
   * @param {number} digits optional precision to format the components to
   * @returns {string} the formatted string
   */
  toString(digits?: number): string {
    const rows = toMatrixComponents(this.rows);
    const rowsStr = rows
      .map(
        row =>
          `[${row
            .map(cmp => (digits != null ? cmp.toFixed(digits) : cmp.toString()))
            .join(", ")}]`
      )
      .join(",");
    return `Matrix<${rows.length},${rows[0].length}>[${rowsStr}]`;
  }

  /**
   * Adds the current cells with given operand(s)
   * @param  {...MatrixArg<R, C>} args If given a number, all cells are added with this. If given a Matrix, the add operation is cell-wise. A Vector<C>/Vector<R> broadcasts across rows/columns.
   * @returns {this} this
   */
  add(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.add, args);
  }

  /**
   * Subtracts given operand(s) from the current cells
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  sub(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.sub, args);
  }

  /**
   * Multiplies the current cells by given operand(s), cell-wise
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  multiply(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.multiply, args);
  }

  /**
   * Divides the current cells by the given operand(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  divide(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.divide, args);
  }

  /**
   * Raises the current cells to given power(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  pow(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.pow, args);
  }

  /**
   * Computes the signed modulus of the current cells and the given operand(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  mod(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.mod, args);
  }

  /**
   * Computes the positive modulus of the current cells and the given operand(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  positiveMod(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(matrix.positiveMod, args);
  }

  /**
   * Linear interpolation between this matrix and a given other matrix
   * @param {number} t Between 0 and 1, where 0 is this current matrix and 1 is the supplied other matrix
   * @param {MatrixArg<R, C>} arg Matrix/number to interpolate to
   * @returns {this} this
   */
  lerp(t: number, arg: MatrixArg<R, C>): this {
    return this.assign(
      matrix.lerp(toMatrixComponents(this.rows), t, this.operand(arg))
    );
  }

  /**
   * Sets this matrix's cells to the min between the incoming arg and this matrix's cells
   * @param {MatrixArg<R, C>} arg See add()
   * @returns {this} this
   */
  min(arg: MatrixArg<R, C>): this {
    return this.applyOperation(matrix.min, [arg]);
  }

  /**
   * Sets this matrix's cells to the max between the incoming arg and this matrix's cells
   * @param {MatrixArg<R, C>} arg See add()
   * @returns {this} this
   */
  max(arg: MatrixArg<R, C>): this {
    return this.applyOperation(matrix.max, [arg]);
  }

  /**
   * Clamps this matrix's cells between the given min and max
   * @param {MatrixArg<R, C>} min See add()
   * @param {MatrixArg<R, C>} max See add()
   * @returns {this} this
   */
  clamp(min: MatrixArg<R, C>, max: MatrixArg<R, C>): this {
    return this.assign(
      matrix.clamp(
        toMatrixComponents(this.rows),
        this.operand(min),
        this.operand(max)
      )
    );
  }

  /**
   * Compute sum of all cells
   * @returns {number}
   */
  sum(): number {
    return matrix.sum(toMatrixComponents(this.rows));
  }

  /**
   * Sets each cell of this matrix to it's absolute value
   * @returns {this} this
   */
  abs(): this {
    return this.assign(matrix.abs(toMatrixComponents(this.rows)));
  }

  /**
   * Floors each cell
   * @returns {this} this
   */
  floor(): this {
    return this.assign(matrix.floor(toMatrixComponents(this.rows)));
  }

  /**
   * Ceils each cell
   * @returns {this} this
   */
  ceil(): this {
    return this.assign(matrix.ceil(toMatrixComponents(this.rows)));
  }

  /**
   * Rounds each cell
   * @param {number} numDigits Digits to round to
   * @returns {this} this
   */
  round(numDigits: number = 0): this {
    return this.assign(matrix.round(toMatrixComponents(this.rows), numDigits));
  }

  /**
   * Returns the min of the cells, whichever cell is smaller
   * @returns {number} the value of the smaller cell
   */
  getMin(): number {
    return matrix.getMin(toMatrixComponents(this.rows));
  }

  /**
   * Returns the max of the cells, whichever cell is bigger
   * @returns {number} the value of the bigger cell
   */
  getMax(): number {
    return matrix.getMax(toMatrixComponents(this.rows));
  }

  /**
   * Get the sign of each cell in this matrix
   * @returns {Matrix<R, C>} The signs of this matrix where the cell will be 1 if >= 0, otherwise -1
   */
  getSign(): Matrix<R, C> {
    return new Matrix(
      matrix.getSign(toMatrixComponents(this.rows)) as MatrixComponents<R, C>
    );
  }

  /**
   * Copies this matrix into a duplicate
   * @returns {Matrix<R, C>} Duplicated version of this matrix
   */
  copy(): Matrix<R, C> {
    return new Matrix(
      toMatrixComponents(this.rows).map(row => [...row]) as MatrixComponents<
        R,
        C
      >
    );
  }

  /**
   * The number of rows in this matrix
   * @returns {number}
   */
  rowSize(): number {
    return toMatrixComponents(this.rows).length;
  }

  /**
   * The number of columns in this matrix
   * @returns {number}
   */
  columnSize(): number {
    return toMatrixComponents(this.rows)[0].length;
  }

  /**
   * Gets a row of this matrix as a Vector
   * @param {number} index Row index
   * @returns {Vector<C>}
   */
  row(index: number): Vector<C> {
    const row: AnyComponents = matrix.row(toMatrixComponents(this.rows), index);
    return Vector.create(...row) as unknown as Vector<C>;
  }

  /**
   * Gets a column of this matrix as a Vector
   * @param {number} index Column index
   * @returns {Vector<R>}
   */
  column(index: number): Vector<R> {
    const col: AnyComponents = matrix.column(
      toMatrixComponents(this.rows),
      index
    );
    return Vector.create(...col) as unknown as Vector<R>;
  }

  /**
   * Overwrites a row of this matrix in place
   * @param {number} index Row index
   * @param {(Vector<C>|number)} row New row, or a number to fill the row with
   * @returns {this} this
   */
  setRow(index: number, row: Vector<C> | number): this {
    return this.assign(
      matrix.setRow(
        toMatrixComponents(this.rows),
        index,
        isNumber(row) ? row : row.toArray()
      )
    );
  }

  /**
   * Overwrites a column of this matrix in place
   * @param {number} index Column index
   * @param {(Vector<R>|number)} col New column, or a number to fill the column with
   * @returns {this} this
   */
  setColumn(index: number, col: Vector<R> | number): this {
    return this.assign(
      matrix.setColumn(
        toMatrixComponents(this.rows),
        index,
        isNumber(col) ? col : col.toArray()
      )
    );
  }

  /**
   * Get the value of a cell at a specified row/column
   * @param {number} row
   * @param {number} col
   * @returns {number}
   */
  valueOf(row: number, col: number): number {
    return matrix.valueAt(toMatrixComponents(this.rows), row, col);
  }

  /**
   * Copies this matrix, and overwrites the value at the provided row/column, with the given value
   * @param {number} row Row to overwrite at
   * @param {number} col Column to overwrite at
   * @param {number} value New value to set
   * @returns {Matrix<R, C>} The new Matrix
   */
  with(row: number, col: number, value: number): Matrix<R, C> {
    return new Matrix(
      matrix.with(
        toMatrixComponents(this.rows),
        row,
        col,
        value
      ) as MatrixComponents<R, C>
    );
  }

  /**
   * Calls array.forEach on the cells of this matrix
   * @param {Function} callback Function to run for each cell
   * @param {unknown} thisArg Optional this argument
   */
  forEach(
    callback: MatrixCallback<void, MatrixComponents<R, C>>,
    thisArg?: unknown
  ): void {
    const fn = callback as MatrixCallback<void>;
    const rows = toMatrixComponents(this.rows) as number[][];
    rows.forEach((row, r) =>
      row.forEach((cmp, c) => fn.call(thisArg, cmp, r, c, rows))
    );
  }

  /**
   * Calls array.map on the cells of this matrix
   * @param {Function} mapper Function to run for each cell
   * @param {unknown} thisArg Optional this argument
   */
  map(
    mapper: MatrixCallback<number, MatrixComponents<R, C>>,
    thisArg?: unknown
  ): Matrix<R, C> {
    const fn = mapper as MatrixCallback<number>;
    const rows = toMatrixComponents(this.rows) as number[][];
    return new Matrix(
      rows.map((row, r) =>
        row.map((cmp, c) => fn.call(thisArg, cmp, r, c, rows))
      ) as MatrixComponents<R, C>
    );
  }

  /**
   * Calls array.reduce on the cells of this matrix
   * @param {Function} reductionFn Function to run for each cell
   * @param {number} initialValue Optional initial value
   */
  reduce(
    reductionFn: MatrixReduceCallback<number, MatrixComponents<R, C>>,
    initialValue?: number
  ): number {
    const fn = reductionFn as MatrixReduceCallback<number>;
    const rows = toMatrixComponents(this.rows);
    return rows.reduce(
      (rowsAcc, row, r) =>
        row.reduce(
          (acc, cmp, c) => (!r && !c ? cmp : fn(acc, cmp, r, c, rows)),
          rowsAcc
        ),
      initialValue ?? rows[0][0]
    );
  }

  /**
   * Concatenates this matrix's rows with another matrix's rows
   * @param {Matrix<O, C>} other The other matrix
   * @returns A new matrix containing this matrix's rows followed by the other matrix's rows
   */
  concatRows<O extends number | undefined>(
    other: Matrix<O, C>
  ): Matrix<AddOpts<R, O>, C> {
    const rows = matrix.concatRows(
      toMatrixComponents(this.rows),
      toMatrixComponents(other.rows)
    );
    return new Matrix(rows as MatrixComponents<AddOpts<R, O>, C>);
  }

  /**
   * Concatenates this matrix's columns with another matrix's columns
   * @param {Matrix<R, O>} other The other matrix
   * @returns A new matrix containing this matrix's columns followed by the other matrix's columns
   */
  concatColumns<O extends number | undefined>(
    other: Matrix<R, O>
  ): Matrix<R, AddOpts<C, O>> {
    const rows = matrix.concatColumns(
      toMatrixComponents(this.rows),
      toMatrixComponents(other.rows)
    );
    return new Matrix(rows as MatrixComponents<R, AddOpts<C, O>>);
  }

  /**
   * Determines whether all cells of this matrix pass a specified test
   * @param {Function} predicate function to run for each cell
   * @returns {boolean} true if all cells pass, false otherwise
   */
  every(predicate: MatrixCallback<boolean, MatrixComponents<R, C>>): boolean {
    const fn = predicate as MatrixCallback<boolean>;
    const rows = toMatrixComponents(this.rows) as number[][];
    return rows.every((row, r) => row.every((cmp, c) => fn(cmp, r, c, rows)));
  }

  /**
   * Determines whether any of the cells in this matrix pass a specified test
   * @param {Function} predicate function to run for each cell
   * @returns {boolean} true if some of the cells pass, false otherwise
   */
  some(predicate: MatrixCallback<boolean, MatrixComponents<R, C>>): boolean {
    const fn = predicate as MatrixCallback<boolean>;
    const rows = toMatrixComponents(this.rows) as number[][];
    return rows.some((row, r) => row.some((cmp, c) => fn(cmp, r, c, rows)));
  }

  /**
   * Tests if a given number is in this matrix
   * @param {number} cmp the number to check
   * @returns {boolean} true if the cmp is inside the matrix, false otherwise
   */
  includes(cmp: number): boolean {
    return toMatrixComponents(this.rows).some(row => row.includes(cmp));
  }

  /**
   * Converts this matrix to a 2D array
   * @returns {number[][]} This matrix's rows as a 2D array
   */
  toArray(): number[][] {
    return toMatrixComponents(this.rows).map(row => [...row]);
  }

  /**
   * Guard function used to narrow a parsed Matrix
   * @param {number} rows the row count to narrow to
   * @param {number} cols the column count to narrow to
   * @returns {boolean} true if this matrix's shape matches, false otherwise
   */
  isSize(rows: number, cols: number): boolean {
    const currentRows = toMatrixComponents(this.rows);
    return currentRows.length === rows && currentRows[0].length === cols;
  }

  /**
   * Tests if this matrix and another have equal shape and cells
   * @param {...[Matrix] | AnyRows<undefined>} other Matrix or rows given as arguments
   * @returns {boolean} If they are equal
   */
  // oxlint-disable-next-line typescript/no-explicit-any
  equals(...other: readonly [Matrix<any, any>] | AnyRows<undefined>): boolean {
    const otherRows =
      other[0] instanceof Matrix
        ? toMatrixComponents(other[0].rows)
        : (other as AnyRows<number | undefined>);
    return matrix.equals(toMatrixComponents(this.rows), otherRows);
  }

  /**
   * Whether this matrix has an equal number of rows and columns
   * @returns {boolean}
   */
  isSquare(): boolean {
    return matrix.isSquare(toMatrixComponents(this.rows));
  }

  /**
   * Transposes this matrix
   * @returns {Matrix<C, R>} The transposed matrix
   */
  transpose(): Matrix<C, R> {
    return new Matrix(
      matrix.transpose(toMatrixComponents(this.rows)) as MatrixComponents<C, R>
    );
  }

  /**
   * Computes the true matrix product of this matrix and another
   * @param {Matrix<C, O>} other The other matrix
   * @returns {Matrix<R, O>} The resulting matrix product
   */
  product<O extends number | undefined>(other: Matrix<C, O>): Matrix<R, O> {
    const result = matrix.product(
      toMatrixComponents(this.rows),
      toMatrixComponents(other.rows)
    );
    return new Matrix(result as MatrixComponents<R, O>);
  }

  /**
   * Transforms a given vector by this matrix (M * v)
   * @param {Vector<C>} vector Vector to transform
   * @returns {Vector<R>} The transformed vector
   */
  transform(vector: Vector<C>): Vector<R> {
    const result: AnyComponents = matrix.transform(
      toMatrixComponents(this.rows),
      vector.toArray()
    );
    return Vector.create(...result) as unknown as Vector<R>;
  }

  /**
   * Sum of this matrix's diagonal cells
   * @type {Matrix<N, N>}
   * @returns {number}
   */
  trace(this: Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>>): number {
    return matrix.trace(toMatrixComponents(this.rows));
  }

  /**
   * Determinant of this matrix, computed via cofactor expansion
   * @type {Matrix<N, N>}
   * @returns {number}
   */
  determinant(this: Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>>): number {
    return matrix.determinant(toMatrixComponents(this.rows));
  }

  /**
   * Inverse of this matrix, computed via the classical adjoint method
   * @type {Matrix<N, N>}
   * @returns {Matrix<N, N>} The inverted matrix
   */
  inverse(
    this: Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>>
  ): Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>> {
    return new Matrix(
      matrix.inverse(toMatrixComponents(this.rows)) as MatrixComponents<
        CapSquareOp<R, C>,
        CapSquareOp<R, C>
      >
    );
  }

  [Symbol.iterator] = (): Iterator<Vector<C>> => {
    const rows = toMatrixComponents(this.rows);
    return (function* () {
      for (const row of rows)
        yield Vector.create(...row) as unknown as Vector<C>;
    })();
  };

  get [Symbol.toStringTag]() {
    const rows = toMatrixComponents(this.rows);
    return `Matrix<${rows.length},${rows[0].length}>`;
  }
}
