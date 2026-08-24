import { isNumber } from "deep-guards";
import { clamp, positiveMod, raise } from "niall-utils";

import { outOfBounds } from "../tensor/error.ts";
import type {
  AddOpts,
  AnyComponents,
  Components,
  MaxSize,
} from "../tensor/types.ts";
import { resolveVectorAccessor } from "../Vector/helpers.ts";
import { Vector } from "../Vector/index.ts";
import type { VectorArg } from "../Vector/types.ts";
import { incompatibleMatrix, singularMatrix } from "./error.ts";
import {
  isAnyRows,
  resolveMatrixAccessor,
  toMatrixComponents,
} from "./helpers.ts";
import type {
  AnyRows,
  MatrixArg,
  MatrixCallback,
  MatrixComponents,
  MatrixReduceCallback,
} from "./types.ts";

const SQUARE_OP_CAP = 4;
type CapSquareOp<
  R extends number | undefined,
  C extends number | undefined,
> = MaxSize<
  typeof SQUARE_OP_CAP,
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

  private static determinantOf(rows: number[][]): number {
    const n = rows.length;
    if (n === 0) return 1;
    if (n === 1) return (rows[0] as number[])[0] as number;
    if (n === 2) {
      const [[a, b], [c, d]] = rows as [number[], number[]];
      return (a as number) * (d as number) - (b as number) * (c as number);
    }
    return (rows[0] as number[]).reduce((acc, value, col) => {
      const minor = rows.slice(1).map(row => row.filter((_, c) => c !== col));
      const sign = col % 2 === 0 ? 1 : -1;
      return acc + sign * value * Matrix.determinantOf(minor);
    }, 0);
  }

  private argAccessor(
    arg: MatrixArg<R, C>
  ): (row: number, col: number) => number {
    const rows = toMatrixComponents(this.rows);
    return resolveMatrixAccessor(rows.length, rows[0].length, arg);
  }

  private applyOperation(
    operation: (cmp: number, arg: number) => number,
    args: MatrixArg<R, C>[]
  ): this {
    this.rows = args.reduce((rows, arg) => {
      const argAt = this.argAccessor(arg);
      return rows.map((row, r) =>
        row.map((cmp, c) => operation(cmp, argAt(r, c)))
      ) as AnyRows<C>;
    }, toMatrixComponents(this.rows)) as MatrixComponents<R, C>;
    return this;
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
    return new Matrix(
      Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => value)
      ) as MatrixComponents<R, C>
    );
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
    return new Matrix(
      Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => 0)
      ) as MatrixComponents<R, C>
    );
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
    return new Matrix(
      Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => 1)
      ) as MatrixComponents<R, C>
    );
  }

  /**
   * Creates a square identity matrix of the given size
   * @param {number} size How many rows/columns the matrix should have
   * @returns {Matrix<N, N>} The identity matrix
   */
  static identity<N extends number>(size: N): Matrix<N, N> {
    return new Matrix(
      Array.from({ length: size }, (_, r) =>
        Array.from({ length: size }, (_, c) => (r === c ? 1 : 0))
      ) as MatrixComponents<N, N>
    );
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
    const raw = Array.from({ length: rows }, () =>
      Array.from({ length: cols }, () => Math.random() - 0.5)
    );
    const frobeniusNorm = Math.hypot(...raw.flat());
    return new Matrix(
      raw.map(row => row.map(cmp => cmp / frobeniusNorm)) as MatrixComponents<
        R,
        C
      >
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
    const colArrays = cols.map(col => col.toArray());
    const raw = Array.from({ length: colArrays[0]?.length ?? 0 }, (_, r) =>
      colArrays.map(col => col[r])
    );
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
      ? new Matrix<1, N>([cmps] as MatrixComponents<1, N>)
      : new Matrix<N, 1>(cmps.map(cmp => [cmp]) as MatrixComponents<N, 1>);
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
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const rows = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => {
        if (r === axis1 && c === axis1) return cos;
        if (r === axis1 && c === axis2) return -sin;
        if (r === axis2 && c === axis1) return sin;
        if (r === axis2 && c === axis2) return cos;
        return r === c ? 1 : 0;
      })
    );
    return new Matrix(rows as MatrixComponents<N, N>);
  }

  /**
   * Builds a 2D rotation matrix
   * @param {number} angle Angle to rotate by
   * @returns {Matrix<2, 2>} The rotation matrix
   */
  static rotation2D(angle: number): Matrix<2, 2> {
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    return new Matrix([
      [cos, -sin],
      [sin, cos],
    ] as MatrixComponents<2, 2>);
  }

  /**
   * Builds a 3D rotation matrix about an arbitrary axis, using Rodrigues' formula
   * @param {VectorArg<3>} axis Axis to rotate about
   * @param {number} angle Angle to rotate by
   * @returns {Matrix<3, 3>} The rotation matrix
   */
  static rotation3D(axis: VectorArg<3>, angle: number): Matrix<3, 3> {
    const axisAt = resolveVectorAccessor(3, axis);
    const magnitude = Math.hypot(axisAt(0), axisAt(1), axisAt(2));
    const [x, y, z] = [
      axisAt(0) / magnitude,
      axisAt(1) / magnitude,
      axisAt(2) / magnitude,
    ];
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const t = 1 - cos;
    return new Matrix([
      [t * x * x + cos, t * x * y - sin * z, t * x * z + sin * y],
      [t * x * y + sin * z, t * y * y + cos, t * y * z - sin * x],
      [t * x * z - sin * y, t * y * z + sin * x, t * z * z + cos],
    ] as MatrixComponents<3, 3>);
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
    return this.applyOperation((cmp, arg) => cmp + arg, args);
  }

  /**
   * Subtracts given operand(s) from the current cells
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  sub(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation((cmp, arg) => cmp - arg, args);
  }

  /**
   * Multiplies the current cells by given operand(s), cell-wise
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  multiply(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation((cmp, arg) => cmp * arg, args);
  }

  /**
   * Divides the current cells by the given operand(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  divide(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation((cmp, arg) => cmp / arg, args);
  }

  /**
   * Raises the current cells to given power(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  pow(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation((cmp, arg) => cmp ** arg, args);
  }

  /**
   * Computes the signed modulus of the current cells and the given operand(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  mod(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation((cmp, arg) => cmp % arg, args);
  }

  /**
   * Computes the positive modulus of the current cells and the given operand(s)
   * @param  {...MatrixArg<R, C>} args See add()
   * @returns {this} this
   */
  positiveMod(...args: MatrixArg<R, C>[]): this {
    return this.applyOperation(positiveMod, args);
  }

  /**
   * Linear interpolation between this matrix and a given other matrix
   * @param {number} t Between 0 and 1, where 0 is this current matrix and 1 is the supplied other matrix
   * @param {MatrixArg<R, C>} arg Matrix/number to interpolate to
   * @returns {this} this
   */
  lerp(t: number, arg: MatrixArg<R, C>): this {
    return this.applyOperation((cmp, arg) => cmp - (cmp - arg) * t, [arg]);
  }

  /**
   * Sets this matrix's cells to the min between the incoming arg and this matrix's cells
   * @param {MatrixArg<R, C>} arg See add()
   * @returns {this} this
   */
  min(arg: MatrixArg<R, C>): this {
    return this.applyOperation(Math.min, [arg]);
  }

  /**
   * Sets this matrix's cells to the max between the incoming arg and this matrix's cells
   * @param {MatrixArg<R, C>} arg See add()
   * @returns {this} this
   */
  max(arg: MatrixArg<R, C>): this {
    return this.applyOperation(Math.max, [arg]);
  }

  /**
   * Clamps this matrix's cells between the given min and max
   * @param {MatrixArg<R, C>} min See add()
   * @param {MatrixArg<R, C>} max See add()
   * @returns {this} this
   */
  clamp(min: MatrixArg<R, C>, max: MatrixArg<R, C>): this {
    const minAt = this.argAccessor(min);
    const maxAt = this.argAccessor(max);
    this.rows = toMatrixComponents(this.rows).map((row, r) =>
      row.map((n, c) => clamp(n, minAt(r, c), maxAt(r, c)))
    ) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Compute sum of all cells
   * @returns {number}
   */
  sum(): number {
    return toMatrixComponents(this.rows)
      .flat()
      .reduce((a, b) => a + b);
  }

  /**
   * Sets each cell of this matrix to it's absolute value
   * @returns {this} this
   */
  abs(): this {
    this.rows = toMatrixComponents(this.rows).map(row =>
      row.map(Math.abs)
    ) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Floors each cell
   * @returns {this} this
   */
  floor(): this {
    this.rows = toMatrixComponents(this.rows).map(row =>
      row.map(Math.floor)
    ) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Ceils each cell
   * @returns {this} this
   */
  ceil(): this {
    this.rows = toMatrixComponents(this.rows).map(row =>
      row.map(Math.ceil)
    ) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Rounds each cell
   * @param {number} numDigits Digits to round to
   * @returns {this} this
   */
  round(numDigits: number = 0): this {
    const base = 10 ** numDigits;
    this.rows = toMatrixComponents(this.rows).map(row =>
      row.map(cmp => Math.round(cmp * base) / base)
    ) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Returns the min of the cells, whichever cell is smaller
   * @returns {number} the value of the smaller cell
   */
  getMin(): number {
    return Math.min(...toMatrixComponents(this.rows).flat());
  }

  /**
   * Returns the max of the cells, whichever cell is bigger
   * @returns {number} the value of the bigger cell
   */
  getMax(): number {
    return Math.max(...toMatrixComponents(this.rows).flat());
  }

  /**
   * Get the sign of each cell in this matrix
   * @returns {Matrix<R, C>} The signs of this matrix where the cell will be 1 if >= 0, otherwise -1
   */
  getSign(): Matrix<R, C> {
    return new Matrix(
      toMatrixComponents(this.rows).map(row =>
        row.map(Math.sign)
      ) as MatrixComponents<R, C>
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
    const rows = toMatrixComponents(this.rows);
    const row = rows[index] ?? raise(outOfBounds(index, rows.length));
    return Vector.create(...row) as unknown as Vector<C>;
  }

  /**
   * Gets a column of this matrix as a Vector
   * @param {number} index Column index
   * @returns {Vector<R>}
   */
  column(index: number): Vector<R> {
    const rows = toMatrixComponents(this.rows);
    const col = rows.map(
      row => row[index] ?? raise(outOfBounds(index, row.length))
    ) as AnyComponents;
    return Vector.create(...col) as unknown as Vector<R>;
  }

  /**
   * Overwrites a row of this matrix in place
   * @param {number} index Row index
   * @param {(Vector<C>|number)} row New row, or a number to fill the row with
   * @returns {this} this
   */
  setRow(index: number, row: Vector<C> | number): this {
    const rows = toMatrixComponents(this.rows);
    const target = rows[index] ?? raise(outOfBounds(index, rows.length));
    const newRow = isNumber(row)
      ? (new Array(target.length).fill(row) as AnyComponents)
      : row.toArray();
    if (newRow.length !== target.length) {
      throw incompatibleMatrix(rows.length, newRow.length);
    }
    this.rows = rows.with(index, newRow) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Overwrites a column of this matrix in place
   * @param {number} index Column index
   * @param {(Vector<R>|number)} col New column, or a number to fill the column with
   * @returns {this} this
   */
  setColumn(index: number, col: Vector<R> | number): this {
    const rows = toMatrixComponents(this.rows);
    const newCol = isNumber(col)
      ? (new Array(rows.length).fill(col) as AnyComponents)
      : col.toArray();
    if (newCol.length !== rows.length) {
      throw incompatibleMatrix(newCol.length, rows[0].length);
    }
    this.rows = rows.map((row, r) =>
      index < 0 || index >= row.length
        ? raise(outOfBounds(index, row.length))
        : row.with(index, newCol[r] as number)
    ) as MatrixComponents<R, C>;
    return this;
  }

  /**
   * Get the value of a cell at a specified row/column
   * @param {number} row
   * @param {number} col
   * @returns {number}
   */
  valueOf(row: number, col: number): number {
    const rows = toMatrixComponents(this.rows);
    const targetRow = rows[row] ?? raise(outOfBounds(row, rows.length));
    return targetRow[col] ?? raise(outOfBounds(col, targetRow.length));
  }

  /**
   * Copies this matrix, and overwrites the value at the provided row/column, with the given value
   * @param {number} row Row to overwrite at
   * @param {number} col Column to overwrite at
   * @param {number} value New value to set
   * @returns {Matrix<R, C>} The new Matrix
   */
  with(row: number, col: number, value: number): Matrix<R, C> {
    const rows = toMatrixComponents(this.rows);
    const targetRow = rows[row] ?? raise(outOfBounds(row, rows.length));
    return new Matrix(
      rows.with(
        row,
        targetRow.with(col, value) as Components<C>
      ) as MatrixComponents<R, C>
    );
  }

  /**
   * Calls array.forEach on the cells of this matrix
   * @param {Function} callback Function to run for each cell
   * @param {ThisType<unknown>} thisArg Optional this argument
   */
  forEach(
    callback: MatrixCallback<void, MatrixComponents<R, C>>,
    thisArg?: ThisType<unknown>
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
   * @param {ThisType<unknown>} thisArg Optional this argument
   */
  map(
    mapper: MatrixCallback<number, MatrixComponents<R, C>>,
    thisArg?: ThisType<unknown>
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
    let acc = initialValue;
    rows.forEach((row, r) =>
      row.forEach((cmp, c) => {
        acc = acc == null ? cmp : fn(acc, cmp, r, c, rows);
      })
    );
    return acc as number;
  }

  /**
   * Concatenates this matrix's rows with another matrix's rows
   * @param {Matrix<O, C>} other The other matrix
   * @returns A new matrix containing this matrix's rows followed by the other matrix's rows
   */
  concatRows<O extends number | undefined>(
    other: Matrix<O, C>
  ): Matrix<AddOpts<R, O>, C> {
    const rows = toMatrixComponents(this.rows).concat(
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
    const otherRows = toMatrixComponents(other.rows);
    const rows = toMatrixComponents(this.rows).map((row, r) =>
      row.concat(otherRows[r] as AnyComponents)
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
    const rows = toMatrixComponents(this.rows);
    const otherRows =
      other[0] instanceof Matrix
        ? toMatrixComponents(other[0].rows)
        : (other as AnyRows<number | undefined>);
    return (
      rows.length === otherRows.length &&
      rows[0].length === otherRows[0].length &&
      rows.every((row, r) => row.every((cmp, c) => cmp === otherRows[r]?.[c]))
    );
  }

  /**
   * Whether this matrix has an equal number of rows and columns
   * @returns {boolean}
   */
  isSquare(): boolean {
    const rows = toMatrixComponents(this.rows);
    return rows.length === rows[0].length;
  }

  /**
   * Transposes this matrix
   * @returns {Matrix<C, R>} The transposed matrix
   */
  transpose(): Matrix<C, R> {
    const rows = toMatrixComponents(this.rows);
    const cols = rows[0].length;
    const transposed = Array.from({ length: cols }, (_, c) =>
      rows.map(row => row[c] as number)
    );
    return new Matrix(transposed as MatrixComponents<C, R>);
  }

  /**
   * Computes the true matrix product of this matrix and another
   * @param {Matrix<C, O>} other The other matrix
   * @returns {Matrix<R, O>} The resulting matrix product
   */
  product<O extends number | undefined>(other: Matrix<C, O>): Matrix<R, O> {
    const rows = toMatrixComponents(this.rows);
    const otherRows = toMatrixComponents(other.rows);
    const otherCols = otherRows[0].length;
    const result = rows.map(row =>
      Array.from({ length: otherCols }, (_, c) =>
        row.reduce(
          (acc, cmp, k) => acc + cmp * (otherRows[k]?.[c] as number),
          0
        )
      )
    );
    return new Matrix(result as MatrixComponents<R, O>);
  }

  /**
   * Transforms a given vector by this matrix (M * v)
   * @param {Vector<C>} vector Vector to transform
   * @returns {Vector<R>} The transformed vector
   */
  transform(vector: Vector<C>): Vector<R> {
    const rows = toMatrixComponents(this.rows);
    const vectorCmps = vector.toArray() as AnyComponents;
    const result = rows.map(row =>
      row.reduce((acc, cmp, k) => acc + cmp * (vectorCmps[k] as number), 0)
    ) as AnyComponents;
    return Vector.create(...result) as unknown as Vector<R>;
  }

  /**
   * Sum of this matrix's diagonal cells
   * @type {Matrix<N, N>}
   * @returns {number}
   */
  trace(this: Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>>): number {
    const rows = toMatrixComponents(this.rows);
    if (rows.length !== rows[0].length || rows.length > SQUARE_OP_CAP) {
      throw incompatibleMatrix(rows.length, rows[0].length);
    }
    return rows.reduce((acc, row, i) => acc + (row[i] as number), 0);
  }

  /**
   * Determinant of this matrix, computed via cofactor expansion
   * @type {Matrix<N, N>}
   * @returns {number}
   */
  determinant(this: Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>>): number {
    const rows = toMatrixComponents(this.rows);
    if (rows.length !== rows[0].length || rows.length > SQUARE_OP_CAP) {
      throw incompatibleMatrix(rows.length, rows[0].length);
    }
    return Matrix.determinantOf(rows);
  }

  /**
   * Inverse of this matrix, computed via the classical adjoint method
   * @type {Matrix<N, N>}
   * @returns {Matrix<N, N>} The inverted matrix
   */
  inverse(
    this: Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>>
  ): Matrix<CapSquareOp<R, C>, CapSquareOp<R, C>> {
    const rows = toMatrixComponents(this.rows);
    if (rows.length !== rows[0].length || rows.length > SQUARE_OP_CAP) {
      throw incompatibleMatrix(rows.length, rows[0].length);
    }
    const det = Matrix.determinantOf(rows);
    if (det === 0) throw singularMatrix();

    const cofactors = rows.map((row, r) =>
      row.map((_, c) => {
        const minor = rows
          .filter((_, i) => i !== r)
          .map(minorRow => minorRow.filter((_, j) => j !== c));
        const sign = (r + c) % 2 === 0 ? 1 : -1;
        return sign * Matrix.determinantOf(minor);
      })
    );
    const adjugate = Array.from({ length: rows.length }, (_, r) =>
      Array.from({ length: rows.length }, (_, c) => cofactors[c]?.[r] as number)
    );
    return new Matrix(
      adjugate.map(row => row.map(value => value / det)) as MatrixComponents<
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
