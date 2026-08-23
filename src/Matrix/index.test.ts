import { describe, expect, it } from "vitest";

import { Vector } from "../Vector/index.ts";
import { Matrix } from "./index.ts";

describe("Matrix", () => {
  it("create() should create a matrix with correct cells", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    expect(m.toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("create() should throw when given no rows", () => {
    const createWithNoArgs = (): Matrix =>
      (Matrix.create as unknown as () => Matrix)();
    expect(() => createWithNoArgs()).toThrow();
  });

  it("create() should throw when given ragged rows", () => {
    const createRagged = (): Matrix =>
      (Matrix.create as unknown as (...rows: unknown[]) => Matrix)([1, 2], [3]);
    expect(() => createRagged()).toThrow();
  });

  it("fill(), zero(), one() should fill matrices correctly", () => {
    expect(Matrix.fill(2, 2, 7).toArray()).toEqual([
      [7, 7],
      [7, 7],
    ]);
    expect(Matrix.zero(2, 2).toArray()).toEqual([
      [0, 0],
      [0, 0],
    ]);
    expect(Matrix.one(2, 3).toArray()).toEqual([
      [1, 1, 1],
      [1, 1, 1],
    ]);
  });

  it("fill() should create independent rows, not shared references", () => {
    const m = Matrix.fill(2, 2, 0);
    m.setRow(0, Vector.create(9, 9));
    expect(m.toArray()).toEqual([
      [9, 9],
      [0, 0],
    ]);
  });

  it("identity() should create an identity matrix", () => {
    expect(Matrix.identity(3).toArray()).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
  });

  it("randomNormalised() should return a Frobenius-unit matrix", () => {
    const m = Matrix.randomNormalised(3, 4);
    const norm = Math.hypot(...m.toArray().flat());
    expect(Math.abs(norm - 1)).toBeLessThan(1e-10);
  });

  it("parseString() should parse valid strings and return undefined for invalid", () => {
    expect(Matrix.parseString("Matrix<2,2>[[1, 2],[3, 4]]")?.toArray()).toEqual(
      [
        [1, 2],
        [3, 4],
      ]
    );
    expect(Matrix.parseString("bad string")).toBeUndefined();
  });

  it("parseString() should return undefined for well-formed but ragged rows", () => {
    expect(Matrix.parseString("Matrix<2,2>[[1, 2],[3]]")).toBeUndefined();
  });

  it("toString() to parseString() should produce the same result", () => {
    const m = Matrix.create([1, 2, 3], [4, 5, 6]);
    expect(Matrix.parseString(m.toString())?.equals(m)).toBeTruthy();
  });

  it("toString() should format with digits", () => {
    const m = Matrix.create([1.23456, 2.34567]);
    expect(m.toString(2)).toBe("Matrix<1,2>[[1.23, 2.35]]");
  });

  it("fromRows() should build a matrix from row vectors", () => {
    const m = Matrix.fromRows<2, 2>(Vector.create(1, 2), Vector.create(3, 4));
    expect(m.toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("fromColumns() should build a matrix from column vectors", () => {
    const m = Matrix.fromColumns<2, 2>(
      Vector.create(1, 3),
      Vector.create(2, 4)
    );
    expect(m.toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("fromColumns() should handle zero columns", () => {
    expect(Matrix.fromColumns<2, 0>().toArray()).toEqual([]);
  });

  it("fromVector() should build a row matrix by default", () => {
    const m = Matrix.fromVector(Vector.create(1, 2, 3));
    expect(m.toArray()).toEqual([[1, 2, 3]]);
  });

  it("fromVector() should build a column matrix when asked", () => {
    const m = Matrix.fromVector(Vector.create(1, 2, 3), "column");
    expect(m.toArray()).toEqual([[1], [2], [3]]);
  });

  it("rotationInPlane() should rotate within an arbitrary plane", () => {
    const m = Matrix.rotationInPlane(3, 0, 2, Math.PI / 2);
    const result = m.transform(Vector.create(1, 0, 0));
    expect(result.valueOf(0)).toBeCloseTo(0);
    expect(result.valueOf(1)).toBeCloseTo(0);
    expect(result.valueOf(2)).toBeCloseTo(1);
  });

  it("rotation2D() should match rotationInPlane(2, 0, 1, angle)", () => {
    const angle = Math.PI / 3;
    expect(Matrix.rotation2D(angle).toArray()).toEqual(
      Matrix.rotationInPlane(2, 0, 1, angle).toArray()
    );
  });

  it("rotation3D() should rotate about an arbitrary axis", () => {
    const m = Matrix.rotation3D(Vector.create(0, 0, 1), Math.PI / 2);
    const result = m.transform(Vector.create(1, 0, 0));
    expect(result.valueOf(0)).toBeCloseTo(0);
    expect(result.valueOf(1)).toBeCloseTo(1);
    expect(result.valueOf(2)).toBeCloseTo(0);
  });

  it("rotation3D() should accept a number-broadcast VectorArg", () => {
    const m = Matrix.rotation3D(1, Math.PI / 2);
    expect(m.rowSize()).toBe(3);
    expect(m.columnSize()).toBe(3);
    expect(Number.isNaN(m.valueOf(0, 0))).toBe(false);
  });

  it("add(), sub(), multiply(), divide(), mod(), positiveMod() should operate correctly", () => {
    expect(Matrix.create([1, 2]).add(3).toArray()).toEqual([[4, 5]]);
    expect(Matrix.create([5, 7]).sub(2).toArray()).toEqual([[3, 5]]);
    expect(Matrix.create([2, 3]).multiply(4).toArray()).toEqual([[8, 12]]);
    expect(Matrix.create([8, 9]).divide(2).toArray()).toEqual([[4, 4.5]]);
    expect(Matrix.create([7, 8]).mod(3).toArray()).toEqual([[1, 2]]);
    expect(Matrix.create([-7, 8]).positiveMod(3).toArray()).toEqual([[2, 2]]);
  });

  it("pow() should raise cells to a power", () => {
    expect(Matrix.create([2, 3]).pow(2).toArray()).toEqual([[4, 9]]);
  });

  it("add() should accept another Matrix cell-wise", () => {
    const m = Matrix.create([1, 2], [3, 4]).add(Matrix.create([1, 1], [1, 1]));
    expect(m.toArray()).toEqual([
      [2, 3],
      [4, 5],
    ]);
  });

  it("multiply() should broadcast a Vector<C> across rows", () => {
    const m = Matrix.create([1, 2], [3, 4]).multiply(Vector.create(10, 100));
    expect(m.toArray()).toEqual([
      [10, 200],
      [30, 400],
    ]);
  });

  it("multiply() should broadcast a Vector<R> across columns for non-square matrices", () => {
    const m = Matrix.create([1, 2, 3]).add(Vector.create(10));
    expect(m.toArray()).toEqual([[11, 12, 13]]);
  });

  it("lerp() should interpolate correctly", () => {
    const m = Matrix.create([0, 0]);
    m.lerp(0.5, Matrix.create([2, 2]));
    expect(m.toArray()).toEqual([[1, 1]]);
  });

  it("min(), max(), clamp() should work", () => {
    expect(
      Matrix.create([1, 5])
        .min(Matrix.create([3, 2]))
        .toArray()
    ).toEqual([[1, 2]]);
    expect(
      Matrix.create([1, 5])
        .max(Matrix.create([3, 2]))
        .toArray()
    ).toEqual([[3, 5]]);
    expect(
      Matrix.create([1, 5])
        .clamp(Matrix.create([3, 1]), Matrix.create([4, 3]))
        .toArray()
    ).toEqual([[3, 3]]);
  });

  it("sum() should sum all cells", () => {
    expect(Matrix.create([1, 2], [3, 4]).sum()).toBe(10);
  });

  it("abs(), floor(), ceil(), round() should work", () => {
    expect(Matrix.create([-1.2, 2.7]).abs().toArray()).toEqual([[1.2, 2.7]]);
    expect(Matrix.create([1.7, 2.2]).floor().toArray()).toEqual([[1, 2]]);
    expect(Matrix.create([1.2, 2.8]).ceil().toArray()).toEqual([[2, 3]]);
    expect(Matrix.create([1.234, 2.567]).round(1).toArray()).toEqual([
      [1.2, 2.6],
    ]);
  });

  it("getMin() and getMax() should return correct values", () => {
    expect(Matrix.create([1, 5], [-2, 3]).getMin()).toBe(-2);
    expect(Matrix.create([1, 5], [-2, 3]).getMax()).toBe(5);
  });

  it("getSign() should return correct signs", () => {
    expect(Matrix.create([-2, 0, 3]).getSign().toArray()).toEqual([[-1, 0, 1]]);
  });

  it("copy() should duplicate the matrix", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    const copy = m.copy();
    expect(copy.toArray()).toEqual(m.toArray());
    expect(copy).not.toBe(m);
  });

  it("rowSize() and columnSize() should work", () => {
    const m = Matrix.create([1, 2, 3], [4, 5, 6]);
    expect(m.rowSize()).toBe(2);
    expect(m.columnSize()).toBe(3);
  });

  it("row() and column() should return the right Vectors", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    expect(m.row(1).toArray()).toEqual([3, 4]);
    expect(m.column(1).toArray()).toEqual([2, 4]);
  });

  it("row() should throw when out of bounds", () => {
    expect(() => Matrix.create([1, 2]).row(5)).toThrow();
  });

  it("column() should throw when out of bounds", () => {
    expect(() => Matrix.create([1, 2]).column(5)).toThrow();
  });

  it("setRow() should overwrite a row with a Vector", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    m.setRow(0, Vector.create(9, 9));
    expect(m.toArray()).toEqual([
      [9, 9],
      [3, 4],
    ]);
  });

  it("setRow() should overwrite a row with a broadcast number", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    m.setRow(1, 0);
    expect(m.toArray()).toEqual([
      [1, 2],
      [0, 0],
    ]);
  });

  it("setRow() should throw when the row index is out of bounds", () => {
    expect(() => Matrix.create([1, 2]).setRow(5, 0)).toThrow();
  });

  it("setRow() should throw when given a mismatched-size vector", () => {
    const mismatched = Vector.create(1, 2, 3) as unknown as Vector<2>;
    expect(() => Matrix.create([1, 2]).setRow(0, mismatched)).toThrow();
  });

  it("setColumn() should overwrite a column with a Vector", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    m.setColumn(0, Vector.create(9, 9));
    expect(m.toArray()).toEqual([
      [9, 2],
      [9, 4],
    ]);
  });

  it("setColumn() should overwrite a column with a broadcast number", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    m.setColumn(1, 0);
    expect(m.toArray()).toEqual([
      [1, 0],
      [3, 0],
    ]);
  });

  it("setColumn() should throw when given a mismatched-size vector", () => {
    const mismatched = Vector.create(1, 2, 3) as unknown as Vector<2>;
    expect(() =>
      Matrix.create([1, 2], [3, 4]).setColumn(0, mismatched)
    ).toThrow();
  });

  it("setColumn() should throw when the column index is out of bounds", () => {
    expect(() => Matrix.create([1, 2], [3, 4]).setColumn(5, 0)).toThrow();
  });

  it("valueOf() should return the cell value", () => {
    expect(Matrix.create([1, 2], [3, 4]).valueOf(1, 0)).toBe(3);
  });

  it("valueOf() should throw when the row is out of bounds", () => {
    expect(() => Matrix.create([1, 2]).valueOf(5, 0)).toThrow();
  });

  it("valueOf() should throw when the column is out of bounds", () => {
    expect(() => Matrix.create([1, 2]).valueOf(0, 5)).toThrow();
  });

  it("with() should return a new matrix with the value replaced", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    const updated = m.with(1, 1, 9);
    expect(updated.toArray()).toEqual([
      [1, 2],
      [3, 9],
    ]);
    expect(m.toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("with() should throw when the row is out of bounds", () => {
    expect(() => Matrix.create([1, 2]).with(5, 0, 9)).toThrow();
  });

  it("forEach(), map(), reduce(), every(), some(), includes() should work", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    const seen: number[] = [];
    m.forEach(x => seen.push(x * 2));
    expect(seen).toEqual([2, 4, 6, 8]);
    expect(m.map(x => x + 1).toArray()).toEqual([
      [2, 3],
      [4, 5],
    ]);
    expect(m.reduce((a, b) => a + b, 0)).toBe(10);
    expect(m.every(x => x > 0)).toBe(true);
    expect(m.some(x => x === 3)).toBe(true);
    expect(m.includes(4)).toBe(true);
  });

  it("reduce() should work without an initial value", () => {
    expect(Matrix.create([1, 2], [3, 4]).reduce((a, b) => a + b)).toBe(10);
  });

  it("concatRows() should concatenate two matrices' rows", () => {
    const m = Matrix.create([1, 2]).concatRows(Matrix.create([3, 4]));
    expect(m.toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("concatColumns() should concatenate two matrices' columns", () => {
    const m = Matrix.create([1], [3]).concatColumns(Matrix.create([2], [4]));
    expect(m.toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("toArray() should return a plain 2D array", () => {
    expect(Matrix.create([1, 2], [3, 4]).toArray()).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("isSize() should narrow type", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    expect(m.isSize(2, 2)).toBe(true);
    expect(m.isSize(3, 2)).toBe(false);
  });

  it("equals() should compare matrices and raw rows", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    expect(m.equals(Matrix.create([1, 2], [3, 4]))).toBe(true);
    expect(m.equals([1, 2], [3, 4])).toBe(true);
    expect(m.equals(Matrix.create([9, 9], [9, 9]))).toBe(false);
    expect(m.equals(Matrix.create([1, 2, 3]))).toBe(false);
  });

  it("isSquare() should report whether the matrix is square", () => {
    expect(Matrix.create([1, 2], [3, 4]).isSquare()).toBe(true);
    expect(Matrix.create([1, 2, 3]).isSquare()).toBe(false);
  });

  it("should be iterable, yielding row Vectors", () => {
    const m = Matrix.create([1, 2], [3, 4]);
    const rows = [...m];
    expect(rows.map(r => r.toArray())).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("should have correct toStringTag", () => {
    expect(Object.prototype.toString.call(Matrix.create([1, 2], [3, 4]))).toBe(
      "[object Matrix<2,2>]"
    );
  });

  it("transpose() should transpose the matrix", () => {
    expect(Matrix.create([1, 2, 3], [4, 5, 6]).transpose().toArray()).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
  });

  it("product() should compute the true matrix product", () => {
    const a = Matrix.create([1, 2], [3, 4]);
    const b = Matrix.create([5, 6], [7, 8]);
    expect(a.product(b).toArray()).toEqual([
      [19, 22],
      [43, 50],
    ]);
  });

  it("transform() should compute matrix times vector", () => {
    const m = Matrix.create([1, 0], [0, 1], [1, 1]);
    expect(m.transform(Vector.create(2, 3)).toArray()).toEqual([2, 3, 5]);
  });

  it("trace() should sum the diagonal of a square matrix", () => {
    expect(Matrix.create([1, 2], [3, 4]).trace()).toBe(5);
  });

  it("trace() should throw for a non-square matrix", () => {
    const m = Matrix.create([1, 2, 3]) as unknown as Matrix<3, 3>;
    expect(() => m.trace()).toThrow();
  });

  it("trace() should throw for a square matrix exceeding the size cap", () => {
    const m = Matrix.identity(5) as unknown as Matrix<4, 4>;
    expect(() => m.trace()).toThrow();
  });

  it("determinant() should compute a 2x2 determinant", () => {
    expect(Matrix.create([1, 2], [3, 4]).determinant()).toBeCloseTo(-2);
  });

  it("determinant() should compute a 1x1 determinant", () => {
    expect(Matrix.create([5]).determinant()).toBe(5);
  });

  it("determinant() should compute a 3x3 determinant", () => {
    const m = Matrix.create([1, 2, 3], [0, 1, 4], [5, 6, 0]);
    expect(m.determinant()).toBeCloseTo(1);
  });

  it("determinant() should throw for a non-square matrix", () => {
    const m = Matrix.create([1, 2, 3]) as unknown as Matrix<3, 3>;
    expect(() => m.determinant()).toThrow();
  });

  it("determinant() should throw for a square matrix exceeding the size cap", () => {
    const m = Matrix.identity(5) as unknown as Matrix<4, 4>;
    expect(() => m.determinant()).toThrow();
  });

  it("inverse() should compute the inverse of a square matrix", () => {
    const m = Matrix.create([4, 7], [2, 6]);
    const inv = m.inverse();
    const identity = m.product(inv);
    expect(identity.valueOf(0, 0)).toBeCloseTo(1);
    expect(identity.valueOf(0, 1)).toBeCloseTo(0);
    expect(identity.valueOf(1, 0)).toBeCloseTo(0);
    expect(identity.valueOf(1, 1)).toBeCloseTo(1);
  });

  it("inverse() should compute the inverse of a 1x1 matrix", () => {
    expect(Matrix.create([2]).inverse().toArray()).toEqual([[0.5]]);
  });

  it("inverse() should throw for a singular matrix", () => {
    expect(() => Matrix.create([1, 2], [2, 4]).inverse()).toThrow();
  });

  it("inverse() should throw for a non-square matrix", () => {
    const m = Matrix.create([1, 2, 3]) as unknown as Matrix<3, 3>;
    expect(() => m.inverse()).toThrow();
  });

  it("inverse() should throw for a square matrix exceeding the size cap", () => {
    const m = Matrix.identity(5) as unknown as Matrix<4, 4>;
    expect(() => m.inverse()).toThrow();
  });
});
