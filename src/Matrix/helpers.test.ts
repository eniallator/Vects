import { describe, expect, it } from "vitest";

import { Vector } from "../Vector/index.ts";
import {
  isAnyMatrix,
  isAnyRows,
  isMatrix,
  isSameShape,
  resolveMatrixAccessor,
  toMatrixComponents,
} from "./helpers.ts";
import { Matrix } from "./index.ts";
import type { AnyRows } from "./types.ts";

describe("isAnyRows", () => {
  it("returns true for uniform rows of numbers", () => {
    expect(
      isAnyRows([
        [1, 2],
        [3, 4],
      ])
    ).toBe(true);
  });

  it("returns false for a non-array", () => {
    expect(isAnyRows("not rows")).toBe(false);
  });

  it("returns false for an empty array", () => {
    expect(isAnyRows([])).toBe(false);
  });

  it("returns false for ragged rows", () => {
    expect(isAnyRows([[1, 2], [3]])).toBe(false);
  });

  it("returns false when a row is empty", () => {
    expect(isAnyRows([[]])).toBe(false);
  });
});

describe("toMatrixComponents", () => {
  it("passes rows through unchanged", () => {
    const rows: AnyRows<undefined> = [[1, 2]];
    expect(toMatrixComponents(rows)).toBe(rows);
  });
});

describe("isAnyMatrix", () => {
  it("returns true for Matrix instances", () => {
    expect(isAnyMatrix(Matrix.create([1, 2]))).toBe(true);
  });

  it("returns false for non-Matrix values", () => {
    expect(isAnyMatrix([[1, 2]])).toBe(false);
  });
});

describe("isMatrix", () => {
  const m = Matrix.create([1, 2, 3], [4, 5, 6]);

  it("matches any shape when both dimensions are undefined", () => {
    expect(isMatrix(undefined, undefined)(m)).toBe(true);
  });

  it("checks only rows when cols is undefined", () => {
    expect(isMatrix(2, undefined)(m)).toBe(true);
    expect(isMatrix(3, undefined)(m)).toBe(false);
  });

  it("checks only cols when rows is undefined", () => {
    expect(isMatrix(undefined, 3)(m)).toBe(true);
    expect(isMatrix(undefined, 2)(m)).toBe(false);
  });

  it("checks both dimensions when given", () => {
    expect(isMatrix(2, 3)(m)).toBe(true);
    expect(isMatrix(3, 2)(m)).toBe(false);
  });

  it("returns false for non-Matrix values regardless of shape", () => {
    expect(isMatrix(2, 3)("not a matrix")).toBe(false);
  });
});

describe("isSameShape", () => {
  it("returns true when rows and columns both match", () => {
    expect(
      isSameShape(Matrix.create([1, 2], [3, 4]), Matrix.create([5, 6], [7, 8]))
    ).toBe(true);
  });

  it("returns false when shapes differ", () => {
    expect(
      isSameShape(Matrix.create([1, 2], [3, 4]), Matrix.create([1, 2, 3]))
    ).toBe(false);
  });
});

describe("resolveMatrixAccessor", () => {
  it("resolves a number arg to a constant accessor", () => {
    const at = resolveMatrixAccessor(2, 2, 5);
    expect(at(0, 0)).toBe(5);
    expect(at(1, 1)).toBe(5);
  });

  it("resolves a same-shape Matrix arg cell-by-cell", () => {
    const at = resolveMatrixAccessor(2, 2, Matrix.create([1, 2], [3, 4]));
    expect(at(0, 1)).toBe(2);
    expect(at(1, 0)).toBe(3);
  });

  it("throws when given a mismatched-shape Matrix arg", () => {
    expect(() =>
      resolveMatrixAccessor(2, 2, Matrix.create([1, 2, 3]))
    ).toThrow();
  });

  it("resolves a Vector<colSize> arg as a row-broadcast", () => {
    const at = resolveMatrixAccessor(2, 3, Vector.create(10, 20, 30));
    expect(at(0, 0)).toBe(10);
    expect(at(1, 2)).toBe(30);
  });

  it("resolves a Vector<rowSize> arg as a column-broadcast when it doesn't match colSize", () => {
    const at = resolveMatrixAccessor(2, 3, Vector.create(10, 20));
    expect(at(0, 0)).toBe(10);
    expect(at(1, 2)).toBe(20);
  });

  it("resolves a raw matrix-tuple arg cell-by-cell", () => {
    const at = resolveMatrixAccessor(2, 2, [
      [1, 2],
      [3, 4],
    ]);
    expect(at(0, 1)).toBe(2);
    expect(at(1, 0)).toBe(3);
  });

  it("throws when given a mismatched-shape raw matrix tuple", () => {
    expect(() => resolveMatrixAccessor(2, 2, [[1, 2, 3]])).toThrow();
  });

  it("resolves a raw colSize-length tuple as a row-broadcast", () => {
    const at = resolveMatrixAccessor(2, 3, [10, 20, 30]);
    expect(at(0, 0)).toBe(10);
    expect(at(1, 2)).toBe(30);
  });

  it("resolves a raw rowSize-length tuple as a column-broadcast when it doesn't match colSize", () => {
    const at = resolveMatrixAccessor(2, 3, [10, 20]);
    expect(at(0, 0)).toBe(10);
    expect(at(1, 2)).toBe(20);
  });
});
