import { describe, expect, it } from "vitest";

import {
  isAnyMatrix,
  isAnyRows,
  isMatrix,
  isSameShape,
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
