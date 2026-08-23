import { describe, expect, it } from "vitest";

import { Matrix } from "../Matrix/index.ts";
import { isAnyVector, isVector, resolveVectorAccessor } from "./helpers.ts";
import { Vector } from "./index.ts";

describe("isAnyVector", () => {
  it("returns true for Vector instances", () => {
    expect(isAnyVector(Vector.create(1, 2))).toBe(true);
  });

  it("returns false for non-Vector values", () => {
    expect(isAnyVector([1, 2])).toBe(false);
  });
});

describe("isVector", () => {
  it("matches any size when size is undefined", () => {
    expect(isVector(undefined)(Vector.create(1, 2, 3))).toBe(true);
  });

  it("matches when the vector's size equals the given size", () => {
    expect(isVector(3)(Vector.create(1, 2, 3))).toBe(true);
  });

  it("does not match when the vector's size differs", () => {
    expect(isVector(2)(Vector.create(1, 2, 3))).toBe(false);
  });

  it("returns false for non-Vector values regardless of size", () => {
    expect(isVector(3)("not a vector")).toBe(false);
  });
});

describe("resolveVectorAccessor", () => {
  it("resolves a number arg to a constant accessor", () => {
    const at = resolveVectorAccessor(3, 5);
    expect(at(0)).toBe(5);
    expect(at(2)).toBe(5);
  });

  it("resolves a same-size Vector arg by index", () => {
    const at = resolveVectorAccessor(3, Vector.create(1, 2, 3));
    expect(at(1)).toBe(2);
  });

  it("throws when given a mismatched-size Vector arg", () => {
    expect(() => resolveVectorAccessor(2, Vector.create(1, 2, 3))).toThrow();
  });

  it("resolves a column Matrix<N,1> arg by row index", () => {
    const at = resolveVectorAccessor<2>(2, Matrix.create([1], [2]));
    expect(at(0)).toBe(1);
    expect(at(1)).toBe(2);
  });

  it("resolves a row Matrix<1,N> arg by column index", () => {
    const at = resolveVectorAccessor<2>(2, Matrix.create([1, 2]));
    expect(at(0)).toBe(1);
    expect(at(1)).toBe(2);
  });

  it("resolves a raw column-tuple arg by row index", () => {
    const at = resolveVectorAccessor(2, [[1], [2]]);
    expect(at(0)).toBe(1);
    expect(at(1)).toBe(2);
  });

  it("resolves a raw row-tuple arg by column index", () => {
    const at = resolveVectorAccessor(2, [[1, 2]]);
    expect(at(0)).toBe(1);
    expect(at(1)).toBe(2);
  });

  it("throws when given a mismatched-size raw matrix tuple", () => {
    expect(() => resolveVectorAccessor(3, [[1, 2]])).toThrow();
  });

  it("resolves a raw flat-tuple arg by index", () => {
    const at = resolveVectorAccessor(3, [1, 2, 3]);
    expect(at(1)).toBe(2);
  });

  it("throws when given a mismatched-size raw flat tuple", () => {
    expect(() => resolveVectorAccessor(3, [1, 2])).toThrow();
  });
});
