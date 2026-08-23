import { describe, expect, it } from "vitest";

import { isAnyVector, isVector } from "./helpers.ts";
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
