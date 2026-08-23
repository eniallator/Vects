import { describe, expect, it } from "vitest";

import {
  incompatibleOperation,
  incompatibleVector,
  outOfBounds,
} from "./error.ts";

describe("incompatibleVector", () => {
  it("creates an IncompatibleVector error with the size in the message", () => {
    const err = incompatibleVector(3);
    expect(err.name).toBe("IncompatibleVector");
    expect(err.message).toBe("Incompatible vector of size 3");
  });
});

describe("incompatibleOperation", () => {
  it("defaults to a non-minimum message", () => {
    const err = incompatibleOperation(2);
    expect(err.name).toBe("IncompatibleOperation");
    expect(err.message).toBe("Requires a 2D vector");
  });

  it("includes 'at least' when isMin is true", () => {
    const err = incompatibleOperation(2, true);
    expect(err.message).toBe("Requires at least a 2D vector");
  });
});

describe("outOfBounds", () => {
  it("creates an OutOfBounds error with the index and size in the message", () => {
    const err = outOfBounds(5, 3);
    expect(err.name).toBe("OutOfBounds");
    expect(err.message).toBe("Index 5 out of bounds for vector of size 3");
  });
});
