import { describe, expect, it } from "vitest";

import { incompatibleOperation, outOfBounds } from "./error.ts";

describe("incompatibleOperation", () => {
  it("defaults to a non-minimum message", () => {
    const err = incompatibleOperation(2);
    expect(err.name).toBe("IncompatibleOperation");
    expect(err.message).toBe("Requires size 2");
  });

  it("includes 'at least' when isMin is true", () => {
    const err = incompatibleOperation(2, true);
    expect(err.message).toBe("Requires at least size 2");
  });
});

describe("outOfBounds", () => {
  it("creates an OutOfBounds error with the index and size in the message", () => {
    const err = outOfBounds(5, 3);
    expect(err.name).toBe("OutOfBounds");
    expect(err.message).toBe("Index 5 out of bounds for size 3");
  });
});
