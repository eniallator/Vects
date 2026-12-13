import { describe, expect, it } from "vitest";

import { incompatibleMatrix, singularMatrix } from "./error.ts";

describe("incompatibleMatrix", () => {
  it("creates an IncompatibleMatrix error with the shape in the message", () => {
    const err = incompatibleMatrix(2, 3);
    expect(err.name).toBe("IncompatibleMatrix");
    expect(err.message).toBe("Incompatible matrix of size 2x3");
  });
});

describe("singularMatrix", () => {
  it("creates a SingularMatrix error", () => {
    const err = singularMatrix();
    expect(err.name).toBe("SingularMatrix");
    expect(err.message).toBe("Matrix is singular and cannot be inverted");
  });
});
