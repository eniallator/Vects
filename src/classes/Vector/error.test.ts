import { describe, expect, it } from "vitest";

import { incompatibleVector } from "./error.ts";

describe("incompatibleVector", () => {
  it("creates an IncompatibleVector error with the size in the message", () => {
    const err = incompatibleVector(3);
    expect(err.name).toBe("IncompatibleVector");
    expect(err.message).toBe("Incompatible vector of size 3");
  });
});
