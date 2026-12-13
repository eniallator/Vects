import type { FillTuple } from "niall-utils";
import { pipe } from "niall-utils/functional";
import { describe, expect, expectTypeOf, it } from "vitest";

import { IncompatibleVector } from "../classes/Vector/error.ts";
import { elementwise } from "./ops.ts";

const subtract = elementwise((component, arg) => component - arg);

describe("elementwise", () => {
  it("works data-first with a number or an array operand", () => {
    expect(subtract([5, 7], 1)).toEqual([4, 6]);
    expect(subtract([5, 7], [1, 2])).toEqual([4, 5]);
  });

  it("works data-last, including an array operand", () => {
    expect(subtract(1)([5, 7])).toEqual([4, 6]);
    expect(subtract([1, 2])([5, 7])).toEqual([4, 5]);
  });

  it("applies the operand to the matching component, in order", () => {
    expect(subtract([10, 20, 30], [1, 2, 3])).toEqual([9, 18, 27]);
  });

  it("throws when an array operand has a different size", () => {
    // @ts-expect-error a three-component operand does not fit two components
    expect(() => subtract([1, 2], [1, 2, 3])).toThrow(IncompatibleVector);
    // @ts-expect-error two components do not fit a three-component operand
    expect(() => subtract([1, 2, 3])([1, 2])).toThrow(IncompatibleVector);
  });

  it("does not mutate the input or the operand", () => {
    const data = [5, 7];
    const arg = [1, 2];
    subtract(data, arg);
    expect(data).toEqual([5, 7]);
    expect(arg).toEqual([1, 2]);
  });

  it("composes in pipe and keeps a typed array's type", () => {
    const result = pipe(
      new Float32Array([5, 7]),
      subtract(1),
      subtract([1, 1])
    );
    const typed: Float32Array = result;
    expect(typed).toBeInstanceOf(Float32Array);
    expect(Array.from(typed)).toEqual([3, 5]);
  });

  it("composes in pipe and keeps a tuple's length", () => {
    const result = pipe([5, 7], subtract(1));
    expect(result).toEqual([4, 6]);
    expectTypeOf(result).toEqualTypeOf<FillTuple<number, 2>>();
    expectTypeOf(result).not.toEqualTypeOf<FillTuple<number, 3>>();
  });

  it("accepts an operand of a different array kind than the input", () => {
    expect(subtract([5, 7], new Uint8Array([1, 2]))).toEqual([4, 5]);
  });
});
