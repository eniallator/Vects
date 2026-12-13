import type { FillTuple } from "niall-utils";
import { pipe } from "niall-utils/functional";
import { describe, expect, expectTypeOf, it } from "vitest";

import { IncompatibleOperation, OutOfBounds } from "../classes/tensor/error.ts";
import { IncompatibleVector } from "../classes/Vector/error.ts";
import {
  vector,
  type ElementwiseOp,
  type NumericArray,
  type SameShape,
} from "./index.ts";

const elementwiseCases: [string, ElementwiseOp, number, number, number][] = [
  ["add", vector.add, 5, 2, 7],
  ["sub", vector.sub, 5, 2, 3],
  ["multiply", vector.multiply, 5, 2, 10],
  ["divide", vector.divide, 6, 2, 3],
  ["pow", vector.pow, 3, 2, 9],
  ["mod", vector.mod, -7, 3, -1],
  ["positiveMod", vector.positiveMod, -7, 3, 2],
  ["min", vector.min, 5, 2, 2],
  ["max", vector.max, 5, 2, 5],
];

describe.each(elementwiseCases)("%s", (_, op, value, arg, expected) => {
  it("takes a number operand data-first", () => {
    expect(op([value, value], arg)).toEqual([expected, expected]);
  });

  it("takes an array operand data-first", () => {
    expect(op([value, value], [arg, arg])).toEqual([expected, expected]);
  });

  it("is pipeable data-last", () => {
    expect(op(arg)([value, value])).toEqual([expected, expected]);
    expect(op([arg, arg])([value, value])).toEqual([expected, expected]);
  });

  it("keeps a typed array's type", () => {
    const result = op(new Float32Array([value]), arg);
    expect(result).toBeInstanceOf(Float32Array);
    expect(Array.from(result)).toEqual([expected]);
  });

  it("throws on an operand of a different size", () => {
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => op([value, value], [arg])).toThrow(IncompatibleVector);
  });
});

describe("clamp", () => {
  it("clamps to number bounds", () => {
    expect(vector.clamp([-5, 5, 15], 0, 10)).toEqual([0, 5, 10]);
  });

  it("clamps each component to its own bounds", () => {
    expect(vector.clamp([1, 1], [0, 2], [3, 3])).toEqual([1, 2]);
  });

  it("is pipeable data-last and keeps a typed array's type", () => {
    const result = vector.clamp(0, 10)(new Int16Array([-5, 15]));
    expect(result).toBeInstanceOf(Int16Array);
    expect(Array.from(result)).toEqual([0, 10]);
  });

  it("throws when either bound has a different size", () => {
    // @ts-expect-error a one-component bound does not fit two components
    expect(() => vector.clamp([1, 1], [0], 5)).toThrow(IncompatibleVector);
    // @ts-expect-error a one-component bound does not fit two components
    expect(() => vector.clamp([1, 1], 0, [5])).toThrow(IncompatibleVector);
  });
});

describe("lerp", () => {
  it("interpolates towards an array", () => {
    expect(vector.lerp([0, 10], 0.5, [10, 20])).toEqual([5, 15]);
  });

  it("interpolates towards a number", () => {
    expect(vector.lerp([0, 10], 1, 5)).toEqual([5, 5]);
  });

  it("keeps the input at t = 0", () => {
    expect(vector.lerp([3, 4], 0, [100, 100])).toEqual([3, 4]);
  });

  it("is pipeable data-last and keeps a typed array's type", () => {
    const result = vector.lerp(0.5, [10, 20])(new Float64Array([0, 10]));
    expect(result).toBeInstanceOf(Float64Array);
    expect(Array.from(result)).toEqual([5, 15]);
  });

  it("throws on an operand of a different size", () => {
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => vector.lerp([1, 2], 0.5, [1])).toThrow(IncompatibleVector);
  });
});

describe("sum", () => {
  it("adds every component", () => {
    expect(vector.sum([1, 2, 3])).toBe(6);
    expect(vector.sum(new Uint8Array([1, 2]))).toBe(3);
  });

  it("is zero for an empty array", () => {
    expect(vector.sum([])).toBe(0);
  });
});

describe("dot", () => {
  it("multiplies matching components and adds them", () => {
    expect(vector.dot([1, 2, 3], [4, 5, 6])).toBe(32);
  });

  it("uses a number operand for every component", () => {
    expect(vector.dot([1, 2], 3)).toBe(9);
  });

  it("is pipeable data-last", () => {
    expect(vector.dot([4, 5, 6])([1, 2, 3])).toBe(32);
  });

  it("throws on an operand of a different size", () => {
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => vector.dot([1, 2], [1])).toThrow(IncompatibleVector);
  });
});

describe("magnitude", () => {
  it("computes the squared magnitude and magnitude", () => {
    expect(vector.getSquaredMagnitude([3, 4])).toBe(25);
    expect(vector.getMagnitude([3, 4])).toBe(5);
    expect(vector.getMagnitude(new Float32Array([3, 4]))).toBe(5);
  });

  it("normalises to a magnitude of 1 and keeps a typed array's type", () => {
    const result = vector.normalise(new Float32Array([3, 4]));
    expect(result).toBeInstanceOf(Float32Array);
    expect(vector.getMagnitude(result)).toBeCloseTo(1);
  });

  it("normalising a zero vector gives NaNs", () => {
    expect(vector.normalise([0, 0])).toEqual([NaN, NaN]);
  });

  it("sets the magnitude and keeps the direction", () => {
    expect(vector.setMagnitude([3, 4], 10)).toEqual([6, 8]);
  });

  it("sets the magnitude data-last and keeps a typed array's type", () => {
    const result = vector.setMagnitude(10)(new Float64Array([3, 4]));
    expect(result).toBeInstanceOf(Float64Array);
    expect(Array.from(result)).toEqual([6, 8]);
  });
});

describe("distance", () => {
  it("computes the squared distance and distance to an array", () => {
    expect(vector.sqrDistTo([1, 1], [4, 5])).toBe(25);
    expect(vector.distTo([1, 1], [4, 5])).toBe(5);
  });

  it("uses a number operand for every component", () => {
    expect(vector.sqrDistTo([0, 0], 3)).toBe(18);
    expect(vector.distTo([0, 0], 0)).toBe(0);
  });

  it("is pipeable data-last", () => {
    expect(vector.sqrDistTo([4, 5])([1, 1])).toBe(25);
    expect(vector.distTo([4, 5])([1, 1])).toBe(5);
  });

  it("throws on an operand of a different size", () => {
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => vector.sqrDistTo([1, 2], [1])).toThrow(IncompatibleVector);
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => vector.distTo([1, 2], [1])).toThrow(IncompatibleVector);
  });
});

type UnaryOp = <A extends NumericArray>(data: A) => SameShape<A>;

const unaryCases: [string, UnaryOp, number[], number[]][] = [
  ["abs", vector.abs, [-1, 2], [1, 2]],
  ["floor", vector.floor, [1.5, -1.5], [1, -2]],
  ["ceil", vector.ceil, [1.5, -1.5], [2, -1]],
  ["getSign", vector.getSign, [-3, 0, 4], [-1, 0, 1]],
];

describe.each(unaryCases)("%s", (_, op, input, expected) => {
  it("maps each component", () => {
    expect(op(input)).toEqual(expected);
  });

  it("keeps a typed array's type", () => {
    const result = op(new Float32Array(input));
    expect(result).toBeInstanceOf(Float32Array);
    expect(Array.from(result)).toEqual(expected);
  });
});

describe("getMin and getMax", () => {
  it("find the smallest and largest component", () => {
    expect(vector.getMin([3, 1, 2])).toBe(1);
    expect(vector.getMax(new Int8Array([3, 1, 2]))).toBe(3);
  });
});

describe("round", () => {
  it("rounds to whole numbers by default", () => {
    expect(vector.round([1.4, -1.6])).toEqual([1, -2]);
  });

  it("rounds to a number of digits", () => {
    expect(vector.round([1.26, 2.31], 1)).toEqual([1.3, 2.3]);
  });

  it("is pipeable data-last with or without digits", () => {
    expect(vector.round(1)([1.26])).toEqual([1.3]);
    expect(vector.round()([1.4])).toEqual([1]);
  });

  it("works in pipe when called without digits", () => {
    expect(pipe([1.4, 2.6], vector.round())).toEqual([1, 3]);
  });

  it("keeps a typed array's type", () => {
    const result = vector.round(new Float32Array([1.5]));
    expect(result).toBeInstanceOf(Float32Array);
    expect(Array.from(result)).toEqual([2]);
  });
});

describe("2D operations", () => {
  const quarterTurn = Math.PI / 2;

  it("getAngle returns the angle of a 2D vector", () => {
    expect(vector.getAngle([0, 1])).toBeCloseTo(quarterTurn);
    expect(vector.getAngle(new Float32Array([-1, 0]))).toBeCloseTo(Math.PI);
  });

  it("setAngle keeps the magnitude", () => {
    const turned = vector.setAngle([5, 0], quarterTurn);
    expect(turned[0]).toBeCloseTo(0);
    expect(turned[1]).toBeCloseTo(5);
    expectTypeOf(turned).toEqualTypeOf<FillTuple<number, 2>>();
    expect(vector.setAngle(quarterTurn)([5, 0])[1]).toBeCloseTo(5);
  });

  it("rotate turns a vector about a pivot", () => {
    const rotated = vector.rotate([2, 1], [1, 1], quarterTurn);
    expect(rotated[0]).toBeCloseTo(1);
    expect(rotated[1]).toBeCloseTo(2);
    expectTypeOf(rotated).toEqualTypeOf<FillTuple<number, 2>>();
  });

  it("rotate is pipeable and keeps a typed array's type", () => {
    const result = vector.rotate([1, 1], quarterTurn)(new Float64Array([2, 1]));
    expect(result).toBeInstanceOf(Float64Array);
    expect(result[1]).toBeCloseTo(2);
  });

  it("throws when a vector is not 2D", () => {
    // @ts-expect-error three components are not a 2D vector
    expect(() => vector.getAngle([1, 2, 3])).toThrow(IncompatibleOperation);
    // @ts-expect-error three components are not a 2D vector
    expect(() => vector.setAngle([1, 2, 3], 0)).toThrow(IncompatibleOperation);
    // @ts-expect-error three components are not a 2D vector
    expect(() => vector.rotate([1, 2, 3], [0, 0], 0)).toThrow(
      IncompatibleOperation
    );
  });

  it("throws when the pivot is not 2D", () => {
    // @ts-expect-error three components are not a 2D pivot
    expect(() => vector.rotate([1, 2], [0, 0, 0], 0)).toThrow(
      IncompatibleVector
    );
  });
});

describe("crossProduct", () => {
  it("computes the cross product of two 3D vectors", () => {
    expect(vector.crossProduct([1, 0, 0], [0, 1, 0])).toEqual([0, 0, 1]);
    expect(vector.crossProduct([0, 1, 0], [1, 0, 0])).toEqual([0, 0, -1]);
  });

  it("is pipeable and keeps a typed array's type", () => {
    const result = vector.crossProduct([0, 1, 0])(new Int8Array([1, 0, 0]));
    expect(result).toBeInstanceOf(Int8Array);
    expect(Array.from(result)).toEqual([0, 0, 1]);
  });

  it("throws when either vector is not 3D", () => {
    // @ts-expect-error two components are not a 3D vector
    expect(() => vector.crossProduct([1, 2], [1, 2, 3])).toThrow(
      IncompatibleOperation
    );
    // @ts-expect-error two components are not a 3D vector
    expect(() => vector.crossProduct([1, 2, 3], [1, 2])).toThrow(
      IncompatibleVector
    );
  });
});

describe("with", () => {
  it("replaces one component without mutating the input", () => {
    const input = [1, 2, 3];
    expect(vector.with(input, 1, 9)).toEqual([1, 9, 3]);
    expect(input).toEqual([1, 2, 3]);
  });

  it("is pipeable and keeps a typed array's type", () => {
    const result = vector.with(0, 9)(new Uint8Array([1, 2]));
    expect(result).toBeInstanceOf(Uint8Array);
    expect(Array.from(result)).toEqual([9, 2]);
  });

  it("throws for an index that is negative, past the end or not an integer", () => {
    expect(() => vector.with([1, 2], -1, 0)).toThrow(OutOfBounds);
    expect(() => vector.with([1, 2], 2, 0)).toThrow(OutOfBounds);
    expect(() => vector.with([1, 2], 0.5, 0)).toThrow(OutOfBounds);
  });
});

describe("concat", () => {
  it("appends the other array's components", () => {
    expect(vector.concat([1, 2], [3])).toEqual([1, 2, 3]);
  });

  it("is pipeable data-last", () => {
    expect(vector.concat([3])([1, 2])).toEqual([1, 2, 3]);
  });

  it("keeps the first array's kind", () => {
    const result = vector.concat(new Uint8Array([1]), [2, 3]);
    expect(result).toBeInstanceOf(Uint8Array);
    expect(Array.from(result)).toEqual([1, 2, 3]);
    expect(vector.concat([1], new Uint8Array([2]))).toEqual([1, 2]);
  });

  it("concatenates tuple types", () => {
    const result = vector.concat([1, 2], [3]);
    expect(result).toEqual([1, 2, 3]);
    expectTypeOf(result).toEqualTypeOf<FillTuple<number, 3>>();
    expectTypeOf(result).not.toEqualTypeOf<FillTuple<number, 2>>();
  });
});

describe("equals", () => {
  it("is true for the same size and components, whatever the array kind", () => {
    expect(vector.equals([1, 2], [1, 2])).toBe(true);
    expect(vector.equals([1, 2], new Float32Array([1, 2]))).toBe(true);
  });

  it("is false for different components or sizes", () => {
    expect(vector.equals([1, 2], [1, 3])).toBe(false);
    expect(vector.equals([1, 2], [1, 2, 3])).toBe(false);
  });

  it("is pipeable data-last", () => {
    expect(vector.equals([1, 2])([1, 2])).toBe(true);
  });
});

describe("inBounds", () => {
  it("includes each position and excludes position plus dimension", () => {
    expect(vector.inBounds([0, 2], [3, 3], 0)).toBe(true);
    expect(vector.inBounds([3, 1], [3, 3], 0)).toBe(false);
    expect(vector.inBounds([-1, 1], [3, 3], 0)).toBe(false);
  });

  it("takes per-component positions and dimensions", () => {
    expect(vector.inBounds([2, 2], [2, 2], [1, 1])).toBe(true);
    expect(vector.inBounds([3, 2], [2, 2], [1, 1])).toBe(false);
  });

  it("is pipeable data-last", () => {
    expect(vector.inBounds([3, 3], 0)([1, 1])).toBe(true);
  });

  it("throws on an operand of a different size", () => {
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => vector.inBounds([1, 1], [3], 0)).toThrow(IncompatibleVector);
    // @ts-expect-error a one-component operand does not fit two components
    expect(() => vector.inBounds([1, 1], 3, [0])).toThrow(IncompatibleVector);
  });
});

describe("pipe", () => {
  it("chains array operations into a scalar", () => {
    const result = pipe(
      [3, 4],
      vector.add([0, 0]),
      vector.multiply(2),
      vector.normalise,
      vector.getMagnitude
    );
    expect(result).toBeCloseTo(1);
    expectTypeOf(result).toEqualTypeOf<number>();
  });

  it("keeps a typed array's type across a whole chain", () => {
    const result = pipe(
      new Float32Array([1, 2]),
      vector.add(1),
      vector.clamp(0, 2),
      vector.lerp(0.5, [0, 0])
    );
    const typed: Float32Array = result;
    expect(Array.from(typed)).toEqual([1, 1]);
  });
});
