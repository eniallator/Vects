import { tuple, unsafeTag, type FillTuple, type Tagged } from "niall-utils";
import { describe, expect, expectTypeOf, it } from "vitest";

import { IncompatibleVector } from "../classes/Vector/error.ts";
import {
  componentAccessor,
  isNumericArray,
  mapNumeric,
} from "./numericArray.ts";

const typedArrayConstructors = tuple(
  Int8Array,
  Uint8Array,
  Uint8ClampedArray,
  Int16Array,
  Uint16Array,
  Int32Array,
  Uint32Array,
  Float32Array,
  Float64Array
);

describe("isNumericArray", () => {
  it("accepts plain, readonly and empty arrays of numbers", () => {
    expect(isNumericArray([1, 2, 3])).toBe(true);
    expect(isNumericArray([] as const)).toBe(true);
  });

  it.each(typedArrayConstructors)("accepts %o", Constructor => {
    expect(isNumericArray(new Constructor(3))).toBe(true);
  });

  it("rejects bigint typed arrays, other views and non-arrays", () => {
    expect(isNumericArray(new BigInt64Array(2))).toBe(false);
    expect(isNumericArray(new BigUint64Array(2))).toBe(false);
    expect(isNumericArray(new DataView(new ArrayBuffer(2)))).toBe(false);
    expect(isNumericArray(1)).toBe(false);
    expect(isNumericArray("12")).toBe(false);
    expect(isNumericArray({ length: 1, 0: 1 })).toBe(false);
  });

  it("rejects arrays holding anything other than numbers", () => {
    expect(isNumericArray([1, "2"])).toBe(false);
    expect(isNumericArray([[1]])).toBe(false);
  });
});

describe("mapNumeric", () => {
  it("maps with the value and index", () => {
    expect(mapNumeric([5, 5, 5], (value, index) => value + index)).toEqual([
      5, 6, 7,
    ]);
  });

  it("does not mutate the input", () => {
    const input = [1, 2];
    mapNumeric(input, value => value + 1);
    expect(input).toEqual([1, 2]);
  });

  it.each(typedArrayConstructors)(
    "returns the same type as %o",
    Constructor => {
      const result = mapNumeric(new Constructor(2), () => 1);
      expect(result).toBeInstanceOf(Constructor);
      expect(result).not.toBeInstanceOf(Array);
    }
  );

  it("applies the typed array's own coercion", () => {
    expect(Array.from(mapNumeric(new Uint8Array(1), () => 256))).toEqual([0]);
    expect(Array.from(mapNumeric(new Uint8ClampedArray(1), () => 256))).toEqual(
      [255]
    );
  });

  it("keeps tuple lengths and drops readonly in the types", () => {
    const pair = mapNumeric([1, 2] as const, value => value * 2);
    expect(pair).toEqual([2, 4]);
    expectTypeOf(pair).toEqualTypeOf<FillTuple<number, 2>>();
    expectTypeOf(pair).not.toEqualTypeOf<FillTuple<number, 3>>();

    const typed = mapNumeric(new Float32Array([1]), value => value);
    expect(Array.from(typed)).toEqual([1]);
    expectTypeOf(typed).toEqualTypeOf<Float32Array<ArrayBuffer>>();
  });

  it("keeps a tag on plain arrays, tuples and typed arrays", () => {
    type Plain = Tagged<number[], "Plain">;
    type Pair = Tagged<[number, number], "Pair">;
    type Typed = Tagged<Float32Array<ArrayBuffer>, "Typed">;

    const plain = unsafeTag<Plain>()([1, 2]);
    expectTypeOf(mapNumeric(plain, value => value)).toEqualTypeOf<Plain>();

    const pair = unsafeTag<Pair>()([1, 2]);
    expectTypeOf(mapNumeric(pair, value => value)).toEqualTypeOf<Pair>();

    const typed = unsafeTag<Typed>()(new Float32Array(1));
    expectTypeOf(mapNumeric(typed, value => value)).toEqualTypeOf<Typed>();
  });
});

describe("componentAccessor", () => {
  it("applies a number to every component", () => {
    const at = componentAccessor(3, 7);
    expect([at(0), at(1), at(2)]).toEqual([7, 7, 7]);
  });

  it("reads an array component-by-component", () => {
    const at = componentAccessor(2, new Float32Array([4, 5]));
    expect([at(0), at(1)]).toEqual([4, 5]);
  });

  it("throws when the array size differs", () => {
    expect(() => componentAccessor(2, [1, 2, 3])).toThrow(IncompatibleVector);
  });
});
