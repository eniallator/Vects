import { pipe, type FillTuple } from "niall-utils";
import { describe, expect, expectTypeOf, it } from "vitest";

import type { AnyComponents } from "../classes/tensor/types.ts";
import { matrix, vector } from "./index.ts";

describe("arity of vector results", () => {
  it("is kept for an array literal, directly and data-last", () => {
    const direct = vector.add([1, 2], 10);
    expect(direct).toEqual([11, 12]);
    expectTypeOf(direct).toEqualTypeOf<FillTuple<number, 2>>();

    const dataLast = vector.add(10)([1, 2]);
    expect(dataLast).toEqual([11, 12]);
    expectTypeOf(dataLast).toEqualTypeOf<FillTuple<number, 2>>();

    const normalised = vector.normalise([3, 4]);
    expect(normalised).toEqual([0.6, 0.8]);
    expectTypeOf(normalised).toEqualTypeOf<FillTuple<number, 2>>();
    expectTypeOf(normalised).not.toEqualTypeOf<FillTuple<number, 3>>();
  });

  it("is computed for concat", () => {
    const joined = vector.concat([1, 2], [3]);
    expect(joined).toEqual([1, 2, 3]);
    expectTypeOf(joined).toEqualTypeOf<FillTuple<number, 3>>();
    expectTypeOf(joined).not.toEqualTypeOf<FillTuple<number, 2>>();
  });

  it("is computed for transform and outer", () => {
    const transformed = vector.transform(
      [1, 2],
      [
        [1, 2, 3],
        [4, 5, 6],
      ]
    );
    expect(transformed).toEqual([9, 12, 15]);
    expectTypeOf(transformed).toEqualTypeOf<FillTuple<number, 3>>();

    const outer = vector.outer([1, 2], [3, 4, 5]);
    expect(outer).toEqual([
      [3, 4, 5],
      [6, 8, 10],
    ]);
    expectTypeOf(outer).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 2>>();
    expectTypeOf(outer).not.toEqualTypeOf<FillTuple<FillTuple<number, 3>, 3>>();
  });

  it("falls back to a non-empty array when the size is not known", () => {
    const unknown = vector.add([1, 2] as number[], 1);
    expect(unknown).toEqual([2, 3]);
    expectTypeOf(unknown).toEqualTypeOf<number[]>();

    const concatenated = vector.concat([1, 2] as number[], [3]);
    expect(concatenated).toEqual([1, 2, 3]);
    expectTypeOf(concatenated).toEqualTypeOf<AnyComponents>();
  });
});

describe("arity of matrix results", () => {
  it("is kept for a matrix literal", () => {
    const added = matrix.add(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      1
    );
    expect(added).toEqual([
      [2, 3, 4],
      [5, 6, 7],
    ]);
    expectTypeOf(added).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 2>>();
    expectTypeOf(added).not.toEqualTypeOf<FillTuple<FillTuple<number, 3>, 3>>();
  });

  it("is computed for transpose, product, transform and column", () => {
    const transposed = matrix.transpose([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(transposed).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
    expectTypeOf(transposed).toEqualTypeOf<
      FillTuple<FillTuple<number, 2>, 3>
    >();
    expectTypeOf(transposed).not.toEqualTypeOf<
      FillTuple<FillTuple<number, 3>, 2>
    >();

    const product = matrix.product(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      [
        [1, 2],
        [3, 4],
        [5, 6],
      ]
    );
    expect(product).toEqual([
      [22, 28],
      [49, 64],
    ]);
    expectTypeOf(product).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 2>>();

    const transformed = matrix.transform(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      [1, 1, 1]
    );
    expect(transformed).toEqual([6, 15]);
    expectTypeOf(transformed).toEqualTypeOf<FillTuple<number, 2>>();

    const column = matrix.column(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      0
    );
    expect(column).toEqual([1, 4]);
    expectTypeOf(column).toEqualTypeOf<FillTuple<number, 2>>();
  });

  it("is computed for concatColumns", () => {
    const joined = matrix.concatColumns(
      [[1], [2]],
      [
        [3, 4],
        [5, 6],
      ]
    );
    expect(joined).toEqual([
      [1, 3, 4],
      [2, 5, 6],
    ]);
    expectTypeOf(joined).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 2>>();
  });

  it("is computed for the constructors", () => {
    const identity = matrix.identity(3);
    expect(identity).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
    expectTypeOf(identity).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 3>>();
    expectTypeOf(identity).not.toEqualTypeOf<
      FillTuple<FillTuple<number, 2>, 2>
    >();

    const filled = matrix.fill(2, 3, 7);
    expect(filled).toEqual([
      [7, 7, 7],
      [7, 7, 7],
    ]);
    expectTypeOf(filled).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 2>>();

    const zero = matrix.zero(3, 2);
    expect(zero).toEqual([
      [0, 0],
      [0, 0],
      [0, 0],
    ]);
    expectTypeOf(zero).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 3>>();

    const one = matrix.one(1, 2);
    expect(one).toEqual([[1, 1]]);
    expectTypeOf(one).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 1>>();

    const random = matrix.randomNormalised(2, 2);
    expect(random).toHaveLength(2);
    expectTypeOf(random).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 2>>();

    const plane = matrix.rotationInPlane(3, 0, 1, 0);
    expect(plane).toEqual([
      [1, -0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
    expectTypeOf(plane).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 3>>();

    const row = matrix.fromVector([1, 2, 3]);
    expect(row).toEqual([[1, 2, 3]]);
    expectTypeOf(row).toEqualTypeOf<FillTuple<FillTuple<number, 3>, 1>>();

    const column = matrix.fromVector([1, 2, 3], "column");
    expect(column).toEqual([[1], [2], [3]]);
    expectTypeOf(column).toEqualTypeOf<FillTuple<FillTuple<number, 1>, 3>>();
  });

  it("falls back to arrays when the size is not known", () => {
    const size = 3 as number;
    const identity = matrix.identity(size);
    expect(identity).toHaveLength(3);
    expectTypeOf(identity).toMatchTypeOf<number[][]>();
  });
});

describe("arity through pipe", () => {
  it("is kept when the input is a literal", () => {
    const result = pipe([1, 2], vector.add(1), vector.multiply(2));
    expect(result).toEqual([4, 6]);
    expectTypeOf(result).toEqualTypeOf<FillTuple<number, 2>>();
  });
});
