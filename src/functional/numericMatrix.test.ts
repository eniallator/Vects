import type { FillTuple } from "niall-utils";
import { describe, expect, expectTypeOf, it } from "vitest";

import { IncompatibleMatrix } from "../classes/Matrix/error.ts";
import { IncompatibleVector } from "../classes/Vector/error.ts";
import {
  columnSize,
  isNumericMatrix,
  mapMatrix,
  matrixAccessor,
  reduceMatrix,
  rowSize,
} from "./numericMatrix.ts";

describe("isNumericMatrix", () => {
  it("accepts rectangular lists of numeric arrays, including mixed kinds", () => {
    expect(
      isNumericMatrix([
        [1, 2],
        [3, 4],
      ])
    ).toBe(true);
    expect(isNumericMatrix([new Float32Array(2), [1, 2]])).toBe(true);
    expect(isNumericMatrix([[1], [2]] as const)).toBe(true);
  });

  it("accepts an empty list", () => {
    expect(isNumericMatrix([])).toBe(true);
  });

  it("rejects ragged rows", () => {
    expect(isNumericMatrix([[1, 2], [3]])).toBe(false);
  });

  it("rejects a flat array, non-array rows and non-numeric rows", () => {
    expect(isNumericMatrix([1, 2])).toBe(false);
    expect(isNumericMatrix("12")).toBe(false);
    expect(isNumericMatrix([["a"]])).toBe(false);
    expect(isNumericMatrix([new BigInt64Array(1)])).toBe(false);
  });
});

describe("rowSize and columnSize", () => {
  it("count rows and the first row's cells", () => {
    expect(
      rowSize([
        [1, 2, 3],
        [4, 5, 6],
      ])
    ).toBe(2);
    expect(
      columnSize([
        [1, 2, 3],
        [4, 5, 6],
      ])
    ).toBe(3);
  });

  it("have no columns when there are no rows", () => {
    expect(rowSize([])).toBe(0);
    expect(columnSize([])).toBe(0);
  });
});

describe("mapMatrix", () => {
  it("maps with the value, row and column", () => {
    expect(
      mapMatrix(
        [
          [0, 0],
          [0, 0],
        ],
        (value, row, column) => value + row * 10 + column
      )
    ).toEqual([
      [0, 1],
      [10, 11],
    ]);
  });

  it("keeps each row's own kind and does not mutate the input", () => {
    const input = [new Float32Array([1, 2]), [3, 4]];
    const result = mapMatrix(input, value => value + 1);
    expect(result[0]).toBeInstanceOf(Float32Array);
    expect(Array.isArray(result[1])).toBe(true);
    expect(input[1]).toEqual([3, 4]);
  });

  it("keeps tuple shapes in the types", () => {
    const result = mapMatrix(
      [
        [1, 2],
        [3, 4],
      ] as const,
      value => value * 2
    );
    expect(result).toEqual([
      [2, 4],
      [6, 8],
    ]);
    expectTypeOf(result).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 2>>();
    expectTypeOf(result).not.toEqualTypeOf<
      FillTuple<FillTuple<number, 3>, 1>
    >();
  });
});

describe("reduceMatrix", () => {
  it("visits cells row by row with their position", () => {
    const visited: [number, number, number][] = [];
    const total = reduceMatrix(
      [
        [1, 2],
        [3, 4],
      ],
      (acc, value, row, column) => {
        visited.push([value, row, column]);
        return acc + value;
      },
      10
    );
    expect(total).toBe(20);
    expect(visited).toEqual([
      [1, 0, 0],
      [2, 0, 1],
      [3, 1, 0],
      [4, 1, 1],
    ]);
  });
});

describe("matrixAccessor", () => {
  const matrix = [
    [1, 2, 3],
    [4, 5, 6],
  ];

  it("uses a number for every cell", () => {
    expect(matrixAccessor(matrix, 7)(1, 2)).toBe(7);
  });

  it("broadcasts a flat array with the column count along the rows", () => {
    const at = matrixAccessor(matrix, [10, 20, 30]);
    expect([at(0, 0), at(0, 2), at(1, 1)]).toEqual([10, 30, 20]);
  });

  it("broadcasts a flat array with the row count down the columns", () => {
    const at = matrixAccessor(matrix, new Float32Array([10, 20]));
    expect([at(0, 2), at(1, 0)]).toEqual([10, 20]);
  });

  it("broadcasts along the rows when the matrix is square", () => {
    const at = matrixAccessor(
      [
        [1, 2],
        [3, 4],
      ],
      [10, 20]
    );
    expect([at(0, 0), at(0, 1), at(1, 0)]).toEqual([10, 20, 10]);
  });

  it("throws for a flat array that fits neither", () => {
    expect(() => matrixAccessor(matrix, [1, 2, 3, 4])).toThrow(
      IncompatibleVector
    );
  });

  it("reads a matrix of the same shape cell by cell", () => {
    const at = matrixAccessor(matrix, [new Float32Array([7, 8, 9]), [1, 2, 3]]);
    expect([at(0, 1), at(1, 2)]).toEqual([8, 3]);
  });

  it("throws for a matrix of a different shape", () => {
    expect(() => matrixAccessor(matrix, [[1, 2, 3]])).toThrow(
      IncompatibleMatrix
    );
    expect(() =>
      matrixAccessor(matrix, [
        [1, 2],
        [3, 4],
      ])
    ).toThrow(IncompatibleMatrix);
  });
});
