import type { FillTuple } from "niall-utils";
import { pipe } from "niall-utils/functional";
import { describe, expect, expectTypeOf, it } from "vitest";

import { IncompatibleMatrix, SingularMatrix } from "../classes/Matrix/error.ts";
import { OutOfBounds } from "../classes/tensor/error.ts";
import { IncompatibleVector } from "../classes/Vector/error.ts";
import {
  matrix,
  vector,
  type MatrixElementwiseOp,
  type NumericMatrix,
  type SameMatrixShape,
} from "./index.ts";

const elementwiseCases: [
  string,
  MatrixElementwiseOp,
  number,
  number,
  number,
][] = [
  ["add", matrix.add, 5, 2, 7],
  ["sub", matrix.sub, 5, 2, 3],
  ["multiply", matrix.multiply, 5, 2, 10],
  ["divide", matrix.divide, 6, 2, 3],
  ["pow", matrix.pow, 3, 2, 9],
  ["mod", matrix.mod, -7, 3, -1],
  ["positiveMod", matrix.positiveMod, -7, 3, 2],
  ["min", matrix.min, 5, 2, 2],
  ["max", matrix.max, 5, 2, 5],
];

describe.each(elementwiseCases)("%s", (_, op, value, arg, expected) => {
  const data = [
    [value, value, value],
    [value, value, value],
  ];
  const result = [
    [expected, expected, expected],
    [expected, expected, expected],
  ];

  it("takes a number operand data-first", () => {
    expect(op(data, arg)).toEqual(result);
  });

  it("takes a matrix operand data-first", () => {
    expect(
      op(data, [
        [arg, arg, arg],
        [arg, arg, arg],
      ])
    ).toEqual(result);
  });

  it("is pipeable data-last", () => {
    expect(op(arg)(data)).toEqual(result);
  });

  it("keeps each row's kind", () => {
    const rows = op([new Float32Array([value]), [value]], arg);
    expect(rows[0]).toBeInstanceOf(Float32Array);
    expect(Array.isArray(rows[1])).toBe(true);
    expect(Array.from(rows[0] ?? [])).toEqual([expected]);
  });

  it("throws on a matrix operand of another shape or a bad flat operand", () => {
    expect(() => op(data, [[arg]])).toThrow(IncompatibleMatrix);
    expect(() => op(data, [arg, arg, arg, arg])).toThrow(IncompatibleVector);
  });
});

describe("broadcasting", () => {
  const data = [
    [10, 20, 30],
    [40, 50, 60],
  ];

  it("applies a flat array along the rows when it matches the column count", () => {
    expect(matrix.sub(data, [1, 2, 3])).toEqual([
      [9, 18, 27],
      [39, 48, 57],
    ]);
  });

  it("applies a flat array down the columns when it matches the row count", () => {
    expect(matrix.sub(data, [1, 2])).toEqual([
      [9, 19, 29],
      [38, 48, 58],
    ]);
  });

  it("applies a flat array along the rows when the matrix is square", () => {
    expect(
      matrix.sub(
        [
          [10, 20],
          [30, 40],
        ],
        [1, 2]
      )
    ).toEqual([
      [9, 18],
      [29, 38],
    ]);
  });
});

describe("clamp", () => {
  const data = [
    [-5, 5],
    [15, 25],
  ];

  it("clamps to number bounds", () => {
    expect(matrix.clamp(data, 0, 10)).toEqual([
      [0, 5],
      [10, 10],
    ]);
  });

  it("clamps to per-cell bounds and is pipeable data-last", () => {
    expect(matrix.clamp([0, 0], [10, 20])(data)).toEqual([
      [0, 5],
      [10, 20],
    ]);
  });

  it("throws on a bound of another shape", () => {
    expect(() => matrix.clamp(data, [[0]], 10)).toThrow(IncompatibleMatrix);
    expect(() => matrix.clamp(data, 0, [[10]])).toThrow(IncompatibleMatrix);
  });
});

describe("lerp", () => {
  it("interpolates towards a number or a matrix", () => {
    expect(matrix.lerp([[0, 10]], 0.5, 10)).toEqual([[5, 10]]);
    expect(matrix.lerp([[0, 10]], 1, [[2, 4]])).toEqual([[2, 4]]);
  });

  it("is pipeable data-last and keeps each row's kind", () => {
    const result = matrix.lerp(0.5, 10)([new Float64Array([0, 10])]);
    expect(result[0]).toBeInstanceOf(Float64Array);
    expect(Array.from(result[0] ?? [])).toEqual([5, 10]);
  });

  it("throws on an operand of another shape", () => {
    // @ts-expect-error a 1x1 operand does not fit a 1x2 matrix
    expect(() => matrix.lerp([[0, 10]], 0.5, [[1]])).toThrow(
      IncompatibleMatrix
    );
  });
});

type UnaryMatrixOp = <M extends NumericMatrix>(data: M) => SameMatrixShape<M>;

const unaryCases: [string, UnaryMatrixOp, number[][], number[][]][] = [
  [
    "abs",
    matrix.abs,
    [
      [-1, 2],
      [-3, 4],
    ],
    [
      [1, 2],
      [3, 4],
    ],
  ],
  ["floor", matrix.floor, [[1.5, -1.5]], [[1, -2]]],
  ["ceil", matrix.ceil, [[1.5, -1.5]], [[2, -1]]],
  ["getSign", matrix.getSign, [[-3, 0, 4]], [[-1, 0, 1]]],
];

describe.each(unaryCases)("%s", (_, op, input, expected) => {
  it("maps each cell", () => {
    expect(op(input)).toEqual(expected);
  });

  it("keeps each row's kind", () => {
    const result = op(input.map(row => new Float32Array(row)));
    expect(result.every(row => row instanceof Float32Array)).toBe(true);
    expect(result.map(row => Array.from(row))).toEqual(expected);
  });
});

describe("round", () => {
  it("rounds to whole numbers by default and to a number of digits", () => {
    expect(matrix.round([[1.4, -1.6]])).toEqual([[1, -2]]);
    expect(matrix.round([[1.26, 2.31]], 1)).toEqual([[1.3, 2.3]]);
  });

  it("is pipeable data-last with or without digits", () => {
    expect(matrix.round(1)([[1.26]])).toEqual([[1.3]]);
    expect(matrix.round()([[1.4]])).toEqual([[1]]);
    expect(pipe([[1.4, 2.6]], matrix.round())).toEqual([[1, 3]]);
  });
});

describe("reductions and shape", () => {
  const data = [
    [3, 1],
    [2, 4],
  ];

  it("sum adds every cell", () => {
    expect(matrix.sum(data)).toBe(10);
    expect(matrix.sum([])).toBe(0);
  });

  it("getMin and getMax find the extreme cells", () => {
    expect(matrix.getMin(data)).toBe(1);
    expect(matrix.getMax(data)).toBe(4);
  });

  it("reports the shape", () => {
    expect(matrix.rowSize([[1, 2, 3]])).toBe(1);
    expect(matrix.columnSize([[1, 2, 3]])).toBe(3);
    expect(matrix.isSquare(data)).toBe(true);
    expect(matrix.isSquare([[1, 2, 3]])).toBe(false);
  });
});

describe("row and column", () => {
  const data = [
    [1, 2, 3],
    [4, 5, 6],
  ];

  it("row returns a copy of a row, as the kind of array it is", () => {
    const rows = [new Uint8Array([1, 2]), [3, 4]];
    const first = matrix.row(rows, 0);
    expect(first).toBeInstanceOf(Uint8Array);
    expect(first).not.toBe(rows[0]);
    expect(Array.from(first)).toEqual([1, 2]);
    expect(matrix.row(1)(data)).toEqual([4, 5, 6]);
  });

  it("column returns a plain array", () => {
    expect(matrix.column(data, 1)).toEqual([2, 5]);
    expect(matrix.column(2)(data)).toEqual([3, 6]);
  });

  it("throws for an index that does not exist", () => {
    expect(() => matrix.row(data, 2)).toThrow(OutOfBounds);
    expect(() => matrix.row(data, -1)).toThrow(OutOfBounds);
    expect(() => matrix.column(data, 3)).toThrow(OutOfBounds);
    expect(() => matrix.column(data, -1)).toThrow(OutOfBounds);
    expect(() => matrix.column(data, 0.5)).toThrow(OutOfBounds);
  });
});

describe("setRow and setColumn", () => {
  const data = [
    [1, 2, 3],
    [4, 5, 6],
  ];

  it("setRow replaces a row with an array or fills it with a number", () => {
    expect(matrix.setRow(data, 0, [7, 8, 9])).toEqual([
      [7, 8, 9],
      [4, 5, 6],
    ]);
    expect(matrix.setRow(1, 0)(data)).toEqual([
      [1, 2, 3],
      [0, 0, 0],
    ]);
  });

  it("setColumn replaces a column with an array or fills it with a number", () => {
    expect(matrix.setColumn(data, 1, [7, 8])).toEqual([
      [1, 7, 3],
      [4, 8, 6],
    ]);
    expect(matrix.setColumn(2, 0)(data)).toEqual([
      [1, 2, 0],
      [4, 5, 0],
    ]);
  });

  it("keep each row's kind and do not mutate the input", () => {
    const rows = [new Float32Array([1, 2]), [3, 4]];
    const result = matrix.setRow(rows, 0, [9, 9]);
    expect(result[0]).toBeInstanceOf(Float32Array);
    expect(Array.from(rows[0] ?? [])).toEqual([1, 2]);
    expect(matrix.setColumn(rows, 0, [8, 8])[0]).toBeInstanceOf(Float32Array);
  });

  it("throw for a bad index or a replacement of the wrong size", () => {
    expect(() => matrix.setRow(data, 2, 0)).toThrow(OutOfBounds);
    expect(() => matrix.setRow(data, 0, [1, 2])).toThrow(IncompatibleMatrix);
    expect(() => matrix.setColumn(data, 3, 0)).toThrow(OutOfBounds);
    expect(() => matrix.setColumn(data, 0, [1, 2, 3])).toThrow(
      IncompatibleMatrix
    );
  });
});

describe("valueAt and with", () => {
  const data = [
    [1, 2],
    [3, 4],
  ];

  it("valueAt reads one cell", () => {
    expect(matrix.valueAt(data, 1, 0)).toBe(3);
    expect(matrix.valueAt(0, 1)(data)).toBe(2);
  });

  it("with replaces one cell without mutating the input", () => {
    expect(matrix.with(data, 1, 1, 9)).toEqual([
      [1, 2],
      [3, 9],
    ]);
    expect(matrix.with(0, 0, 7)(data)).toEqual([
      [7, 2],
      [3, 4],
    ]);
    expect(data).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("throw for a row or column that does not exist", () => {
    expect(() => matrix.valueAt(data, 2, 0)).toThrow(OutOfBounds);
    expect(() => matrix.valueAt(data, 0, 2)).toThrow(OutOfBounds);
    expect(() => matrix.with(data, 2, 0, 1)).toThrow(OutOfBounds);
    expect(() => matrix.with(data, 0, 2, 1)).toThrow(OutOfBounds);
  });
});

describe("concatRows and concatColumns", () => {
  it("concatRows appends the other's rows", () => {
    expect(
      matrix.concatRows(
        [[1, 2]],
        [
          [3, 4],
          [5, 6],
        ]
      )
    ).toEqual([
      [1, 2],
      [3, 4],
      [5, 6],
    ]);
    expect(matrix.concatRows([[3, 4]])([[1, 2]])).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("concatColumns appends the other's columns, keeping each row's kind", () => {
    const result = matrix.concatColumns(
      [new Uint8Array([1]), [2]],
      [[3, 4], [5]]
    );
    expect(result[0]).toBeInstanceOf(Uint8Array);
    expect(result.map(row => Array.from(row))).toEqual([
      [1, 3, 4],
      [2, 5],
    ]);
    expect(matrix.concatColumns([[9]])([[1]])).toEqual([[1, 9]]);
  });

  it("concatenate tuple types", () => {
    const rows = matrix.concatRows([[1, 2]], [[3, 4]]);
    expect(rows).toEqual([
      [1, 2],
      [3, 4],
    ]);
    expectTypeOf(rows).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 2>>();
    expectTypeOf(rows).not.toEqualTypeOf<FillTuple<FillTuple<number, 2>, 1>>();

    const columns = matrix.concatColumns([[1]], [[2]]);
    expect(columns).toEqual([[1, 2]]);
    expectTypeOf(columns).toEqualTypeOf<FillTuple<FillTuple<number, 2>, 1>>();
    expectTypeOf(columns).not.toEqualTypeOf<
      FillTuple<FillTuple<number, 1>, 1>
    >();
  });

  it("throw when the shapes do not line up", () => {
    // @ts-expect-error one column does not line up with two columns
    expect(() => matrix.concatRows([[1, 2]], [[1]])).toThrow(
      IncompatibleMatrix
    );
    // @ts-expect-error one row does not line up with two rows
    expect(() => matrix.concatColumns([[1], [2]], [[1]])).toThrow(
      IncompatibleMatrix
    );
  });
});

describe("equals", () => {
  it("is true for the same shape and cells, whatever the row kinds", () => {
    expect(matrix.equals([[1, 2]], [[1, 2]])).toBe(true);
    expect(matrix.equals([[1, 2]], [new Float32Array([1, 2])])).toBe(true);
    expect(matrix.equals([[1, 2]])([[1, 2]])).toBe(true);
  });

  it("is false for different cells or shapes", () => {
    expect(matrix.equals([[1, 2]], [[1, 3]])).toBe(false);
    expect(
      matrix.equals(
        [[1, 2]],
        [
          [1, 2],
          [3, 4],
        ]
      )
    ).toBe(false);
    expect(matrix.equals([[1, 2]], [[1]])).toBe(false);
  });
});

describe("linear algebra", () => {
  it("transpose flips rows and columns", () => {
    expect(
      matrix.transpose([
        [1, 2, 3],
        [4, 5, 6],
      ])
    ).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
  });

  it("product multiplies matrices", () => {
    const a = [
      [1, 2, 3],
      [4, 5, 6],
    ];
    const b = [
      [7, 8],
      [9, 10],
      [11, 12],
    ];
    expect(matrix.product(a, b)).toEqual([
      [58, 64],
      [139, 154],
    ]);
    expect(matrix.product(b)(a)).toEqual([
      [58, 64],
      [139, 154],
    ]);
  });

  it("product throws when the inner sizes differ", () => {
    // @ts-expect-error a 1x2 times a 1x2 has mismatched inner sizes
    expect(() => matrix.product([[1, 2]], [[1, 2]])).toThrow(
      IncompatibleMatrix
    );
  });

  it("transform multiplies a column vector (M * v)", () => {
    expect(
      matrix.transform(
        [
          [1, 2],
          [3, 4],
          [5, 6],
        ],
        [1, 1]
      )
    ).toEqual([3, 7, 11]);
    expect(
      matrix.transform(new Float32Array([2, 0]))([
        [1, 2],
        [3, 4],
      ])
    ).toEqual([2, 6]);
  });

  it("transform throws when the vector size differs", () => {
    // @ts-expect-error one component does not fit a two-column matrix
    expect(() => matrix.transform([[1, 2]], [1])).toThrow(IncompatibleVector);
  });

  it("vector.transform multiplies a row vector (v * M)", () => {
    expect(
      vector.transform(
        [1, 1, 1],
        [
          [1, 2],
          [3, 4],
          [5, 6],
        ]
      )
    ).toEqual([9, 12]);
    expect(
      vector.transform([
        [1, 2],
        [3, 4],
      ])([1, 0])
    ).toEqual([1, 2]);
  });

  it("vector.transform throws when the matrix has the wrong number of rows", () => {
    // @ts-expect-error two components need a two-row matrix
    expect(() => vector.transform([1, 2], [[1, 2]])).toThrow(
      IncompatibleMatrix
    );
  });

  it("vector.outer builds an outer product", () => {
    expect(vector.outer([1, 2], new Float32Array([3, 4, 5]))).toEqual([
      [3, 4, 5],
      [6, 8, 10],
    ]);
    expect(vector.outer([3, 4])([1, 2])).toEqual([
      [3, 4],
      [6, 8],
    ]);
  });
});

describe("trace, determinant and inverse", () => {
  const squares = {
    one: [[5]],
    two: [
      [4, 7],
      [2, 6],
    ],
    three: [
      [2, 0, 1],
      [1, 3, 2],
      [1, 1, 2],
    ],
    four: [
      [1, 0, 0, 0],
      [0, 2, 0, 0],
      [0, 0, 3, 0],
      [0, 0, 0, 4],
    ],
  };

  it("trace sums the diagonal", () => {
    expect(matrix.trace(squares.three)).toBe(7);
    expect(matrix.trace(squares.four)).toBe(10);
  });

  it("determinant works for every supported size", () => {
    // @ts-expect-error an empty list has no size, so it is not accepted as a square matrix
    expect(matrix.determinant([])).toBe(1);
    expect(matrix.determinant(squares.one)).toBe(5);
    expect(matrix.determinant(squares.two)).toBe(10);
    expect(matrix.determinant(squares.three)).toBe(6);
    expect(matrix.determinant(squares.four)).toBe(24);
  });

  it("inverse multiplied by the matrix is the identity", () => {
    for (const square of [
      squares.one,
      squares.two,
      squares.three,
      squares.four,
    ]) {
      const identity = matrix.product(square, matrix.inverse(square));
      identity.forEach((row, r) =>
        row.forEach((cell, c) => expect(cell).toBeCloseTo(r === c ? 1 : 0))
      );
    }
  });

  it("inverse of a 2x2 is exact", () => {
    const cells = matrix.inverse(squares.two).flat();
    expect(cells.map(cell => Number(cell.toFixed(10)))).toEqual([
      0.6, -0.7, -0.2, 0.4,
    ]);
  });

  it("inverse throws for a singular matrix", () => {
    expect(() =>
      matrix.inverse([
        [1, 2],
        [2, 4],
      ])
    ).toThrow(SingularMatrix);
  });

  it("throw for a matrix that is not square or is larger than 4x4", () => {
    const notSquare = [[1, 2, 3]];
    const tooLarge = matrix.identity(5);
    for (const operation of [
      matrix.trace,
      matrix.determinant,
      matrix.inverse,
    ]) {
      expect(() => operation(notSquare)).toThrow(IncompatibleMatrix);
      // @ts-expect-error a 5x5 matrix is larger than the 4x4 these accept
      expect(() => operation(tooLarge)).toThrow(IncompatibleMatrix);
    }

    // @ts-expect-error a 1x3 matrix is not square
    expect(() => matrix.trace([[1, 2, 3]])).toThrow(IncompatibleMatrix);
    expect(() =>
      // @ts-expect-error a 2x3 matrix is not square
      matrix.determinant([
        [1, 2, 3],
        [4, 5, 6],
      ])
    ).toThrow(IncompatibleMatrix);
    expect(() =>
      // @ts-expect-error a 3x2 matrix is not square
      matrix.inverse([
        [1, 2],
        [3, 4],
        [5, 6],
      ])
    ).toThrow(IncompatibleMatrix);
  });
});

describe("constructors", () => {
  it("fill, zero and one build matrices of a size", () => {
    expect(matrix.fill(2, 3, 7)).toEqual([
      [7, 7, 7],
      [7, 7, 7],
    ]);
    expect(matrix.zero(1, 2)).toEqual([[0, 0]]);
    expect(matrix.one(2, 1)).toEqual([[1], [1]]);
  });

  it("identity builds a square identity matrix", () => {
    expect(matrix.identity(3)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
  });

  it("randomNormalised has a Frobenius norm of 1", () => {
    expect(Math.hypot(...matrix.randomNormalised(3, 2).flat())).toBeCloseTo(1);
  });

  it("fromVector lays a vector out as a row (default) or a column", () => {
    expect(matrix.fromVector([1, 2, 3])).toEqual([[1, 2, 3]]);
    expect(matrix.fromVector(new Float32Array([1, 2]), "column")).toEqual([
      [1],
      [2],
    ]);
  });

  it("rotation2D rotates a quarter turn", () => {
    const cells = matrix.rotation2D(Math.PI / 2).flat();
    expect(cells.map(cell => Math.round(cell))).toEqual([0, -1, 1, 0]);
  });

  it("rotation3D about an axis agrees with the 2D rotation about z", () => {
    const rotated = matrix.rotation3D([0, 0, 5], Math.PI / 2);
    const flat = matrix.rotation2D(Math.PI / 2);
    expect(rotated[0][0]).toBeCloseTo(flat[0][0]);
    expect(rotated[0][1]).toBeCloseTo(flat[0][1]);
    expect(rotated[1][0]).toBeCloseTo(flat[1][0]);
    expect(rotated[2][2]).toBeCloseTo(1);
  });

  it("rotation3D takes a number axis and throws for the wrong axis size", () => {
    expect(matrix.rotation3D(1, 0)).toEqual(matrix.identity(3));
    expect(() => matrix.rotation3D([1, 0], 1)).toThrow(IncompatibleVector);
  });

  it("rotationInPlane rotates within the plane of two axes", () => {
    const rotated = matrix.rotationInPlane(3, 0, 2, Math.PI / 2);
    expect(rotated[1]).toEqual([0, 1, 0]);
    expect(rotated[0]?.map(cell => Math.round(cell))).toEqual([0, 0, -1]);
    expect(rotated[2]?.map(cell => Math.round(cell))).toEqual([1, 0, 0]);
  });
});

describe("pipe", () => {
  it("chains matrix operations and keeps a row's kind across the chain", () => {
    const result = pipe(
      [new Float32Array([1, 2]), new Float32Array([3, 4])],
      matrix.add(1),
      matrix.clamp(0, 4),
      matrix.setColumn(0, 0)
    );
    expect(result.every(row => row instanceof Float32Array)).toBe(true);
    expect(result.map(row => Array.from(row))).toEqual([
      [0, 3],
      [0, 4],
    ]);
  });

  it("chains into a scalar", () => {
    expect(
      pipe(
        [
          [1, 2],
          [3, 4],
        ],
        matrix.multiply(2),
        matrix.sum
      )
    ).toBe(20);
  });
});
