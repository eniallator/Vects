export class IncompatibleMatrix extends Error {
  name = "IncompatibleMatrix" as const;
}

export const incompatibleMatrix = (
  rows: number,
  cols: number
): IncompatibleMatrix =>
  new IncompatibleMatrix(`Incompatible matrix of size ${rows}x${cols}`);

export class SingularMatrix extends Error {
  name = "SingularMatrix" as const;
}

export const singularMatrix = (): SingularMatrix =>
  new SingularMatrix("Matrix is singular and cannot be inverted");
