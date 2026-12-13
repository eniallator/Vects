export class IncompatibleOperation extends Error {
  name = "IncompatibleOperation" as const;
}

export const incompatibleOperation = (
  size: number,
  isMin: boolean = false
): IncompatibleOperation =>
  new IncompatibleOperation(`Requires ${isMin ? "at least " : ""}size ${size}`);

export class OutOfBounds extends Error {
  name = "OutOfBounds" as const;
}

export const outOfBounds = (index: number, size: number): OutOfBounds =>
  new OutOfBounds(`Index ${index} out of bounds for size ${size}`);
