export class IncompatibleVector extends Error {
  name = "IncompatibleVector" as const;
}

export const incompatibleVector = (size: number): IncompatibleVector =>
  new IncompatibleVector(`Incompatible vector of size ${size}`);
