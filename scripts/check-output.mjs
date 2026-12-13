#!/usr/bin/env node
import { rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { attempt, raise } from "niall-utils/core";
import { mapFind } from "niall-utils/functional";
import * as tar from "tar";

import { run } from "./lib/proc.mjs";

const repoRoot = dirname(dirname(fileURLToPath(import.meta.url)));

const packCommands = [
  ["pnpm", ["pack", "--json"]],
  ["npm", ["pack", "--json"]],
  ["corepack", ["npm", "pack", "--json"]],
];

const tryPack = () =>
  mapFind(packCommands, ([command, args]) =>
    attempt(() => run(command, args, { cwd: repoRoot }))
  ) ?? raise(new Error("Failed to run npm pack."));

console.log("Packing package for inspection..");

const packed = JSON.parse(tryPack());
const tarballFile = Array.isArray(packed)
  ? packed[0].filename
  : packed.filename;
const tarball = resolve(repoRoot, tarballFile);

console.log(`Created tarball: ${tarballFile}`);

const paths = new Set();
let pkgJsonText;

await tar.list({
  file: tarball,
  onReadEntry: entry => {
    paths.add(entry.path);
    if (entry.path === "package/package.json") {
      pkgJsonText = entry.text();
    }
  },
});

const subpaths = ["classes", "functional"];

for (const expected of [
  "package/package.json",
  ...subpaths.flatMap(subpath => [
    `package/dist/${subpath}/index.js`,
    `package/dist/${subpath}/index.d.ts`,
  ]),
]) {
  if (!paths.has(expected)) {
    throw new Error(`Missing expected file: ${expected}`);
  }
}

const pkg = JSON.parse(await pkgJsonText);

if (
  !Array.isArray(pkg.files) ||
  !pkg.files.includes("dist") ||
  pkg.main != null ||
  pkg.types != null ||
  Object.keys(pkg.exports ?? {}).length !== subpaths.length ||
  subpaths.some(
    subpath =>
      pkg.exports[`./${subpath}`]?.import !== `./dist/${subpath}/index.js` ||
      pkg.exports[`./${subpath}`]?.types !== `./dist/${subpath}/index.d.ts`
  )
) {
  throw new Error("package.json contains invalid package entry fields.");
}

console.log("Package output inspection passed.");

rmSync(tarball, { force: true });
