// Parity test: JS forward pass vs PyTorch logits (fixtures.json). Run: node docs/test/parity.test.mjs
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildModel, predict } from '../nano.js';

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = JSON.parse(readFileSync(join(here, 'fixtures.json'), 'utf8'));
const toF32 = rows => Float32Array.from(rows.flat().map(v => (v === null ? NaN : v)));
let worst = 0, failed = false;

for (const [id, fx] of Object.entries(fixtures)) {
  const bin = readFileSync(join(here, '..', 'weights', `${id}.bin`));
  const manifest = JSON.parse(readFileSync(join(here, '..', 'weights', `${id}.json`), 'utf8'));
  const model = buildModel(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength), manifest);
  const t0 = performance.now();
  const { logits } = predict(model, toF32(fx.Xtrain), Float32Array.from(fx.ytrain), toF32(fx.Xtest), fx.F);
  const ms = performance.now() - t0;
  let maxd = 0;
  fx.logits.forEach((row, i) => row.forEach((v, k) => { maxd = Math.max(maxd, Math.abs(v - logits[2 * i + k])); }));
  worst = Math.max(worst, maxd);
  const ok = maxd < 1e-3;
  failed ||= !ok;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${id.padEnd(14)} max|dlogit| = ${maxd.toExponential(2)}  (${ms.toFixed(0)} ms)`);
}
console.log(`worst ${worst.toExponential(2)}`);
process.exit(failed ? 1 : 0);
