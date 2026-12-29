import { endianness } from 'node:os';
import { check, expectResponse } from './errors.js';

const littleEndian = endianness() === 'LE';

function floats(bytes: Buffer): Float32Array {
  if (!littleEndian) bytes.swap32();
  if (bytes.byteOffset % 4 === 0)
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const copy = new Float32Array(bytes.byteLength / 4);
  new Uint8Array(copy.buffer).set(bytes);
  return copy;
}

function finiteFloats(row: Float32Array) {
  for (let i = 0; i < row.length; i++) {
    if (!Number.isFinite(row[i])) expectResponse(false, 'Expected finite float32 embedding values.');
  }
  return row;
}

function values(vector: unknown, width?: number): number[] | Float32Array {
  if (typeof vector === 'string') {
    const bytes = Buffer.from(vector, 'base64');
    expectResponse(
      bytes.length > 0 && bytes.length % 4 === 0 && bytes.toString('base64') === vector,
      'Invalid base64 embedding.',
    );
    expectResponse(width === undefined || bytes.length === width * 4, 'Unexpected embedding dimension.');
    return finiteFloats(floats(bytes));
  }
  expectResponse(Array.isArray(vector) && vector.length, 'Invalid embedding vector.');
  expectResponse(width === undefined || vector.length === width, 'Unexpected embedding dimension.');
  for (let i = 0; i < vector.length; i++) {
    if (!Number.isFinite(vector[i])) expectResponse(false, 'Invalid embedding vector.');
  }
  return vector;
}

function toFloat32(row: number[] | Float32Array) {
  return row instanceof Float32Array ? row : finiteFloats(new Float32Array(row));
}

/** Use the first actual width when the request leaves the dimension up to the model. */
export function vectorEncoder(base64: boolean, dimensions?: number) {
  return (vector: unknown): string | number[] => {
    const row = values(vector, dimensions);
    dimensions ??= row.length;
    if (base64) {
      if (typeof vector === 'string') return vector;
      const bytes = Buffer.from(toFloat32(row).buffer);
      if (!littleEndian) bytes.swap32();
      return bytes.toString('base64');
    }
    if (Array.isArray(row)) return row;
    const result = new Array<number>(row.length);
    for (let i = 0; i < row.length; i++) result[i] = row[i]!;
    return result;
  };
}

export interface EmbeddingMatrix {
  data: Float32Array;
  rows: number;
  dimensions: number;
}

/** Unpack indexed numeric or base64 embeddings into one row-major float32 buffer. */
export function embeddingMatrix(
  response: {
    readonly data: readonly { readonly index: number; readonly embedding: readonly number[] | string }[];
  },
  { out }: { out?: Float32Array } = {},
): EmbeddingMatrix {
  const items = response.data;
  expectResponse(Array.isArray(items) && items.length, 'Expected embedding rows.');
  const rows = items.length;
  const vectors = new Array<Float32Array>(rows);
  let dimensions: number | undefined;
  for (const item of items) {
    const index = item?.index;
    expectResponse(
      Number.isInteger(index) && index >= 0 && index < rows && !Object.hasOwn(vectors, index),
      'Invalid embedding index.',
    );
    const row = toFloat32(values(item.embedding, dimensions));
    dimensions ??= row.length;
    vectors[index] = row;
  }
  const size = rows * dimensions!;
  check(
    out === undefined || (out instanceof Float32Array && out.length === size),
    'Provide one float32 output slot per embedding component.',
  );
  // Validate every row before modifying caller-owned storage.
  const data = out ?? new Float32Array(size);
  for (let i = 0; i < rows; i++) data.set(vectors[i]!, i * dimensions!);
  return { data, rows, dimensions: dimensions! };
}
