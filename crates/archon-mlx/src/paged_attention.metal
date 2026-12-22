// Paged decode attention, split-KV: body of an MLX `metal_kernel` (the
// signature is generated from the inputs below; see `paged.rs`).
//
// Inputs:  q (T, Hq, D) · k_pool, v_pool (slots, Hkv, D) · tables (S, max_blocks)
//          work (W, 4) = [q row, sequence, visible keys, partition] · params
//          [block_size, max_blocks, Hkv, partition blocks] · scale
// Outputs: pm, pl (W, Hq) f32 · pacc (W, Hq, D) f32 — per partition the
//          running max, the softmax denominator and the unnormalized output
//          (relative to pm); `archon_paged_merge` combines partitions.
// Template: T (element type), D (head dim, multiple of 32), REP (Hq / Hkv),
//           NSG (simdgroups per threadgroup).
//
// One threadgroup per (work item, kv head) serves the REP query heads
// sharing that kv head over the blocks of one partition. Simdgroup `sg`
// folds the partition's blocks sg, sg + NSG, .. into an online softmax
// (lane holds elements lane + 32 e); the NSG partials then merge in a fixed
// order. Partitions are a fixed number of blocks and the merge visits them
// in order, so the reduction order depends only on the row's own key count
// and (REP, D, block size), never on the rest of the batch: results are
// batch-invariant. Softmax and accumulation in f32.

constexpr int E = D / 32;
const int r = threadgroup_position_in_grid.y;
const int h = threadgroup_position_in_grid.z;
const int sg = simdgroup_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;

const int bs = params[0];
const int max_blocks = params[1];
const int hkv = params[2];
const int part_blocks = params[3];
const int hq = hkv * REP;
const int q_row = work[4 * r];
const int seq = work[4 * r + 1];
const int n = work[4 * r + 2];
const int part = work[4 * r + 3];

float qv[REP][E];
float m[REP];
float l[REP];
float acc[REP][E];
for (int j = 0; j < REP; ++j) {
  const size_t qo = (size_t(q_row) * hq + h * REP + j) * D + lane;
  for (int e = 0; e < E; ++e) {
    qv[j][e] = scale * float(q[qo + 32 * e]);
    acc[j][e] = 0.0f;
  }
  m[j] = -INFINITY;
  l[j] = 0.0f;
}

const int first = part * part_blocks;
const int nblocks = min((n + bs - 1) / bs, first + part_blocks);
for (int b = first + sg; b < nblocks; b += NSG) {
  const size_t base = size_t(tables[seq * max_blocks + b]) * bs;
  const int len = min(bs, n - b * bs);
  for (int i = 0; i < len; ++i) {
    const size_t off = ((base + i) * hkv + h) * D + lane;
    float kv[E];
    float vv[E];
    for (int e = 0; e < E; ++e) {
      kv[e] = float(k_pool[off + 32 * e]);
      vv[e] = float(v_pool[off + 32 * e]);
    }
    for (int j = 0; j < REP; ++j) {
      float s = 0.0f;
      for (int e = 0; e < E; ++e) {
        s += qv[j][e] * kv[e];
      }
      s = simd_sum(s);
      const float mn = max(m[j], s);
      const float c = exp(m[j] - mn);
      const float p = exp(s - mn);
      l[j] = l[j] * c + p;
      for (int e = 0; e < E; ++e) {
        acc[j][e] = acc[j][e] * c + p * vv[e];
      }
      m[j] = mn;
    }
  }
}

threadgroup float tm[NSG * REP];
threadgroup float tl[NSG * REP];
threadgroup float tacc[NSG * REP * D];
for (int j = 0; j < REP; ++j) {
  if (lane == 0) {
    tm[sg * REP + j] = m[j];
    tl[sg * REP + j] = l[j];
  }
  for (int e = 0; e < E; ++e) {
    tacc[(sg * REP + j) * D + 32 * e + lane] = acc[j][e];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Simdgroup 0 always holds the partition's first block, so `mx` is finite;
// empty simdgroups carry m = -inf, l = 0 and weigh exp(-inf) = 0.
for (int idx = sg * 32 + lane; idx < REP * D; idx += NSG * 32) {
  const int j = idx / D;
  const int d = idx % D;
  float mx = -INFINITY;
  for (int g = 0; g < NSG; ++g) {
    mx = max(mx, tm[g * REP + j]);
  }
  float sum = 0.0f;
  float o = 0.0f;
  for (int g = 0; g < NSG; ++g) {
    const float w = exp(tm[g * REP + j] - mx);
    sum += tl[g * REP + j] * w;
    o += tacc[(g * REP + j) * D + d] * w;
  }
  const size_t at = size_t(r) * hq + h * REP + j;
  pacc[at * D + d] = o;
  if (d == 0) {
    pm[at] = mx;
    pl[at] = sum;
  }
}
