// Paged decode attention: body of an MLX `metal_kernel` (the signature is
// generated from the inputs below; see `paged.rs`).
//
// Inputs:  q (T, Hq, D) · k_pool, v_pool (slots, Hkv, D) · tables (S, max_blocks)
//          rows (R, 3) = [q row, sequence, visible keys] · params [block_size,
//          max_blocks, Hkv] · scale
// Output:  out (R, Hq, D)
// Template: T (element type), D (head dim, multiple of 32), REP (Hq / Hkv),
//           NSG (simdgroups per threadgroup).
//
// One threadgroup per (row, kv head) serves the REP query heads sharing that
// kv head. Simdgroup `sg` folds blocks sg, sg + NSG, .. of the row's
// sequence into an online softmax (lane holds elements lane + 32 e); the NSG
// partials then merge in a fixed order. The reduction order depends only on
// the row's own key count and (REP, D), never on the rest of the batch, so
// results are batch-invariant. Softmax and accumulation in f32.

constexpr int E = D / 32;
const int r = threadgroup_position_in_grid.y;
const int h = threadgroup_position_in_grid.z;
const int sg = simdgroup_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;

const int bs = params[0];
const int max_blocks = params[1];
const int hkv = params[2];
const int hq = hkv * REP;
const int q_row = rows[3 * r];
const int seq = rows[3 * r + 1];
const int n = rows[3 * r + 2];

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

const int nblocks = (n + bs - 1) / bs;
for (int b = sg; b < nblocks; b += NSG) {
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

// Simdgroup 0 always holds block 0 (n >= 1), so `mx` is finite; empty
// simdgroups carry m = -inf, l = 0 and weigh exp(-inf) = 0.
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
  out[(size_t(r) * hq + h * REP + j) * D + d] = T(o / sum);
}
