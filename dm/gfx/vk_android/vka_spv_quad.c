// vka_spv_fs_quad_bfly: a pixel shader's width-4 SHFL.BFLY derivatives as quad swaps (plain C, no Vulkan: unit-tested by dm/tools/tests/test_vka_fs_quad_bfly.py).
//
// Nintendo's NVN2 material shaders (Ocarina of Time's TerrainGround 2a712d1a62f11442 and 2,797 pixel shaders in its library) compute manual 2x2 screen-space derivatives
// with Maxwell / Ampere SHFL.BFLY(v, 1|2|3, 0x1c03) and sign tables indexed by (SubgroupLocalInvocationId & 3), without SPIR-V DerivativeControl or GroupNonUniformQuad.
// On Adreno / Turnip (ir3), OpGroupNonUniformShuffle alone does not keep 2x2 quad helper invocations alive or quad-aligned across OpKill and early-Z edges: boundary lanes
// pair across unrelated pixels, feeding huge gradients into cotangent_frame InverseSqrt and baking FP16_MAX (65,024) spikes into dynamic environment cubemaps and SH probes.
//
// Where a Fragment module calls a 4-parameter SHFL.BFLY helper (val, xor_mask, clamp_seg, valid_out) with constant clamp_seg 0x1c03 (7171: width 4) and constant xor_mask
// 1, 2 or 3, each call becomes *valid_out = -1 and OpGroupNonUniformQuadSwap (direction 0 horizontal, 1 vertical, 2 diagonal), and each (SubgroupLocalInvocationId & 3)
// outside the helper becomes ((uint(gl_FragCoord.y) & 1u) << 1u) | (uint(gl_FragCoord.x) & 1u), matching Vulkan's raster quad order.
#include "vka_spvpatch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    OpEntryPoint = 15, OpCapability = 17, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypePointer = 32,
    OpConstant = 43, OpFunction = 54, OpFunctionParameter = 55, OpFunctionEnd = 56, OpFunctionCall = 57,
    OpVariable = 59, OpLoad = 61, OpStore = 62, OpAccessChain = 65, OpDecorate = 71, OpConvertFToU = 109,
    OpBitcast = 124, OpShiftLeftLogical = 196, OpBitwiseOr = 197, OpBitwiseXor = 198, OpBitwiseAnd = 199,
    OpLabel = 248, OpReturnValue = 254, OpGroupNonUniformShuffle = 345, OpGroupNonUniformQuadSwap = 366
};
enum {
    ExecFragment = 4, SCInput = 1, SCFunction = 7, DecBuiltIn = 11, BIFiragCoord = 15, BILane = 41,
    CapQuad = 68, BFLY_WIDTH4 = 0x1c03u, MAX_HELPERS = 8
};

typedef struct { const uint32_t *w; size_t nw; uint32_t bound; uint32_t *def; uint8_t *lane; } qb_mod;
typedef struct { uint32_t fn, ret_t, store_t, p0, p3, calls, rem; size_t start, end; } qb_helper;
typedef struct { uint32_t *w; size_t n, cap; } qb_vec;

static const uint32_t *qb_ins(const qb_mod *m, uint32_t id) { return id && id < m->bound && m->def[id] ? m->w + m->def[id] : NULL; }
static uint32_t qb_strip(const qb_mod *m, uint32_t id) {
    for (int n = 0; n < 16; n++) { const uint32_t *x = qb_ins(m, id); if (!x || (x[0] & 0xffff) != OpBitcast) break; id = x[3]; }
    return id;
}
static int qb_const(const qb_mod *m, uint32_t id, uint32_t *v) {
    const uint32_t *x = qb_ins(m, qb_strip(m, id));
    if (!x || (x[0] & 0xffff) != OpConstant || (x[0] >> 16) != 4) return 0;
    *v = x[3]; return 1;
}
static int qb_is_32(const qb_mod *m, uint32_t tid) {
    const uint32_t *t = qb_ins(m, tid);
    if (!t) return 0;
    uint32_t op = t[0] & 0xffff, len = t[0] >> 16;
    return (op == OpTypeInt && len == 4 && t[2] == 32) || (op == OpTypeFloat && len == 3 && t[2] == 32);
}
static int qb_is_i32_any(const qb_mod *m, uint32_t tid) {
    const uint32_t *t = qb_ins(m, tid);
    return t && (t[0] & 0xffff) == OpTypeInt && (t[0] >> 16) == 4 && t[2] == 32;
}
static int qb_lane_and3(const qb_mod *m, const uint32_t *ins) {
    if ((ins[0] & 0xffff) != OpBitwiseAnd || (ins[0] >> 16) != 5 || !qb_is_i32_any(m, ins[1])) return 0;
    for (int s = 0; s < 2; s++) {
        uint32_t c; const uint32_t *l = qb_ins(m, qb_strip(m, ins[3 + s]));
        if (qb_const(m, ins[4 - s], &c) && c == 3u && l && (l[0] & 0xffff) == OpLoad && l[3] < m->bound && m->lane[l[3]]) return 1;
    }
    return 0;
}
static int qb_put(qb_vec *v, const uint32_t *x, size_t n) {
    if (v->n + n > v->cap) {
        size_t c = v->cap ? v->cap : 4096;
        while (c < v->n + n) c *= 2;
        uint32_t *p = realloc(v->w, c * 4);
        if (!p) return 0;
        v->w = p; v->cap = c;
    }
    memcpy(v->w + v->n, x, n * 4); v->n += n; return 1;
}

uint32_t *vka_spv_fs_quad_bfly(const uint32_t *w, size_t nw, size_t *out_nw, int *swaps, int *lanes, char *err, size_t errn) {
    *swaps = 0; *lanes = 0; if (errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not a SPIR-V module"); return NULL; }
    qb_mod m = {w, nw, w[3], calloc(w[3] ? w[3] : 1, sizeof(uint32_t)), calloc(w[3] ? w[3] : 1, 1)};
    uint32_t *o = NULL; qb_vec v = {0};
    if (!m.def || !m.lane) { snprintf(err, errn, "out of memory"); goto done; }

    uint32_t u32 = 0, f32 = 0, v4f = 0, ptr_in_v4f = 0, ptr_in_f32 = 0, fc_cand = 0, fc_var = 0;
    int has_quad = 0, is_frag = 0;
    size_t cap_end = 0, ep_at = 0, dec_end = 0, fn_at = 0;

    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { snprintf(err, errn, "a malformed instruction at word %zu", i); goto done; }
        uint32_t res = (op == OpTypeInt || op == OpTypeFloat || op == OpTypeVector || op == OpTypePointer) ? (len >= 2 ? w[i + 1] : 0)
                     : (op == OpConstant || op == OpVariable || op == OpLoad || op == OpBitcast) ? (len >= 4 ? w[i + 2] : 0) : 0;
        if (res && res < m.bound) m.def[res] = (uint32_t)i;
        if (!fn_at) {
            if (op == OpCapability && len == 2) { cap_end = i + len; if (w[i + 1] == CapQuad) has_quad = 1; }
            else if (op == OpEntryPoint && len >= 4 && w[i + 1] == ExecFragment && !is_frag) { is_frag = 1; ep_at = i; }
            else if (op == OpDecorate) {
                dec_end = i + len;
                if (len == 4 && w[i + 2] == DecBuiltIn && w[i + 1] < m.bound) {
                    if (w[i + 3] == BILane) m.lane[w[i + 1]] = 1;
                    else if (w[i + 3] == BIFiragCoord && !fc_cand) fc_cand = w[i + 1];
                }
            } else if (op == OpTypeInt && len == 4 && w[i + 2] == 32 && !w[i + 3] && !u32) u32 = w[i + 1];
            else if (op == OpTypeFloat && len == 3 && w[i + 2] == 32 && !f32) f32 = w[i + 1];
            else if (op == OpTypeVector && len == 4 && f32 && w[i + 2] == f32 && w[i + 3] == 4 && !v4f) v4f = w[i + 1];
            else if (op == OpTypePointer && len == 4 && w[i + 2] == SCInput) {
                if (v4f && w[i + 3] == v4f && !ptr_in_v4f) ptr_in_v4f = w[i + 1];
                else if (f32 && w[i + 3] == f32 && !ptr_in_f32) ptr_in_f32 = w[i + 1];
            } else if (op == OpFunction) fn_at = i;
        }
        i += len;
    }
    if (!is_frag || !fn_at || !cap_end) goto done;
    if (fc_cand) {
        const uint32_t *fv = qb_ins(&m, fc_cand);
        if (fv && (fv[0] & 0xffff) == OpVariable && (fv[0] >> 16) >= 4 && fv[3] == SCInput && ptr_in_v4f && fv[1] == ptr_in_v4f) fc_var = fc_cand;
    }

    qb_helper hp[MAX_HELPERS]; int nh = 0;
    for (size_t i = fn_at; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpFunction && len == 5) {
            size_t fstart = i, j = i + len;
            uint32_t fn_id = w[i + 2], ret_t = w[i + 1], pt[4] = {0}, pid[4] = {0};
            int np = 0;
            while (j < nw && (w[j] & 0xffff) == OpFunctionParameter && (w[j] >> 16) == 3) {
                if (np < 4) { pt[np] = w[j + 1]; pid[np] = w[j + 2]; }
                np++; j += 3;
            }
            int has_shuf = 0, has_xor = 0, has_store = 0;
            for (; j < nw; j += w[j] >> 16) {
                uint32_t bop = w[j] & 0xffff, blen = w[j] >> 16;
                if (bop == OpFunctionEnd) { j += blen; break; }
                if (np == 4) {
                    if (bop == OpGroupNonUniformShuffle && blen == 6) has_shuf = 1;
                    else if (bop == OpBitwiseXor && blen == 5 && (qb_strip(&m, w[j + 3]) == pid[1] || qb_strip(&m, w[j + 4]) == pid[1])) has_xor = 1;
                    else if (bop == OpStore && blen >= 3 && w[j + 1] == pid[3]) has_store = 1;
                }
            }
            if (np == 4 && has_shuf && has_xor && has_store && qb_is_32(&m, ret_t) && pt[0] == ret_t && qb_is_i32_any(&m, pt[1]) && qb_is_i32_any(&m, pt[2])) {
                const uint32_t *p3t = qb_ins(&m, pt[3]);
                if (p3t && (p3t[0] & 0xffff) == OpTypePointer && (p3t[0] >> 16) == 4 && p3t[2] == SCFunction && qb_is_i32_any(&m, p3t[3]) && nh < MAX_HELPERS)
                    hp[nh++] = (qb_helper){fn_id, ret_t, p3t[3], pid[0], pid[3], 0, 0, fstart, j};
            }
            i = j; continue;
        }
        i += len;
    }
    if (!nh) goto done;

    int n_swaps = 0, n_lanes = 0;
    for (size_t i = fn_at; i < nw;) {
        int hi = -1;
        for (int h = 0; h < nh; h++) if (i == hp[h].start) { hi = h; break; }
        if (hi >= 0) { i = hp[hi].end; continue; }
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpFunctionCall && len == 8) {
            for (int h = 0; h < nh; h++) if (w[i + 3] == hp[h].fn) {
                uint32_t xv = 0, cv = 0;
                if (w[i + 1] == hp[h].ret_t && qb_const(&m, w[i + 5], &xv) && xv >= 1 && xv <= 3 && qb_const(&m, w[i + 6], &cv) && cv == BFLY_WIDTH4) {
                    hp[h].calls++; n_swaps++;
                } else hp[h].rem++;
                break;
            }
        } else if (qb_lane_and3(&m, w + i)) n_lanes++;
        i += len;
    }
    if (!n_swaps) goto done;

    uint32_t next = m.bound;
    int add_u32 = !u32, add_f32 = n_lanes && !f32, add_v4f = n_lanes && !v4f;
    int add_ptr_v4f = n_lanes && !fc_var && !ptr_in_v4f, add_ptr_f32 = n_lanes && !ptr_in_f32, add_fc = n_lanes && !fc_var;
    if (add_u32) u32 = next++;
    if (add_f32) f32 = next++;
    if (add_v4f) v4f = next++;
    if (add_ptr_v4f) ptr_in_v4f = next++;
    if (add_ptr_f32) ptr_in_f32 = next++;
    if (add_fc) fc_var = next++;

    uint32_t u_c[4] = {0}, h_m1[MAX_HELPERS] = {0};
    for (size_t i = 5; i < fn_at; i += w[i] >> 16) {
        if ((w[i] & 0xffff) == OpConstant && (w[i] >> 16) == 4) {
            if (!add_u32 && w[i + 1] == u32 && w[i + 3] < 4 && !u_c[w[i + 3]]) u_c[w[i + 3]] = w[i + 2];
            if (w[i + 3] == 0xffffffffu) for (int h = 0; h < nh; h++) if (w[i + 1] == hp[h].store_t && !h_m1[h]) h_m1[h] = w[i + 2];
        }
    }
    uint32_t add_uc[4] = {0}, add_m1_t[MAX_HELPERS] = {0}, add_m1_id[MAX_HELPERS] = {0}; int nm1 = 0;
    for (int k = 0; k < 4; k++) if (!u_c[k]) { u_c[k] = next++; add_uc[k] = u_c[k]; }
    for (int h = 0; h < nh; h++) if ((hp[h].calls || !hp[h].rem) && !h_m1[h]) {
        int f = 0; while (f < nm1 && add_m1_t[f] != hp[h].store_t) f++;
        if (f < nm1) h_m1[h] = add_m1_id[f];
        else { h_m1[h] = next++; add_m1_t[nm1] = hp[h].store_t; add_m1_id[nm1++] = h_m1[h]; }
    }
    int ep_add_fc = 0;
    if (n_lanes) {
        uint32_t ep_len = w[ep_at] >> 16;
        size_t name_i = ep_at + 3;
        while (name_i < ep_at + ep_len && (w[name_i] & 0xff) && (w[name_i] >> 8 & 0xff) && (w[name_i] >> 16 & 0xff) && (w[name_i] >> 24 & 0xff)) name_i++;
        name_i++;
        int found = 0;
        for (size_t k = name_i; k < ep_at + ep_len; k++) if (w[k] == fc_var) { found = 1; break; }
        ep_add_fc = !found;
    }

    uint32_t hdr[5] = {w[0], w[1], w[2], 0, w[4]};
    if (!qb_put(&v, hdr, 5)) goto oom;
    size_t cur = 5;
    if (!qb_put(&v, w + cur, cap_end - cur)) goto oom;
    cur = cap_end;
    if (!has_quad) { uint32_t c[2] = {2u << 16 | OpCapability, CapQuad}; if (!qb_put(&v, c, 2)) goto oom; }

    if (ep_add_fc) {
        if (!qb_put(&v, w + cur, ep_at - cur)) goto oom;
        uint32_t ep_len = w[ep_at] >> 16, ep0 = (ep_len + 1) << 16 | OpEntryPoint;
        if (!qb_put(&v, &ep0, 1) || !qb_put(&v, w + ep_at + 1, ep_len - 1) || !qb_put(&v, &fc_var, 1)) goto oom;
        cur = ep_at + ep_len;
    }
    if (add_fc) {
        size_t at = dec_end ? dec_end : fn_at;
        if (!qb_put(&v, w + cur, at - cur)) goto oom;
        uint32_t dc[4] = {4u << 16 | OpDecorate, fc_var, DecBuiltIn, BIFiragCoord};
        if (!qb_put(&v, dc, 4)) goto oom;
        cur = at;
    }
    if (!qb_put(&v, w + cur, fn_at - cur)) goto oom;

    if (add_u32) { uint32_t t[4] = {4u << 16 | OpTypeInt, u32, 32, 0}; if (!qb_put(&v, t, 4)) goto oom; }
    if (add_f32) { uint32_t t[3] = {3u << 16 | OpTypeFloat, f32, 32}; if (!qb_put(&v, t, 3)) goto oom; }
    if (add_v4f) { uint32_t t[4] = {4u << 16 | OpTypeVector, v4f, f32, 4}; if (!qb_put(&v, t, 4)) goto oom; }
    if (add_ptr_v4f) { uint32_t t[4] = {4u << 16 | OpTypePointer, ptr_in_v4f, SCInput, v4f}; if (!qb_put(&v, t, 4)) goto oom; }
    if (add_ptr_f32) { uint32_t t[4] = {4u << 16 | OpTypePointer, ptr_in_f32, SCInput, f32}; if (!qb_put(&v, t, 4)) goto oom; }
    if (add_fc) { uint32_t fv[4] = {4u << 16 | OpVariable, ptr_in_v4f, fc_var, SCInput}; if (!qb_put(&v, fv, 4)) goto oom; }
    for (uint32_t k = 0; k < 4; k++) if (add_uc[k]) { uint32_t c[4] = {4u << 16 | OpConstant, u32, add_uc[k], k}; if (!qb_put(&v, c, 4)) goto oom; }
    for (int k = 0; k < nm1; k++) { uint32_t c[4] = {4u << 16 | OpConstant, add_m1_t[k], add_m1_id[k], 0xffffffffu}; if (!qb_put(&v, c, 4)) goto oom; }

    for (size_t i = fn_at; i < nw;) {
        int hi = -1;
        for (int h = 0; h < nh; h++) if (i == hp[h].start) { hi = h; break; }
        if (hi >= 0) {
            if (hp[hi].rem) {
                if (!qb_put(&v, w + hp[hi].start, hp[hi].end - hp[hi].start)) goto oom;
            } else {
                size_t hdr_words = 5 + 4 * 3;
                uint32_t lbl = next++;
                uint32_t body[8] = {2u << 16 | OpLabel, lbl, 3u << 16 | OpStore, hp[hi].p3, h_m1[hi], 2u << 16 | OpReturnValue, hp[hi].p0, 1u << 16 | OpFunctionEnd};
                if (!qb_put(&v, w + hp[hi].start, hdr_words) || !qb_put(&v, body, 8)) goto oom;
            }
            i = hp[hi].end; continue;
        }
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpFunctionCall && len == 8) {
            int matched = -1; uint32_t xv = 0, cv = 0;
            for (int h = 0; h < nh; h++) if (w[i + 3] == hp[h].fn) {
                if (w[i + 1] == hp[h].ret_t && qb_const(&m, w[i + 5], &xv) && xv >= 1 && xv <= 3 && qb_const(&m, w[i + 6], &cv) && cv == BFLY_WIDTH4) matched = h;
                break;
            }
            if (matched >= 0) {
                uint32_t s[9] = {
                    3u << 16 | OpStore, w[i + 7], h_m1[matched],
                    6u << 16 | OpGroupNonUniformQuadSwap, w[i + 1], w[i + 2], u_c[3], w[i + 4], u_c[xv - 1]
                };
                if (!qb_put(&v, s, 9)) goto oom;
                (*swaps)++; i += len; continue;
            }
        } else if (qb_lane_and3(&m, w + i)) {
            uint32_t res_t = w[i + 1], res_id = w[i + 2];
            uint32_t px = next++, fx = next++, ux = next++, qx = next++;
            uint32_t py = next++, fy = next++, uy = next++, qy = next++, qys = next++;
            uint32_t qid = res_t == u32 ? res_id : next++;
            uint32_t seq[46] = {
                5u << 16 | OpAccessChain, ptr_in_f32, px, fc_var, u_c[0],
                4u << 16 | OpLoad, f32, fx, px,
                4u << 16 | OpConvertFToU, u32, ux, fx,
                5u << 16 | OpBitwiseAnd, u32, qx, ux, u_c[1],
                5u << 16 | OpAccessChain, ptr_in_f32, py, fc_var, u_c[1],
                4u << 16 | OpLoad, f32, fy, py,
                4u << 16 | OpConvertFToU, u32, uy, fy,
                5u << 16 | OpBitwiseAnd, u32, qy, uy, u_c[1],
                5u << 16 | OpShiftLeftLogical, u32, qys, qy, u_c[1],
                5u << 16 | OpBitwiseOr, u32, qid, qys, qx
            };
            if (!qb_put(&v, seq, 46)) goto oom;
            if (res_t != u32) {
                uint32_t bc[4] = {4u << 16 | OpBitcast, res_t, res_id, qid};
                if (!qb_put(&v, bc, 4)) goto oom;
            }
            (*lanes)++; i += len; continue;
        }
        if (!qb_put(&v, w + i, len)) goto oom;
        i += len;
    }

    v.w[3] = next; o = v.w; *out_nw = v.n; v.w = NULL;
    goto done;
oom:
    snprintf(err, errn, "out of memory"); *swaps = 0; *lanes = 0;
done:
    free(v.w); free(m.def); free(m.lane);
    return o;
}
