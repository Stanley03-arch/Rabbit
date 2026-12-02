#include "rabbit.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/*
 * Faithful rabbit-ref-v2 forward — must match tools/ref_forward_v2.py
 *
 * Dense layout: embed | lm_head | final_norm | per-layer...
 * Experts: routed top-k + optional DeepSeek shared experts (always-on).
 * expert_quant 0=f32; 4=group-int4; 8=int8.
 *
 * Experts via rabbit_fetch_expert_layer (cache + mmap/pread).
 * Incremental decode: RabbitRefV2Ctx reuses per-layer KV across tokens.
 */

#define V2_EPS 1e-5f
#define V2_MAX_CTX 256
#define V2_MAX_HEADS 32

static int rabbit_v2_max_ctx(void) {
    const char *env = getenv("RABBIT_REF_V2_CTX");
    if (!env || !env[0]) return V2_MAX_CTX;
    long n = strtol(env, NULL, 10);
    if (n < 16) n = 16;
    if (n > V2_MAX_CTX) n = V2_MAX_CTX;
    return (int)n;
}

typedef struct {
    const float *embed;
    const float *lm_head;
    const float *final_norm;
    int n_layers;
    int hidden;
    int vocab;
    int n_experts;
    int top_k;
    int inter;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int q_dim;
    int kv_dim;

    const float *rms_attn[32];
    const float *rms_ffn[32];
    const float *w_q[32];
    const float *w_k[32];
    const float *w_v[32];
    const float *w_o[32];
    const float *w_router[32];
} RefV2Weights;

typedef struct {
    float *k;
    float *v;
    int len;
    int max_len;
} RefV2KV;

struct RabbitRefV2Ctx {
    RabbitModel *m;
    RefV2Weights w;
    RefV2KV kv[32];
    float *h;
    int pos;       /* next absolute position for RoPE */
    int ready;
};

static void rmsnorm(const float *x, const float *w, float *out, int n) {
    float var = 0.0f;
    for (int i = 0; i < n; i++)
        var += x[i] * x[i];
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + V2_EPS);
    for (int i = 0; i < n; i++)
        out[i] = x[i] * inv * w[i];
}

static void gemv_f32(const float *W, const float *x, float *y, int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; o++) {
        float sum = 0.0f;
        const float *row = W + (size_t)o * in_dim;
        int i = 0;
        for (; i + 3 < in_dim; i += 4) {
            sum += row[i] * x[i]
                 + row[i + 1] * x[i + 1]
                 + row[i + 2] * x[i + 2]
                 + row[i + 3] * x[i + 3];
        }
        for (; i < in_dim; i++)
            sum += row[i] * x[i];
        y[o] = sum;
    }
}

static void gemv_int8_row(const int8_t *W, float scale, const float *x, float *y,
                          int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; o++) {
        float sum = 0.0f;
        const int8_t *row = W + (size_t)o * in_dim;
        for (int i = 0; i < in_dim; i++)
            sum += (float)row[i] * x[i];
        y[o] = sum * scale;
    }
}

static void apply_rope_head(float *x, int head_dim, int pos) {
    int half = head_dim / 2;
    if (half < 1) return;
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(10000.0f, (float)i / (float)half);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = x[2 * i];
        float x1 = x[2 * i + 1];
        x[2 * i]     = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

static int parse_weights(const RabbitModel *m, RefV2Weights *w) {
    if (!m || !m->dense || m->dense_size < 64) return -1;

    w->n_layers = m->n_layers;
    w->hidden = m->hidden_dim;
    w->vocab = m->vocab_size;
    w->n_experts = m->num_experts;
    w->top_k = m->experts_per_token > 0 ? m->experts_per_token : 2;
    w->inter = m->hdr.expert_dim > 0 ? (int)m->hdr.expert_dim : m->hidden_dim * 2;

    {
        uint32_t nh = 0, nkv = 0, hd = 0;
        memcpy(&nh,  m->hdr.reserved + 0, 4);
        memcpy(&nkv, m->hdr.reserved + 4, 4);
        memcpy(&hd,  m->hdr.reserved + 8, 4);
        if (nh > 0 && hd > 0 && (int)(nh * hd) == w->hidden) {
            w->n_heads = (int)nh;
            w->n_kv_heads = nkv > 0 ? (int)nkv : (int)nh;
            w->head_dim = (int)hd;
        } else {
            w->n_heads = 4;
            if (w->hidden % w->n_heads != 0)
                w->n_heads = 1;
            w->n_kv_heads = w->n_heads;
            w->head_dim = w->hidden / w->n_heads;
        }
    }
    w->q_dim = w->n_heads * w->head_dim;
    w->kv_dim = w->n_kv_heads * w->head_dim;

    if (w->n_layers > 32) return -1;

    const float *p = (const float *)m->dense;
    size_t floats = m->dense_size / sizeof(float);
    size_t need = (size_t)w->vocab * w->hidden + (size_t)w->hidden * w->vocab
                + (size_t)w->hidden;
    for (int L = 0; L < w->n_layers; L++) {
        need += (size_t)w->hidden * 2;
        need += (size_t)w->q_dim * w->hidden;
        need += (size_t)w->kv_dim * w->hidden;
        need += (size_t)w->kv_dim * w->hidden;
        need += (size_t)w->hidden * w->q_dim;
        need += (size_t)w->n_experts * w->hidden;
    }
    if (need > floats) return -1;

    w->embed = p;
    p += (size_t)w->vocab * w->hidden;
    w->lm_head = p;
    p += (size_t)w->hidden * w->vocab;
    w->final_norm = p;
    p += w->hidden;

    for (int L = 0; L < w->n_layers; L++) {
        w->rms_attn[L] = p; p += w->hidden;
        w->rms_ffn[L]  = p; p += w->hidden;
        w->w_q[L]      = p; p += (size_t)w->q_dim * w->hidden;
        w->w_k[L]      = p; p += (size_t)w->kv_dim * w->hidden;
        w->w_v[L]      = p; p += (size_t)w->kv_dim * w->hidden;
        w->w_o[L]      = p; p += (size_t)w->hidden * w->q_dim;
        w->w_router[L] = p; p += (size_t)w->n_experts * w->hidden;
    }
    return 0;
}

/* Sliding-window KV: append, or shift left when full. */
static void kv_append(RefV2KV *kv, const float *k, const float *v, int kv_dim) {
    if (kv->len < kv->max_len) {
        memcpy(kv->k + (size_t)kv->len * kv_dim, k, sizeof(float) * (size_t)kv_dim);
        memcpy(kv->v + (size_t)kv->len * kv_dim, v, sizeof(float) * (size_t)kv_dim);
        kv->len++;
        return;
    }
    if (kv->max_len <= 1) {
        memcpy(kv->k, k, sizeof(float) * (size_t)kv_dim);
        memcpy(kv->v, v, sizeof(float) * (size_t)kv_dim);
        kv->len = 1;
        return;
    }
    memmove(kv->k, kv->k + kv_dim,
            sizeof(float) * (size_t)(kv->max_len - 1) * (size_t)kv_dim);
    memmove(kv->v, kv->v + kv_dim,
            sizeof(float) * (size_t)(kv->max_len - 1) * (size_t)kv_dim);
    memcpy(kv->k + (size_t)(kv->max_len - 1) * kv_dim, k, sizeof(float) * (size_t)kv_dim);
    memcpy(kv->v + (size_t)(kv->max_len - 1) * kv_dim, v, sizeof(float) * (size_t)kv_dim);
}

static void attention_step(const RefV2Weights *w, int layer, float *h, RefV2KV *kv, int pos) {
    int H = w->hidden;
    int nh = w->n_heads;
    int nkv = w->n_kv_heads;
    int hd = w->head_dim;
    int q_dim = w->q_dim;
    int kv_dim = w->kv_dim;
    int rep = nh / nkv;
    if (rep < 1) rep = 1;

    float *xn = (float *)malloc(sizeof(float) * (size_t)H);
    float *q = (float *)malloc(sizeof(float) * (size_t)q_dim);
    float *k = (float *)malloc(sizeof(float) * (size_t)kv_dim);
    float *v = (float *)malloc(sizeof(float) * (size_t)kv_dim);
    float *att_out = (float *)calloc((size_t)q_dim, sizeof(float));
    float *proj = (float *)malloc(sizeof(float) * (size_t)H);
    if (!xn || !q || !k || !v || !att_out || !proj) {
        free(xn); free(q); free(k); free(v); free(att_out); free(proj);
        return;
    }

    rmsnorm(h, w->rms_attn[layer], xn, H);
    gemv_f32(w->w_q[layer], xn, q, q_dim, H);
    gemv_f32(w->w_k[layer], xn, k, kv_dim, H);
    gemv_f32(w->w_v[layer], xn, v, kv_dim, H);

    for (int head = 0; head < nh; head++)
        apply_rope_head(q + head * hd, hd, pos);
    for (int head = 0; head < nkv; head++)
        apply_rope_head(k + head * hd, hd, pos);

    kv_append(kv, k, v, kv_dim);

    float scale = 1.0f / sqrtf((float)hd);
    float scores[V2_MAX_CTX];

    for (int head = 0; head < nh; head++) {
        int q_off = head * hd;
        int kv_head = head / rep;
        int k_off = kv_head * hd;
        for (int t = 0; t < kv->len; t++) {
            float dot = 0.0f;
            const float *kt = kv->k + (size_t)t * kv_dim + k_off;
            for (int i = 0; i < hd; i++)
                dot += q[q_off + i] * kt[i];
            scores[t] = dot * scale;
        }
        float max_s = scores[0];
        for (int t = 1; t < kv->len; t++)
            if (scores[t] > max_s) max_s = scores[t];
        float sum = 0.0f;
        for (int t = 0; t < kv->len; t++) {
            scores[t] = expf(scores[t] - max_s);
            sum += scores[t];
        }
        if (sum > 0.0f)
            for (int t = 0; t < kv->len; t++)
                scores[t] /= sum;

        for (int t = 0; t < kv->len; t++) {
            const float *vt = kv->v + (size_t)t * kv_dim + k_off;
            for (int i = 0; i < hd; i++)
                att_out[q_off + i] += scores[t] * vt[i];
        }
    }

    gemv_f32(w->w_o[layer], att_out, proj, H, q_dim);
    for (int i = 0; i < H; i++)
        h[i] += proj[i];

    free(xn); free(q); free(k); free(v); free(att_out); free(proj);
}

static void select_top_k(const float *scores, int n, int k, int *ids, float *weights) {
    for (int i = 0; i < k; i++) {
        ids[i] = -1;
        weights[i] = -1e30f;
    }
    for (int e = 0; e < n; e++) {
        float s = scores[e];
        for (int i = 0; i < k; i++) {
            if (s > weights[i]) {
                for (int j = k - 1; j > i; j--) {
                    ids[j] = ids[j - 1];
                    weights[j] = weights[j - 1];
                }
                ids[i] = e;
                weights[i] = s;
                break;
            }
        }
    }
    float max_w = weights[0];
    for (int i = 1; i < k; i++)
        if (weights[i] > max_w) max_w = weights[i];
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        weights[i] = expf(weights[i] - max_w);
        sum += weights[i];
    }
    if (sum > 0.0f)
        for (int i = 0; i < k; i++)
            weights[i] /= sum;
}

static const uint8_t *fetch_expert_bytes(RabbitModel *m, int layer, int local_expert_id) {
    const void *p = rabbit_fetch_expert_layer(m, layer, local_expert_id, 1);
    return (const uint8_t *)p;
}

static void expert_swiglu(RabbitModel *m, int layer, int local_expert_id,
                          const float *xn, float *delta, int H, int inter, float weight) {
    const uint8_t *bytes = fetch_expert_bytes(m, layer, local_expert_id);
    if (!bytes) return;

    int quant = (int)m->hdr.expert_quant;
    size_t mat = (size_t)inter * (size_t)H;

    float *gate = (float *)calloc((size_t)inter, sizeof(float));
    float *up = (float *)calloc((size_t)inter, sizeof(float));
    float *mid = (float *)calloc((size_t)inter, sizeof(float));
    float *down_out = (float *)calloc((size_t)H, sizeof(float));
    if (!gate || !up || !mid || !down_out) {
        free(gate); free(up); free(mid); free(down_out);
        return;
    }

    if (quant == 0) {
        size_t need = (mat * 2 + (size_t)H * (size_t)inter) * sizeof(float);
        if (m->expert_size < need) {
            free(gate); free(up); free(mid); free(down_out);
            return;
        }
        const float *p = (const float *)bytes;
        gemv_f32(p, xn, gate, inter, H);
        p += mat;
        gemv_f32(p, xn, up, inter, H);
        p += mat;
        for (int i = 0; i < inter; i++) {
            float g = gate[i];
            float sig = 1.0f / (1.0f + expf(-g));
            mid[i] = (g * sig) * up[i];
        }
        gemv_f32(p, mid, down_out, H, inter);
    } else if (quant == 4) {
        const uint8_t *p = bytes;
        int nbytes_g = rabbit_int4_grouped_nbytes((int)mat, RABBIT_INT4_GROUP);
        int nbytes_u = nbytes_g;
        int nbytes_d = rabbit_int4_grouped_nbytes(H * inter, RABBIT_INT4_GROUP);
        if (m->expert_size < (size_t)(nbytes_g + nbytes_u + nbytes_d)) {
            free(gate); free(up); free(mid); free(down_out);
            return;
        }
        rabbit_gemv_int4_grouped(p, xn, gate, inter, H);
        p += nbytes_g;
        rabbit_gemv_int4_grouped(p, xn, up, inter, H);
        p += nbytes_u;
        for (int i = 0; i < inter; i++) {
            float g = gate[i];
            float sig = 1.0f / (1.0f + expf(-g));
            mid[i] = (g * sig) * up[i];
        }
        rabbit_gemv_int4_grouped(p, mid, down_out, H, inter);
    } else {
        size_t one = 4 + mat;
        if (m->expert_size < one * 3) {
            free(gate); free(up); free(mid); free(down_out);
            return;
        }
        const uint8_t *p = bytes;
        float scale_g, scale_u, scale_d;
        memcpy(&scale_g, p, 4); p += 4;
        gemv_int8_row((const int8_t *)p, scale_g, xn, gate, inter, H);
        p += mat;
        memcpy(&scale_u, p, 4); p += 4;
        gemv_int8_row((const int8_t *)p, scale_u, xn, up, inter, H);
        p += mat;
        for (int i = 0; i < inter; i++) {
            float g = gate[i];
            float sig = 1.0f / (1.0f + expf(-g));
            mid[i] = (g * sig) * up[i];
        }
        memcpy(&scale_d, p, 4); p += 4;
        gemv_int8_row((const int8_t *)p, scale_d, mid, down_out, H, inter);
    }

    for (int i = 0; i < H; i++)
        delta[i] += weight * down_out[i];

    free(gate); free(up); free(mid); free(down_out);
}

static void moe_step(RabbitModel *m, const RefV2Weights *w, int layer, float *h) {
    int H = w->hidden;
    int E = w->n_experts;
    int k = w->top_k;
    if (k > E) k = E;
    if (k > 8) k = 8;

    float *xn = (float *)malloc(sizeof(float) * (size_t)H);
    float *scores = (float *)malloc(sizeof(float) * (size_t)E);
    float *delta = (float *)calloc((size_t)H, sizeof(float));
    if (!xn || !scores || !delta) {
        free(xn); free(scores); free(delta);
        return;
    }

    rmsnorm(h, w->rms_ffn[layer], xn, H);
    gemv_f32(w->w_router[layer], xn, scores, E, H);

    int ids[8];
    float weights[8];
    select_top_k(scores, E, k, ids, weights);

    for (int i = 0; i < k; i++) {
        if (ids[i] >= 0)
            (void)rabbit_fetch_expert_layer(m, layer, ids[i], 1);
    }
    {
        uint32_t n_shared = 0;
        memcpy(&n_shared, m->hdr.reserved + 12, 4);
        if (n_shared > 0 && n_shared <= 64) {
            for (uint32_t s = 0; s < n_shared; s++)
                (void)rabbit_fetch_expert_layer(m, layer, E + (int)s, 1);
        }
    }

    for (int i = 0; i < k; i++) {
        if (ids[i] < 0) continue;
        expert_swiglu(m, layer, ids[i], xn, delta, H, w->inter, weights[i]);
    }

    {
        uint32_t n_shared = 0;
        memcpy(&n_shared, m->hdr.reserved + 12, 4);
        if (n_shared > 0 && n_shared <= 64) {
            for (uint32_t s = 0; s < n_shared; s++)
                expert_swiglu(m, layer, E + (int)s, xn, delta, H, w->inter, 1.0f);
        }
    }

    for (int i = 0; i < H; i++)
        h[i] += delta[i];

    free(xn); free(scores); free(delta);
}

static void logits_from_hidden(const RefV2Weights *w, const float *h, float *logits) {
    int H = w->hidden;
    int V = w->vocab;
    for (int v = 0; v < V; v++) {
        float s = 0.0f;
        for (int i = 0; i < H; i++)
            s += w->lm_head[(size_t)i * V + v] * h[i];
        logits[v] = s;
    }
}

static int argmax_f(const float *x, int n) {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > bv) { bv = x[i]; best = i; }
    return best;
}

/* One token through all layers; updates ctx KV and hidden. */
static void decode_one_token(RabbitRefV2Ctx *ctx, int tid) {
    int H = ctx->w.hidden;
    int V = ctx->w.vocab;
    if (tid < 0) tid = 0;
    if (V > 0) tid %= V;

    memcpy(ctx->h, ctx->w.embed + (size_t)tid * H, sizeof(float) * (size_t)H);

    for (int L = 0; L < ctx->w.n_layers; L++) {
        attention_step(&ctx->w, L, ctx->h, &ctx->kv[L], ctx->pos);
        moe_step(ctx->m, &ctx->w, L, ctx->h);
    }
    ctx->pos++;
}

static void finalize_logits(RabbitRefV2Ctx *ctx, float *out_logits) {
    int H = ctx->w.hidden;
    float *hn = (float *)malloc(sizeof(float) * (size_t)H);
    if (hn) {
        rmsnorm(ctx->h, ctx->w.final_norm, hn, H);
        if (out_logits)
            logits_from_hidden(&ctx->w, hn, out_logits);
        free(hn);
    } else if (out_logits) {
        logits_from_hidden(&ctx->w, ctx->h, out_logits);
    }
}

/* ---------- Incremental context API ---------- */

RabbitRefV2Ctx *rabbit_ref_v2_ctx_create(RabbitModel *m) {
    if (!m) return NULL;

    RabbitRefV2Ctx *ctx = (RabbitRefV2Ctx *)calloc(1, sizeof(RabbitRefV2Ctx));
    if (!ctx) return NULL;

    ctx->m = m;
    if (parse_weights(m, &ctx->w) != 0) {
        free(ctx);
        return NULL;
    }

    int max_ctx = rabbit_v2_max_ctx();
    for (int L = 0; L < ctx->w.n_layers; L++) {
        ctx->kv[L].max_len = max_ctx;
        ctx->kv[L].k = (float *)calloc((size_t)max_ctx * ctx->w.kv_dim, sizeof(float));
        ctx->kv[L].v = (float *)calloc((size_t)max_ctx * ctx->w.kv_dim, sizeof(float));
        if (!ctx->kv[L].k || !ctx->kv[L].v) {
            rabbit_ref_v2_ctx_free(ctx);
            return NULL;
        }
    }

    ctx->h = (float *)calloc((size_t)ctx->w.hidden, sizeof(float));
    if (!ctx->h) {
        rabbit_ref_v2_ctx_free(ctx);
        return NULL;
    }

    ctx->pos = 0;
    ctx->ready = 1;
    return ctx;
}

void rabbit_ref_v2_ctx_free(RabbitRefV2Ctx *ctx) {
    if (!ctx) return;
    for (int L = 0; L < 32; L++) {
        free(ctx->kv[L].k);
        free(ctx->kv[L].v);
    }
    free(ctx->h);
    free(ctx);
}

void rabbit_ref_v2_ctx_reset(RabbitRefV2Ctx *ctx) {
    if (!ctx) return;
    for (int L = 0; L < ctx->w.n_layers; L++)
        ctx->kv[L].len = 0;
    ctx->pos = 0;
    if (ctx->h)
        memset(ctx->h, 0, sizeof(float) * (size_t)ctx->w.hidden);
}

int rabbit_ref_v2_ctx_prefill(RabbitRefV2Ctx *ctx, const int *token_ids,
                              int n_tokens, float *out_logits) {
    if (!ctx || !ctx->ready || !token_ids || n_tokens <= 0) return -1;

    rabbit_ref_v2_ctx_reset(ctx);

    /* If prompt longer than KV window, only keep the last max_ctx tokens. */
    int max_ctx = ctx->kv[0].max_len > 0 ? ctx->kv[0].max_len : rabbit_v2_max_ctx();
    int start = 0;
    if (n_tokens > max_ctx) {
        start = n_tokens - max_ctx;
        n_tokens = max_ctx;
    }

    for (int i = 0; i < n_tokens; i++)
        decode_one_token(ctx, token_ids[start + i]);

    finalize_logits(ctx, out_logits);
    return 0;
}

int rabbit_ref_v2_ctx_step(RabbitRefV2Ctx *ctx, int token_id, float *out_logits) {
    if (!ctx || !ctx->ready) return -1;
    decode_one_token(ctx, token_id);
    finalize_logits(ctx, out_logits);
    return 0;
}

int rabbit_ref_v2_forward(RabbitModel *m, const int *token_ids, int n_tokens,
                          float *out_hidden, float *out_logits) {
    if (!m || !token_ids || n_tokens <= 0 || !out_hidden) return -1;

    RabbitRefV2Ctx *ctx = rabbit_ref_v2_ctx_create(m);
    if (!ctx) {
        fprintf(stderr, "error: dense layout is not rabbit-ref-v2\n");
        return -1;
    }

    if (rabbit_ref_v2_ctx_prefill(ctx, token_ids, n_tokens, out_logits) != 0) {
        rabbit_ref_v2_ctx_free(ctx);
        return -1;
    }

    memcpy(out_hidden, ctx->h, sizeof(float) * (size_t)ctx->w.hidden);
    /* Prefer RMS-normalized hidden for out_hidden consistency with prior path */
    {
        float *hn = (float *)malloc(sizeof(float) * (size_t)ctx->w.hidden);
        if (hn) {
            rmsnorm(ctx->h, ctx->w.final_norm, hn, ctx->w.hidden);
            memcpy(out_hidden, hn, sizeof(float) * (size_t)ctx->w.hidden);
            free(hn);
        }
    }

    rabbit_ref_v2_ctx_free(ctx);
    return 0;
}

int rabbit_ref_v2_greedy(RabbitModel *m, const char *prompt, int n_new,
                         int *out_ids, int max_ids) {
    if (!m || !prompt || !out_ids || max_ids < 1) return -1;

    RabbitRefV2Ctx *ctx = rabbit_ref_v2_ctx_create(m);
    if (!ctx) return -1;

    int n = rabbit_tokenize(prompt, out_ids, max_ids - n_new - 1);
    if (n <= 0) {
        out_ids[0] = 1;
        n = 1;
    }
    for (int i = 0; i < n; i++) {
        if (out_ids[i] < 0) out_ids[i] = 0;
        out_ids[i] %= ctx->w.vocab;
    }

    float *logits = (float *)malloc(sizeof(float) * (size_t)ctx->w.vocab);
    if (!logits) {
        rabbit_ref_v2_ctx_free(ctx);
        return -1;
    }

    /* Prefill prompt once, then step new tokens — O(n) not O(n²) */
    if (rabbit_ref_v2_ctx_prefill(ctx, out_ids, n, logits) != 0) {
        free(logits);
        rabbit_ref_v2_ctx_free(ctx);
        return -1;
    }

    for (int t = 0; t < n_new && n < max_ids; t++) {
        int next = argmax_f(logits, ctx->w.vocab);
        out_ids[n++] = next;
        if (rabbit_ref_v2_ctx_step(ctx, next, logits) != 0) {
            free(logits);
            rabbit_ref_v2_ctx_free(ctx);
            return -1;
        }
    }

    free(logits);
    rabbit_ref_v2_ctx_free(ctx);
    return n;
}
