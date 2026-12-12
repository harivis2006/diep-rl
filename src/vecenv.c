/* C API over a batch of environments, loaded from Python with ctypes.
 * Buffers are owned by the caller (numpy arrays) and laid out as
 * [n_envs * n_agents, ...], the same flat layout PufferLib uses. */
#include "diep.h"
#include <pthread.h>

typedef struct {
    int n_envs, n_threads;
    Env *envs;
    float *obs, *rewards;
    int32_t *actions;
    uint8_t *terminals, *truncations, *masks;
    FILE *replay;
} VecEnv;

int diep_obs_size(void) { return OBS_SIZE; }
int diep_mask_size(void) { return MASK_SIZE; }
int diep_n_heads(void) { return N_HEADS; }
int diep_action_dim(int head) { return (head >= 0 && head < N_HEADS) ? ACTION_DIMS[head] : 0; }
int diep_config_size(void) { return (int)sizeof(DiepConfig); }
void diep_get_default_config(DiepConfig *c) { *c = diep_default_config(); }
int diep_n_tank_ids(void) { return N_TANK_IDS; }
const char *diep_tank_name(int id) { return (id >= 0 && id < N_TANK_IDS && TANK_DEFS[id].exists) ? TANK_DEFS[id].name : ""; }

VecEnv *vec_create(int n_envs, const DiepConfig *cfg, uint64_t seed) {
    VecEnv *v = calloc(1, sizeof(VecEnv));
    v->n_envs = n_envs;
    v->n_threads = 1;
    v->envs = calloc(n_envs, sizeof(Env));
    for (int i = 0; i < n_envs; i++) {
        if (diep_init(&v->envs[i], cfg, seed + (uint64_t)i * 7919u) != 0) {
            free(v->envs);
            free(v);
            return NULL;
        }
    }
    return v;
}

void vec_set_threads(VecEnv *v, int n) { v->n_threads = n < 1 ? 1 : n; }

void vec_set_buffers(VecEnv *v, float *obs, int32_t *actions, float *rewards, uint8_t *terminals,
                     uint8_t *truncations, uint8_t *masks) {
    int na = v->envs[0].cfg.n_agents;
    for (int i = 0; i < v->n_envs; i++) {
        Env *e = &v->envs[i];
        size_t off = (size_t)i * na;
        e->obs = obs + off * OBS_SIZE;
        e->actions = actions + off * N_HEADS;
        e->rewards = rewards + off;
        e->terminals = terminals + off;
        e->truncations = truncations + off;
        e->masks = masks + off * MASK_SIZE;
    }
}

void vec_reset(VecEnv *v, uint64_t seed) {
    for (int i = 0; i < v->n_envs; i++) diep_start(&v->envs[i], seed + (uint64_t)i * 7919u);
}

typedef struct { VecEnv *v; int lo, hi; } Job;

static void *run_job(void *arg) {
    Job *j = arg;
    for (int i = j->lo; i < j->hi; i++) diep_step(&j->v->envs[i]);
    return NULL;
}

void vec_step(VecEnv *v) {
    if (v->replay) {
        Env *e = &v->envs[0];
        fwrite(e->actions, sizeof(int32_t), (size_t)e->cfg.n_agents * N_HEADS, v->replay);
    }
    if (v->n_threads <= 1 || v->n_envs < 2) {
        for (int i = 0; i < v->n_envs; i++) diep_step(&v->envs[i]);
        return;
    }
    int nt = v->n_threads < v->n_envs ? v->n_threads : v->n_envs;
    pthread_t th[64];
    Job jobs[64];
    if (nt > 64) nt = 64;
    for (int t = 0; t < nt; t++) {
        jobs[t].v = v;
        jobs[t].lo = v->n_envs * t / nt;
        jobs[t].hi = v->n_envs * (t + 1) / nt;
        pthread_create(&th[t], NULL, run_job, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

static void summarize(DiepLog *s, float *out) {
    float n = s->n > 0 ? s->n : 1;
    out[0] = s->n; out[1] = s->sum_return / n; out[2] = s->sum_len / n; out[3] = s->sum_score / n;
    out[4] = s->sum_kills / n; out[5] = s->sum_level / n;
    /* score gained per minute of life */
    out[6] = s->sum_len > 0 ? s->sum_gain / s->sum_len * TPS * 60.0f : 0;
}

/* out[0..6] agents, out[7..13] bots: lives, mean return, mean life ticks, mean peak score,
 * mean kills, mean final level, score gained per minute alive. Clears the logs. */
void vec_get_log(VecEnv *v, float *out) {
    DiepLog a = {0}, b = {0};
    for (int i = 0; i < v->n_envs; i++) {
        DiepLog *l = &v->envs[i].log, *m = &v->envs[i].bot_log;
        a.n += l->n; a.sum_return += l->sum_return; a.sum_len += l->sum_len; a.sum_score += l->sum_score;
        a.sum_kills += l->sum_kills; a.sum_level += l->sum_level; a.sum_gain += l->sum_gain;
        b.n += m->n; b.sum_return += m->sum_return; b.sum_len += m->sum_len; b.sum_score += m->sum_score;
        b.sum_kills += m->sum_kills; b.sum_level += m->sum_level; b.sum_gain += m->sum_gain;
        memset(l, 0, sizeof *l);
        memset(m, 0, sizeof *m);
    }
    summarize(&a, out);
    summarize(&b, out + 7);
}

/* obs layout: OBS_SELF, K_TANKS, TANK_F, K_PROJ, PROJ_F, K_SHAPES, SHAPE_F */
void diep_obs_layout(int *out) {
    out[0] = OBS_SELF; out[1] = K_TANKS; out[2] = TANK_F; out[3] = K_PROJ;
    out[4] = PROJ_F; out[5] = K_SHAPES; out[6] = SHAPE_F;
}

/* Record env 0 as seed + config + per-step actions, replayable in the viewer. */
int vec_record(VecEnv *v, const char *path, uint64_t seed) {
    v->replay = fopen(path, "wb");
    if (!v->replay) return -1;
    fwrite("DIEPRPL1", 1, 8, v->replay);
    fwrite(&seed, sizeof seed, 1, v->replay);
    fwrite(&v->envs[0].cfg, sizeof(DiepConfig), 1, v->replay);
    return 0;
}

void vec_stop_record(VecEnv *v) {
    if (v->replay) fclose(v->replay);
    v->replay = NULL;
}

uint64_t vec_hash(VecEnv *v, int i) { return diep_hash(&v->envs[i]); }

void vec_free(VecEnv *v) {
    vec_stop_record(v);
    for (int i = 0; i < v->n_envs; i++) diep_free(&v->envs[i]);
    free(v->envs);
    free(v);
}
