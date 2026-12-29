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
int diep_n_aim_dirs(void) { return N_AIM; }   /* aim actions from here on follow a target */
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

/* Step several batches at once with one set of threads. Arenas differ a lot in cost (a duel
 * against a 48-tank free-for-all), so threads take the next arena from a shared counter
 * instead of each getting a fixed slice. */
typedef struct { Env **envs; int n; int next; } MultiJob;

static void *run_multi(void *arg) {
    MultiJob *j = arg;
    for (;;) {
        int i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (i >= j->n) break;
        diep_step(j->envs[i]);
    }
    return NULL;
}

static int env_cost_desc(const void *a, const void *b) {
    const Env *x = *(Env *const *)a, *y = *(Env *const *)b;
    return (y->cfg.n_shapes + 20 * y->n_players) - (x->cfg.n_shapes + 20 * x->n_players);
}

void vec_step_multi(VecEnv **vs, int n_vecs, int n_threads) {
    int total = 0;
    for (int k = 0; k < n_vecs; k++) total += vs[k]->n_envs;
    Env **envs = malloc(sizeof(Env *) * (size_t)total);
    int n = 0;
    for (int k = 0; k < n_vecs; k++)
        for (int i = 0; i < vs[k]->n_envs; i++) envs[n++] = &vs[k]->envs[i];
    qsort(envs, (size_t)n, sizeof(Env *), env_cost_desc);   /* most expensive arenas first */
    MultiJob job = {envs, n, 0};
    if (n_threads > 64) n_threads = 64;
    if (n_threads > n) n_threads = n;
    if (n_threads <= 1) {
        run_multi(&job);
    } else {
        pthread_t th[64];
        for (int t = 1; t < n_threads; t++) pthread_create(&th[t], NULL, run_multi, &job);
        run_multi(&job);
        for (int t = 1; t < n_threads; t++) pthread_join(th[t], NULL);
    }
    free(envs);
}

static void summarize(DiepLog *s, float *out) {
    float n = s->n > 0 ? s->n : 1;
    out[0] = s->n; out[1] = s->sum_return / n; out[2] = s->sum_len / n; out[3] = s->sum_score / n;
    out[4] = s->sum_kills / n; out[5] = s->sum_level / n;
    /* score gained per minute of life */
    out[6] = s->sum_len > 0 ? s->sum_gain / s->sum_len * TPS * 60.0f : 0;
}

/* Mark agent slots as group 1 (their lives are logged separately, e.g. frozen opponents).
 * pattern has one byte per agent slot and applies to every arena. */
void vec_set_groups(VecEnv *v, const uint8_t *pattern) {
    for (int i = 0; i < v->n_envs; i++)
        for (int a = 0; a < v->envs[i].cfg.n_agents; a++) v->envs[i].group[a] = pattern[a];
}

/* Start every life of a group-1 agent at a random level from min_level to 45 (0 = the normal rule). */
void vec_set_opponent_level(VecEnv *v, int min_level) {
    for (int i = 0; i < v->n_envs; i++) v->envs[i].opp_level_min = min_level;
}

/* 1: pay the kill reward for agents only, not for scripted bots. */
void vec_set_kill_agents_only(VecEnv *v, int on) {
    for (int i = 0; i < v->n_envs; i++) v->envs[i].kill_agents_only = on;
}

static void log_add(DiepLog *a, DiepLog *l) {
    a->n += l->n; a->sum_return += l->sum_return; a->sum_len += l->sum_len; a->sum_score += l->sum_score;
    a->sum_kills += l->sum_kills; a->sum_level += l->sum_level; a->sum_gain += l->sum_gain;
    memset(l, 0, sizeof *l);
}

/* out[0..6] agents, out[7..13] scripted bots, out[14..20] group-1 agents: lives, mean return,
 * mean life ticks, mean peak score, mean kills, mean final level, score gained per minute alive.
 * Clears the logs. */
void vec_get_log(VecEnv *v, float *out) {
    DiepLog a = {0}, b = {0}, o = {0};
    for (int i = 0; i < v->n_envs; i++) {
        log_add(&a, &v->envs[i].log);
        log_add(&b, &v->envs[i].bot_log);
        log_add(&o, &v->envs[i].opp_log);
    }
    summarize(&a, out);
    summarize(&b, out + 7);
    summarize(&o, out + 14);
}

/* Behaviour totals over the lives finished since the last call: one DiepBeh (as floats) for
 * agents, one for scripted bots, one for group-1 agents. Clears them. */
int diep_beh_size(void) { return (int)(sizeof(DiepBeh) / sizeof(float)); }
void vec_get_behaviour(VecEnv *v, float *out) {
    int n = diep_beh_size();
    memset(out, 0, sizeof(float) * 3 * n);
    for (int i = 0; i < v->n_envs; i++) {
        float *src[3] = {(float *)&v->envs[i].beh, (float *)&v->envs[i].bot_beh, (float *)&v->envs[i].opp_beh};
        for (int g = 0; g < 3; g++) {
            for (int k = 0; k < n; k++) out[g * n + k] += src[g][k];
            memset(src[g], 0, sizeof(DiepBeh));
        }
    }
}

/* obs layout: OBS_SELF, K_TANKS, TANK_F, K_PROJ, PROJ_F, K_SHAPES, SHAPE_F, OBS_BUILD */
void diep_obs_layout(int *out) {
    out[0] = OBS_SELF; out[1] = K_TANKS; out[2] = TANK_F; out[3] = K_PROJ;
    out[4] = PROJ_F; out[5] = K_SHAPES; out[6] = SHAPE_F; out[7] = OBS_BUILD;
}

/* Record env 0 as seed + config + per-step actions, replayable in the viewer. */
int vec_record(VecEnv *v, const char *path, uint64_t seed) {
    v->replay = fopen(path, "wb");
    if (!v->replay) return -1;
    fwrite("DIEPRPL3", 1, 8, v->replay);
    fwrite(&seed, sizeof seed, 1, v->replay);
    fwrite(&v->envs[0].cfg, sizeof(DiepConfig), 1, v->replay);
    return 0;
}

void vec_stop_record(VecEnv *v) {
    if (v->replay) fclose(v->replay);
    v->replay = NULL;
}

/* ------------------------------------------------------------------ */
/* Viewer and bridge API: per-tick stepping, state export, manual input */
/* ------------------------------------------------------------------ */

#define EXPORT_ENT_F 21
#define EXPORT_PL_F 73
int diep_export_ent_f(void) { return EXPORT_ENT_F; }
int diep_export_pl_f(void) { return EXPORT_PL_F; }
int diep_max_players(void) { return MAX_PLAYERS; }

void vec_view_begin(VecEnv *v, int i) { diep_step_begin(&v->envs[i]); }
void vec_view_tick(VecEnv *v, int i, int k) { diep_step_tick(&v->envs[i], k); }
void vec_view_end(VecEnv *v, int i) { diep_step_end(&v->envs[i]); }

/* out: tick, n_players, half arena size, max_ticks, frameskip, live entity count */
void vec_env_info(VecEnv *v, int i, float *out) {
    Env *e = &v->envs[i];
    int n = 0;
    for (int k = 0; k <= e->last_id; k++) n += e->ents[k].kind != K_NONE;
    out[0] = (float)e->tick; out[1] = (float)e->n_players; out[2] = e->half;
    out[3] = (float)e->cfg.max_ticks; out[4] = (float)e->cfg.frameskip; out[5] = (float)n;
}

/* Writes one row of EXPORT_ENT_F floats per live entity and one row of
 * EXPORT_PL_F floats per player slot. Returns the entity count written. */
int vec_export_state(VecEnv *v, int i, float *ents, int max_ents, float *players) {
    Env *e = &v->envs[i];
    int n = 0;
    for (int id = 0; id <= e->last_id && n < max_ents; id++) {
        const Ent *t = &e->ents[id];
        if (t->kind == K_NONE) continue;
        float *o = ents + (size_t)n * EXPORT_ENT_F;
        o[0] = (float)id; o[1] = (float)t->gen; o[2] = (float)t->kind; o[3] = (float)t->shape;
        o[4] = (float)t->sides; o[5] = (float)t->player; o[6] = (float)t->team;
        o[7] = t->x; o[8] = t->y; o[9] = t->vx; o[10] = t->vy; o[11] = t->angle; o[12] = t->size;
        o[13] = t->health; o[14] = t->max_health; o[15] = t->dmg; o[16] = t->opacity;
        o[17] = (float)t->death_frame; o[18] = (float)t->flashing; o[19] = (float)t->shiny; o[20] = (float)t->last_dmg_tick;
        n++;
    }
    for (int pi = 0; pi < e->n_players; pi++) {
        const Player *p = &e->players[pi];
        float *o = players + (size_t)pi * EXPORT_PL_F;
        const TankDef *d = tdef(p->tank);
        int nd, md;
        player_drones(p, &nd, &md);
        o[0] = (float)p->active; o[1] = (float)p->is_agent; o[2] = (float)p->bot_kind; o[3] = (float)p->ent;
        o[4] = (float)p->tank; o[5] = (float)p->level; o[6] = p->score; o[7] = (float)p->stats_avail;
        for (int s = 0; s < N_STATS; s++) { o[8 + s] = (float)p->stats[s]; o[16 + s] = (float)p->stat_lim[s]; }
        o[24] = p->move_speed; o[25] = p->reload_time; o[26] = p->fov; o[27] = p->scale;
        o[28] = p->mx; o[29] = p->my; o[30] = (float)p->fire; o[31] = (float)p->repel;
        o[32] = p->cam_x; o[33] = p->cam_y; o[34] = (float)p->zoomed;
        o[35] = (float)p->kills; o[36] = (float)p->life_ticks;
        o[37] = p->shoot_pos[0]; o[38] = p->shoot_reload[0];
        o[39] = (float)nd; o[40] = (float)md; o[41] = (float)p->spawn_tick;
        o[42] = p->mvx; o[43] = p->mvy; o[44] = p->ep_return; o[45] = p->peak_score;
        o[46] = p->dmg_dealt; o[47] = p->dmg_taken;
        o[48] = p->total_gain; o[49] = (float)p->kills_total; o[50] = (float)p->deaths_total;
        o[51] = (float)p->near_ticks; o[52] = (float)p->fire_ticks; o[53] = (float)p->move_ticks;
        o[54] = p->gain_kills; o[55] = (float)p->death_cause;
        /* auto turrets: count, angle of the ring they sit on (Auto 3/5), world angle of each turret barrel */
        o[56] = (float)d->n_auto; o[57] = e->turret_rot[pi];
        for (int k = 0; k < MAX_TURRETS; k++) o[58 + k] = k < d->n_auto ? e->turrets[pi][k].angle : 0.0f;
        /* scripted build of this life: on flag, target tank, target stat points */
        int bon = e->cfg.scripted_builds && p->build_tank >= 0;
        o[63] = (float)bon; o[64] = bon ? (float)p->build_tank : -1.0f;
        for (int k = 0; k < N_STATS; k++) o[65 + k] = bon ? (float)p->build_stats[k] : 0.0f;
    }
    return n;
}

/* Kills since arena i was reset, n_players * n_players ints: out[killer * n_players + victim]. */
void vec_kill_matrix(VecEnv *v, int i, int *out) {
    const Env *e = &v->envs[i];
    for (int k = 0; k < e->n_players; k++)
        for (int d = 0; d < e->n_players; d++) *out++ = e->kill_matrix[k][d];
}

/* last damage tick of a player's body, for the regen-boost observation feature */
int vec_player_last_dmg_tick(VecEnv *v, int i, int pi) {
    Env *e = &v->envs[i];
    Player *p = &e->players[pi];
    return p->ent >= 0 ? e->ents[p->ent].last_dmg_tick : -1;
}

void vec_set_manual(VecEnv *v, int i, int pi, int on) { v->envs[i].players[pi].manual = on; }

void vec_set_input(VecEnv *v, int i, int pi, float mvx, float mvy, float mx, float my, int fire, int repel) {
    Player *p = &v->envs[i].players[pi];
    float m = sqrtf(mvx * mvx + mvy * mvy);
    if (m > 1.0f) { mvx /= m; mvy /= m; }
    p->mvx = mvx; p->mvy = mvy; p->mx = mx; p->my = my; p->fire = fire; p->repel = repel;
}

int vec_player_upgrade_stat(VecEnv *v, int i, int pi, int stat) {
    return player_upgrade_stat(&v->envs[i], &v->envs[i].players[pi], stat);
}

int vec_player_upgrade_tank(VecEnv *v, int i, int pi, int idx) {
    return player_upgrade_tank(&v->envs[i], &v->envs[i].players[pi], idx);
}

/* out: exists, supported, level_req, n_upgrades, upgrades[8], field_factor, sides, n_barrels, base_size */
void diep_tank_info(int id, float *out) {
    const TankDef *d = &TANK_DEFS[id];
    out[0] = (float)d->exists; out[1] = (float)d->supported; out[2] = (float)d->level_req; out[3] = (float)d->n_upgrades;
    for (int u = 0; u < 8; u++) out[4 + u] = u < d->n_upgrades ? (float)d->upgrades[u] : -1.0f;
    out[12] = d->field_factor; out[13] = (float)d->sides; out[14] = (float)d->n_barrels; out[15] = tank_base_size(d);
}

/* out: angle, offset, distance, size, width, btype, delay, reload */
void diep_barrel_info(int tank, int b, float *out) {
    const BarrelDef *bd = bdef(tank, b);
    out[0] = bd->angle; out[1] = bd->offset; out[2] = bd->distance; out[3] = bd->size; out[4] = bd->width;
    out[5] = (float)bd->btype; out[6] = bd->delay; out[7] = bd->reload; out[8] = bd->b_speed;
}

/* Auto turrets of a tank, for drawing. out: count, on_ring, mount offset as a fraction of the body
 * radius (ring turrets sit at angle 2*pi*i/count + the exported turret_rot; others at the centre),
 * base radius, barrel length, barrel width (the last three scale with the player's scale). */
void diep_turret_info(int tank, float *out) {
    const TankDef *d = &TANK_DEFS[tank];
    const BarrelDef *bd = turret_def(d);
    out[0] = (float)d->n_auto; out[1] = (float)d->auto_ring; out[2] = d->auto_ring ? TURRET_RING_OFFSET : 0.0f;
    out[3] = TURRET_BASE_SIZE; out[4] = bd->size; out[5] = bd->width;
}

/* Barrels carried by a projectile kind (K_MINION, K_ROCKET, K_SKIMMER), for drawing. out: count,
 * length and width for a projectile of radius 50, 1 if the width scales with the projectile's
 * radius (0: fixed), then the barrel angles relative to the projectile's angle. Returns the count. */
int diep_projectile_barrel_info(int kind, float *out) {
    const BarrelDef *bd = kind == K_MINION ? &MINION_BARREL : kind == K_ROCKET ? &ROCKET_BARREL : kind == K_SKIMMER ? &SKIMMER_BARREL : NULL;
    for (int k = 0; k < 6; k++) out[k] = 0;
    if (!bd) return 0;
    out[0] = kind == K_SKIMMER ? 2.0f : 1.0f; out[1] = bd->size; out[2] = bd->width; out[3] = kind == K_MINION;
    out[4] = bd->angle; out[5] = bd->angle + D_PI;
    return (int)out[0];
}
int diep_n_kinds(void) { return N_KINDS; }

float diep_view_half_w(void) { return VIEW_HALF_W; }
float diep_view_half_h(void) { return VIEW_HALF_H; }
float diep_level_score(int level) { init_level_table(); return level_to_score(level); }

uint64_t vec_hash(VecEnv *v, int i) { return diep_hash(&v->envs[i]); }

void vec_free(VecEnv *v) {
    vec_stop_record(v);
    for (int i = 0; i < v->n_envs; i++) diep_free(&v->envs[i]);
    free(v->envs);
    free(v);
}
