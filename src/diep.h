/*
 * diepsim: a headless, deterministic simulator of classic diep.io FFA for RL.
 *
 * Single header. Game rules follow the reverse-engineered classic diep.io
 * mechanics (diepindepth notes, checked against the diepcustom server by the
 * parity suite in parity/). This is an independent implementation.
 *
 * Tick order (mirrors the reference server):
 *   1. tick += 1, rebuild the collision grid from all live entities
 *   2. resolve every colliding pair: knockback, then damage
 *   3. arena step: refill shapes, respawn dead players
 *   4. for each entity in id order: physics (move, friction, regen), then
 *      behaviour (aim, shoot, AI-driven movement, lifetime, death animation).
 *      A tank ticks its barrels, then its auto turrets; rockets, skimmers and
 *      minions tick their own barrels inside their tick.
 *   5. AI step for drones, minions, crashers and auto turrets (target
 *      selection and aim, used next tick)
 */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D_PI 3.14159265358979323846f
#define D_PI2 (2.0f * D_PI)
#define D_SQRT1_2 0.70710678118654752f
#define D_SQRT2 1.41421356237309505f
#define TPS 25
#define MAX_LEVEL 45
#define N_STATS 8
#define MAX_BARRELS 12
#define MAX_PLAYERS 64
#define ARENA_PADDING 200.0f
#define SPAWN_PROTECT_TICKS 374
#define REGEN_BOOST_TICKS 750
/* truce watch: a tank within PEACE_DIST of another, PEACE_TICKS after it last traded damage with a tank */
#define PEACE_DIST 600.0f
#define PEACE_TICKS 750
/* What a player can see: the game client shows 1920/fov by 1080/fov units on a
 * 16:9 window (scale = fov * max(w/1920, h/1080)). The server sends a larger box
 * (2560/fov by 1440/fov); agents and scripted bots are limited to the screen. */
#define VIEW_HALF_W 960.0f
#define VIEW_HALF_H 540.0f

enum { ST_MOVE, ST_RELOAD, ST_BDMG, ST_BPEN, ST_BSPD, ST_BODY, ST_HP, ST_REGEN };

typedef struct {
    float angle, offset, distance, size, width, delay, reload, recoil;
    uint8_t btype; /* BT_*: 0 bullet, 1 trap, 2 drone, 3 swarm, 4 claimed square, 5 minion, 6 rocket, 7 skimmer */
    int8_t drone_count;
    uint8_t can_control, force_fire;
    float b_size_ratio, b_health, b_damage, b_speed, b_scatter, b_life, b_absorb;
} BarrelDef;

typedef struct {
    const char *name;
    int exists, level_req, n_upgrades, upgrades[8];
    float field_factor, absorb, speed, max_health, body_damage;
    int sides, invisible, zoom;
    float vis_shoot, vis_move, invis_rate;
    int stat_max[N_STATS];
    int n_barrels, barrel_start, supported;
    int n_auto, auto_ring; /* auto turrets: count, and 1 when they sit on the rotating ring (Auto 3/5) */
    int claim_squares;     /* Necromancer */
} TankDef;

enum { BT_BULLET, BT_TRAP, BT_DRONE, BT_SWARM, BT_NECRO, BT_MINION, BT_ROCKET, BT_SKIMMER };
#define MAX_TURRETS 5

#include "tankdefs.h"

/* ------------------------------------------------------------------ */
/* Configuration                                                        */
/* ------------------------------------------------------------------ */

enum { BOT_FARMER = 0, BOT_HUNTER = 1, BOT_RANDOM = 2, BOT_IDLE = 3, BOT_MIXED = 4 };

typedef struct {
    float arena_size;   /* side length; real FFA is 22300 */
    int n_shapes;       /* wanted shape count; real FFA is 1000 */
    int n_agents;       /* externally controlled players */
    int n_bots;         /* scripted players */
    int bot_kind;       /* BOT_* */
    int max_entities;   /* entity pool size */
    int frameskip;      /* ticks per agent decision */
    int max_ticks;      /* arena reset period in ticks, 0 = never */
    int spawn_level;    /* level agents (re)spawn at, 0 = game rule */
    int allow_unsupported_upgrades; /* reserved, keep 0 */
    float w_score, w_kill, w_death, w_health, w_damage;
    int parity_mode;    /* rng always returns 0.5 (matches the parity harness) */
    /* Reward. log_reward 0: w_score per point, w_kill per kill, w_death per death.
     * log_reward 1: w_score per unit of log(1 + score / score_scale) gained; dying costs
     * w_death times the log score the game's respawn rule takes away, plus w_death_base;
     * a kill adds w_kill, capped at what dying would cost the killer at that moment. */
    int log_reward;
    float score_scale, w_death_base;
    /* Scripted builds: each life is given a target tank and stat allocation, shown in the
     * observation and applied automatically as levels allow; the stat and upgrade actions
     * are ignored. build_target: tank id every life aims for, -1 to sample one per life. */
    int scripted_builds, build_target;
    /* Random start levels: with probability rand_level_frac a life starts at a level in
     * [rand_level_min, rand_level_max] instead of the game's respawn level. With
     * rand_level_spread > 0 the arena draws one base level per reset and each such life
     * starts within +-spread of it (for fights between tanks of similar level). */
    float rand_level_frac;
    int rand_level_min, rand_level_max, rand_level_spread;
    /* Scripted-bot handicaps for experiments: bot_aim_bins > 0 rounds the bot's aim to that
     * many directions (the agent has N_AIM); bot_every > 0 runs the bot every that many ticks
     * instead of every 2 (the agent decides every frameskip ticks). */
    int bot_aim_bins, bot_every;
    /* Holding reward: while alive, w_hold per second of game time times log(1 + score / score_scale)
     * (log_reward) or times score (otherwise). Pays for having score, not only for gaining it, so a
     * longer life at a high score is worth more; 0 = off. */
    float w_hold;
} DiepConfig;

static inline DiepConfig diep_default_config(void) {
    DiepConfig c;
    memset(&c, 0, sizeof c);
    c.arena_size = 6000.0f;
    c.n_shapes = 80;
    c.n_agents = 4;
    c.n_bots = 4;
    c.bot_kind = BOT_MIXED;
    c.max_entities = 2048;
    c.frameskip = 4;
    c.max_ticks = TPS * 60 * 10;
    c.spawn_level = 0;
    c.w_score = 0.01f;
    c.w_kill = 1.0f;
    c.w_death = 1.0f;
    c.w_health = 0.0f;
    c.w_damage = 0.0f;
    c.score_scale = 100.0f;
    c.w_death_base = 0.5f;
    c.build_target = -1;
    c.rand_level_min = 1;
    c.rand_level_max = MAX_LEVEL;
    return c;
}

/* ------------------------------------------------------------------ */
/* RNG (xoshiro128+; deterministic per environment)                      */
/* ------------------------------------------------------------------ */

typedef struct { uint32_t s[4]; int parity; } Rng;

static inline uint32_t rotl32(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }

static inline void rng_seed(Rng *r, uint64_t seed) {
    r->parity = 0; /* callers that want parity mode set it after seeding */
    for (int i = 0; i < 4; i++) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        r->s[i] = (uint32_t)(z ^ (z >> 31)) | 1u;
    }
}

static inline uint32_t rng_u32(Rng *r) {
    uint32_t *s = r->s;
    uint32_t res = s[0] + s[3], t = s[1] << 9;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl32(s[3], 11);
    return res;
}

/* uniform in [0, 1) */
static inline float rng_f(Rng *r) {
    if (r->parity) return 0.5f;
    return (rng_u32(r) >> 8) * (1.0f / 16777216.0f);
}

/* ------------------------------------------------------------------ */
/* Entities                                                            */
/* ------------------------------------------------------------------ */

enum { K_NONE = 0, K_TANK, K_BULLET, K_TRAP, K_DRONE, K_SHAPE,
       K_SWARM, K_NECRO, K_MINION, K_ROCKET, K_SKIMMER, N_KINDS };
/* drones, swarm drones, claimed squares and minions share the drone behaviour */
#define IS_DRONE(k) ((k) == K_DRONE || (k) == K_SWARM || (k) == K_NECRO || (k) == K_MINION)
/* projectiles that carry their own barrels */
#define HAS_SUB_BARRELS(k) ((k) >= K_MINION && (k) <= K_SKIMMER)
enum { SH_SQUARE, SH_TRIANGLE, SH_PENTAGON, SH_ALPHA, SH_CRASHER_S, SH_CRASHER_L };

#define F_NO_OWN_TEAM 1u     /* never collides with its own team */
#define F_ONLY_SAME_OWNER 2u /* within a team, collides only with same owner */
#define F_ESCAPE_ARENA 4u    /* not clamped to the arena */

#define TEAM_ARENA 1
#define OWNER_ARENA (-1)
#define PLAYER_TEAM(p) (2 + (p))
#define PLAYER_OWNER(p) (-100 - (p))

typedef struct {
    uint8_t kind, shape, sides, flags;
    int8_t death_frame;   /* -1 alive; 5..1 dying */
    uint8_t use_pos_angle, ai_has_target, rest_cycle;
    uint8_t flashing, shiny, can_control;
    uint8_t reserved;     /* free slot held for a barrel of a live rocket, skimmer or minion (see ent_reserve) */
    int16_t player;       /* owning player slot, -1 for shapes */
    int16_t barrel;       /* projectile: barrel index on its tank */
    int32_t target;       /* AI target ref (id | gen << 16), -1 none */
    uint16_t gen;
    int16_t ai_hash;
    int32_t team, owner;
    int32_t tank_ref;     /* projectile: shooter ref */
    float x, y, vx, vy, angle, size;
    float absorb, push;
    float health, max_health, dmg, dmg_red, min_mult, max_mult, regen;
    float score_reward, death_accel, opacity;
    int32_t last_dmg_tick, spawn_tick, life, coll_end;
    float base_accel, base_speed, move_angle;
    float orbit_angle, orbit_rate, rot_rate, shape_vel, turn_target, crash_speed;
    int32_t turning;
    float ai_mx, ai_my, ai_mvx, ai_mvy;
    /* rockets, skimmers and minions: their own barrels' shoot cycle */
    float sub_pos, sub_reload, sub_accel, spin;
    int32_t sub_slot[2];  /* ids held for those barrels, -1 none */
    uint8_t sub_fire;
    /* tanks: drone kind and tick of the last target search around this tank that found nothing */
    uint8_t ai_none_kind;
    int32_t ai_none_tick;
} Ent;

static inline int ent_ref(const Ent *ents, int id) { return id | ((int)ents[id].gen << 16); }

/* ------------------------------------------------------------------ */
/* Players                                                             */
/* ------------------------------------------------------------------ */

typedef struct {
    int active, is_agent, bot_kind;
    int ent;                  /* body entity id, -1 when dead */
    int tank;
    int level;
    float score;
    int stats[N_STATS], stat_lim[N_STATS], stats_avail;
    float move_speed, reload_time, fov, scale;
    int spawn_tick, respawn_level, respawn_at;
    float shoot_pos[MAX_BARRELS], shoot_reload[MAX_BARRELS];
    int drone_count[MAX_BARRELS];
    /* inputs */
    float mvx, mvy, mx, my;
    int fire, repel;
    float cam_x, cam_y; int zoomed;
    /* episode bookkeeping */
    float r_acc;                /* reward accumulated since last decision */
    int died, kills, life_ticks;
    float dmg_dealt, dmg_taken, ep_return, peak_score, hp_frac_prev, spawn_score;
    int ticks_fighting, ticks_farming;
    int bot_target, bot_timer, bot_strafe;
    int manual;                 /* inputs are set directly (human play); actions are ignored */
    /* behaviour of the current life (for analytics) */
    int near_ticks, fire_ticks, move_ticks, death_cause;
    float gain_kills;
    /* totals since the arena was reset (for evaluation matches) */
    float total_gain;
    int kills_total, deaths_total;
    /* scripted build of this life (cfg.scripted_builds) */
    int build_tank, build_stats[N_STATS];
    /* truce watch: last tick this player and another tank hurt each other, and ticks spent
     * near another tank long after that */
    int last_pvp_tick, peace_ticks;
    /* score this life was handed by a random start level; it is not paid out to whoever kills it */
    float free_score;
} Player;

/* An auto turret mounted on a player's tank (Auto 3/5, Auto Gunner, Auto
 * Trapper, Auto Smasher). Turrets are not entities; they live with the player. */
typedef struct {
    float angle;            /* world angle of the turret barrel */
    float pos, reload;      /* shoot cycle */
    float accel, aim_accel; /* bullet acceleration now, and the value the AI leads with (one tick behind) */
    float passive;          /* idle rotation per tick */
    float mx, my;           /* AI aim point */
    int32_t target;         /* AI target ref, -1 none */
    int16_t ai_hash;
    uint8_t has_target, fire;
} AutoTurret;

/* ------------------------------------------------------------------ */
/* Spatial grid                                                        */
/* ------------------------------------------------------------------ */

#define GRID_CELL 384.0f
/* grid boxes are from the start of the tick; entities move < this much per tick */
#define VIEW_MARGIN 128.0f
typedef struct {
    int nx, ny;
    float ox, oy, inv;
    int *start;    /* nx*ny + 1 */
    int *fill;     /* nx*ny scratch */
    int *items;
    int cap_items;
    int *stamp;    /* per entity, for query de-duplication */
    int query_id;
} Grid;

/* ------------------------------------------------------------------ */
/* Environment                                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    float n, sum_return, sum_len, sum_score, sum_kills, sum_level, sum_gain;
} DiepLog;

/* Behaviour totals over finished lives. cause: 0 survived to the arena reset,
 * 1 rammed by a tank, 2 killed by a tank's projectile, 3 killed by a shape. */
enum { CAUSE_NONE, CAUSE_TANK, CAUSE_PROJECTILE, CAUSE_SHAPE, N_CAUSES };
typedef struct {
    float n, dmg_dealt, dmg_taken, near_ticks, fire_ticks, move_ticks, life_ticks, gain_shapes, gain_kills, peace_ticks;
    float cause[N_CAUSES], stats[N_STATS], unspent, tank_hist[N_TANK_IDS];
} DiepBeh;

typedef struct {
    DiepConfig cfg;
    Rng rng;
    int tick;
    float half;
    Ent *ents;
    int cap, last_id, free_hint;
    Player players[MAX_PLAYERS];
    int n_players;
    int *shape_refs;
    Grid grid;
    int ai_hash_counter;
    AutoTurret turrets[MAX_PLAYERS][MAX_TURRETS];
    float turret_rot[MAX_PLAYERS]; /* angle of the ring Auto 3/5 turrets are mounted on */
    int base_level;  /* cfg.rand_level_spread: this arena's base start level */
    /* finished lives are logged per group: agents the caller marked as group 0 (default),
     * agents marked as group 1 (e.g. frozen opponents), and scripted bots */
    DiepLog log, opp_log, bot_log;
    DiepBeh beh, opp_beh, bot_beh;
    uint8_t group[MAX_PLAYERS];
    int aim_ref[MAX_PLAYERS];   /* entity an aim-at-target action is following this decision, -1 none */
    /* > 0: group-1 agents (frozen opponents) start every life at a random level from this one to 45,
     * so the other tanks practise being the weaker one. Set by the caller, kept across resets. */
    int opp_level_min;
    int kill_agents_only;   /* 1: w_kill is paid for killing agents, not scripted bots; 2: only for killing
                             * group-1 agents (a hunter's prey). Kept across resets. */
    /* who killed whom since the arena was reset: [killer][victim] (statistics only, never read by the game) */
    int kill_matrix[MAX_PLAYERS][MAX_PLAYERS];
    /* agent buffers (owned by caller) */
    float *obs;
    int32_t *actions;
    float *rewards;
    uint8_t *terminals, *truncations, *masks;
} Env;

static float LEVEL_SCORE[MAX_LEVEL + 1];

static inline void init_level_table(void) {
    static int done = 0;
    if (done) return;
    double t[MAX_LEVEL];
    t[0] = 0;
    for (int i = 1; i < MAX_LEVEL; i++) {
        double m = i < 31 ? i : 31;
        t[i] = t[i - 1] + (40.0 / 9.0 * pow(1.06, i - 1) * m);
    }
    LEVEL_SCORE[0] = 0;
    for (int l = 1; l <= MAX_LEVEL; l++) LEVEL_SCORE[l] = (float)t[l - 1];
    done = 1;
}

static inline float level_to_score(int level) {
    if (level >= MAX_LEVEL) return LEVEL_SCORE[MAX_LEVEL];
    if (level <= 0) return 0;
    return LEVEL_SCORE[level];
}

static inline int stat_count(int level) {
    if (level <= 0) return 0;
    if (level <= 28) return level - 1;
    return level / 3 + 18;
}

/* ------------------------------------------------------------------ */
/* Entity pool (lowest free id, like the reference server)             */
/* ------------------------------------------------------------------ */

static int ent_alloc(Env *e) {
    for (int id = e->free_hint; id < e->cap; id++) {
        if (e->ents[id].kind == K_NONE && !e->ents[id].reserved) {
            uint16_t gen = e->ents[id].gen + 1;
            memset(&e->ents[id], 0, sizeof(Ent));
            Ent *t = &e->ents[id];
            t->gen = gen ? gen : 1;
            t->death_frame = -1;
            t->player = -1;
            t->barrel = -1;
            t->target = -1;
            t->tank_ref = -1;
            t->absorb = 1.0f;
            t->push = 8.0f;
            t->health = t->max_health = 1.0f;
            t->dmg = 8.0f;
            t->dmg_red = 1.0f;
            t->min_mult = 1.0f;
            t->max_mult = 4.0f;
            t->death_accel = 0.9f;
            t->opacity = 1.0f;
            t->last_dmg_tick = -1;
            t->sub_slot[0] = t->sub_slot[1] = -1;
            t->ai_none_tick = -1;
            e->free_hint = id + 1;
            if (id > e->last_id) e->last_id = id;
            return id;
        }
    }
    return -1;
}

static void ent_free(Env *e, int id) {
    for (int k = 0; k < 2; k++) {
        int s = e->ents[id].sub_slot[k];
        if (s < 0) continue;
        e->ents[s].reserved = 0;
        if (s < e->free_hint) e->free_hint = s;
    }
    e->ents[id].kind = K_NONE;
    if (id < e->free_hint) e->free_hint = id;
    while (e->last_id >= 0 && e->ents[e->last_id].kind == K_NONE) e->last_id--;
}

/* In the reference a barrel is an entity too. Tank barrels are created with
 * the tank and do not matter here, but a rocket, skimmer or minion takes the
 * next free ids for its barrels when it is fired and gives them back when it
 * dies. Bullets take the lowest free id, and a bullet whose id is above its
 * shooter's is ticked once more in the tick it is fired, so those ids are held
 * here as well to keep the same order. A held slot stays K_NONE. */
static void ent_reserve(Env *e, int owner, int k) {
    for (int id = e->free_hint; id < e->cap; id++) {
        if (e->ents[id].kind == K_NONE && !e->ents[id].reserved) {
            e->ents[id].reserved = 1;
            e->ents[owner].sub_slot[k] = id;
            return;
        }
    }
}

static inline Ent *ref_get(Env *e, int ref) {
    if (ref < 0) return NULL;
    int id = ref & 0xFFFF;
    Ent *t = &e->ents[id];
    if (t->kind == K_NONE || t->gen != (uint16_t)(ref >> 16)) return NULL;
    return t;
}

/* ------------------------------------------------------------------ */
/* Grid                                                                */
/* ------------------------------------------------------------------ */

static void grid_init(Env *e) {
    Grid *g = &e->grid;
    float ext = e->half + ARENA_PADDING + 400.0f;
    g->ox = -ext;
    g->oy = -ext;
    g->inv = 1.0f / GRID_CELL;
    g->nx = g->ny = (int)ceilf(2 * ext / GRID_CELL) + 1;
    g->start = calloc((size_t)g->nx * g->ny + 1, sizeof(int));
    g->fill = calloc((size_t)g->nx * g->ny, sizeof(int));
    g->cap_items = e->cap * 16;
    g->items = malloc(sizeof(int) * g->cap_items);
    g->stamp = calloc(e->cap, sizeof(int));
}

static inline int gclamp(int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); }

static inline void cell_range(const Grid *g, const Ent *t, int *x0, int *y0, int *x1, int *y1) {
    *x0 = gclamp((int)((t->x - t->size - g->ox) * g->inv), g->nx);
    *x1 = gclamp((int)((t->x + t->size - g->ox) * g->inv), g->nx);
    *y0 = gclamp((int)((t->y - t->size - g->oy) * g->inv), g->ny);
    *y1 = gclamp((int)((t->y + t->size - g->oy) * g->inv), g->ny);
}

static void grid_build(Env *e) {
    Grid *g = &e->grid;
    int ncell = g->nx * g->ny;
    memset(g->start, 0, sizeof(int) * (ncell + 1));
    for (int i = 0; i <= e->last_id; i++) {
        Ent *t = &e->ents[i];
        if (t->kind == K_NONE) continue;
        int x0, y0, x1, y1;
        cell_range(g, t, &x0, &y0, &x1, &y1);
        for (int cy = y0; cy <= y1; cy++)
            for (int cx = x0; cx <= x1; cx++) g->start[cy * g->nx + cx + 1]++;
    }
    for (int c = 0; c < ncell; c++) g->start[c + 1] += g->start[c];
    int total = g->start[ncell];
    if (total > g->cap_items) {
        g->cap_items = total * 2;
        g->items = realloc(g->items, sizeof(int) * g->cap_items);
    }
    int *fill = g->fill;
    memcpy(fill, g->start, sizeof(int) * ncell);
    for (int i = 0; i <= e->last_id; i++) {
        Ent *t = &e->ents[i];
        if (t->kind == K_NONE) continue;
        int x0, y0, x1, y1;
        cell_range(g, t, &x0, &y0, &x1, &y1);
        for (int cy = y0; cy <= y1; cy++)
            for (int cx = x0; cx <= x1; cx++) g->items[fill[cy * g->nx + cx]++] = i;
    }
}

/* Calls fn(e, id) once per entity whose cells overlap the rectangle. */
#define GRID_QUERY(e, qx, qy, hw, hh, ID, ...)                                         \
    do {                                                                                \
        Grid *g_ = &(e)->grid;                                                          \
        int qid_ = ++g_->query_id;                                                      \
        int x0_ = gclamp((int)(((qx) - (hw) - g_->ox) * g_->inv), g_->nx);              \
        int x1_ = gclamp((int)(((qx) + (hw) - g_->ox) * g_->inv), g_->nx);              \
        int y0_ = gclamp((int)(((qy) - (hh) - g_->oy) * g_->inv), g_->ny);              \
        int y1_ = gclamp((int)(((qy) + (hh) - g_->oy) * g_->inv), g_->ny);              \
        for (int cy_ = y0_; cy_ <= y1_; cy_++)                                          \
            for (int cx_ = x0_; cx_ <= x1_; cx_++) {                                    \
                int c_ = cy_ * g_->nx + cx_;                                            \
                for (int k_ = g_->start[c_]; k_ < g_->start[c_ + 1]; k_++) {            \
                    int ID = g_->items[k_];                                             \
                    if (g_->stamp[ID] == qid_) continue;                                \
                    g_->stamp[ID] = qid_;                                               \
                    if ((e)->ents[ID].kind == K_NONE) continue;                         \
                    __VA_ARGS__                                                         \
                }                                                                       \
            }                                                                           \
    } while (0)

/* ------------------------------------------------------------------ */
/* Physics helpers                                                     */
/* ------------------------------------------------------------------ */

static inline void add_vel(Ent *t, float ang, float mag) {
    t->vx += cosf(ang) * mag;
    t->vy += sinf(ang) * mag;
}

static inline float norm_angle(float a) {
    float r = fmodf(a, D_PI2);
    return fmodf(r + D_PI2, D_PI2);
}

static void ent_destroy(Env *e, Ent *t) {
    (void)e;
    t->health = 0;
    if (t->death_frame < 0) t->death_frame = 5;
}

/* ------------------------------------------------------------------ */
/* Players: stats, levels, tanks                                       */
/* ------------------------------------------------------------------ */

static inline const TankDef *tdef(int id) { return &TANK_DEFS[id]; }
static inline const BarrelDef *bdef(int tank, int b) { return &BARREL_DEFS[TANK_DEFS[tank].barrel_start + b]; }

static float tank_base_size(const TankDef *d) {
    if (d->sides == 4) return D_SQRT2 * 32.5f;
    if (d->sides == 16) return D_SQRT2 * 25.0f;
    return 50.0f;
}

static void player_calc_stats(Env *e, Player *p) {
    const TankDef *d = tdef(p->tank);
    Ent *t = p->ent >= 0 ? &e->ents[p->ent] : NULL;
    p->reload_time = 15.0f * powf(0.914f, (float)p->stats[ST_RELOAD]);
    p->move_speed = d->speed * 2.55f * powf(1.07f, (float)p->stats[ST_MOVE]) / powf(1.015f, (float)(p->level - 1));
    for (int b = 0; b < d->n_barrels && b < MAX_BARRELS; b++) {
        float rt = p->reload_time * bdef(p->tank, b)->reload;
        if (rt != p->shoot_reload[b]) {
            if (p->shoot_reload[b] > 0) p->shoot_pos[b] *= rt / p->shoot_reload[b];
            p->shoot_reload[b] = rt;
        }
    }
    if (!t) return;
    t->dmg = (float)p->stats[ST_BODY] + 5.0f + d->body_damage;
    float old_max = t->max_health;
    t->max_health = d->max_health + 2.0f * (p->level - 1) + p->stats[ST_HP] * 20.0f;
    if (t->health == old_max) t->health = t->max_health;
    else if (t->max_health != old_max) t->health *= t->max_health / old_max;
    t->regen = (t->max_health * 4.0f * p->stats[ST_REGEN] + t->max_health) / 25000.0f;
}

static void player_set_fov(Player *p) {
    p->fov = (0.55f * tdef(p->tank)->field_factor) / powf(1.01f, (p->level - 1) / 2.0f);
}

static void kill_projectiles_of(Env *e, int tank_ref, int drones_only);

/* Barrels that are not in the generated table (constants from the reference). */
static const BarrelDef AUTO_TURRET = {0, 0, 0, 55.0f, 42.0f * 0.7f, 0.01f, 1.0f, 0.3f, BT_BULLET, -1, 0, 0,
                                      1.0f, 1.0f, 0.3f, 1.2f, 1.0f, 1.0f, 1.0f};
static const BarrelDef AUTO_TURRET_RING = {0, 0, 0, 55.0f, 42.0f * 0.7f, 0.01f, 1.0f, 0.3f, BT_BULLET, -1, 0, 0,
                                           1.0f, 1.0f, 0.4f, 1.2f, 1.0f, 1.0f, 1.0f};
static const BarrelDef MINION_BARREL = {0, 0, 0, 85.0f, 50.4f, 0, 1.0f, 1.0f, BT_BULLET, -1, 0, 0,
                                        1.0f, 0.4f, 0.4f, 0.8f, 1.0f, 1.0f, 1.0f};
static const BarrelDef ROCKET_BARREL = {D_PI, 0, 0, 70.0f, 36.0f, 0, 0.15f, 3.3f, BT_BULLET, -1, 0, 0,
                                        1.0f, 0.3f, 0.6f, 1.5f, 5.0f, 0.1f, 1.0f};
static const BarrelDef SKIMMER_BARREL = {0, 0, 0, 70.0f, 42.0f, 0, 0.35f, 0, BT_BULLET, -1, 0, 0,
                                         1.0f, 0.3f, 0.6f, 1.1f, 1.0f, 0.25f, 1.0f};
#define TURRET_RING_OFFSET 0.8f /* ring turrets sit at this fraction of the body radius */
#define TURRET_BASE_SIZE 25.0f
#define TURRET_VIEW 1700.0f

static inline const BarrelDef *turret_def(const TankDef *d) { return d->auto_ring ? &AUTO_TURRET_RING : &AUTO_TURRET; }

/* Auto turrets are rebuilt with the tank, like its barrels. */
static void turrets_init(Env *e, Player *p) {
    const TankDef *d = tdef(p->tank);
    int pi = (int)(p - e->players);
    e->turret_rot[pi] = 0;
    for (int i = 0; i < d->n_auto && i < MAX_TURRETS; i++) {
        AutoTurret *a = &e->turrets[pi][i];
        memset(a, 0, sizeof *a);
        a->target = -1;
        a->ai_hash = (int16_t)(e->ai_hash_counter++ % 16384);
        a->passive = rng_f(&e->rng) < 0.5f ? 0.01f : -0.01f;
        if (d->auto_ring) a->passive = 0.01f;
        a->pos = a->reload = p->reload_time; /* rescaled to the real reload on the first tick */
        a->accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * turret_def(d)->b_speed;
        a->aim_accel = 1.0f;
    }
}

static void player_set_tank(Env *e, Player *p, int tank) {
    const TankDef *d = tdef(tank);
    Ent *t = &e->ents[p->ent];
    /* barrels are rebuilt: drones belonging to old barrels die */
    kill_projectiles_of(e, ent_ref(e->ents, p->ent), 1);
    p->tank = tank;
    t->sides = (uint8_t)d->sides;
    t->opacity = 1.0f;
    for (int i = 0; i < N_STATS; i++) {
        p->stat_lim[i] = d->stat_max[i];
        if (p->stats[i] > p->stat_lim[i]) {
            p->stats_avail += p->stats[i] - p->stat_lim[i];
            p->stats[i] = p->stat_lim[i];
        }
    }
    t->size = tank_base_size(d) * p->scale;
    t->absorb = d->absorb;
    for (int b = 0; b < MAX_BARRELS; b++) {
        p->shoot_reload[b] = 0;
        p->shoot_pos[b] = 0;
        p->drone_count[b] = 0;
    }
    for (int b = 0; b < d->n_barrels && b < MAX_BARRELS; b++) {
        float rt = p->reload_time * bdef(tank, b)->reload;
        p->shoot_reload[b] = rt;
        p->shoot_pos[b] = rt;
    }
    turrets_init(e, p);
    player_set_fov(p);
    player_calc_stats(e, p);
}

static void player_set_level(Env *e, Player *p, int level) {
    int prev = p->level;
    p->level = level;
    float ls = level_to_score(level);
    if (level <= MAX_LEVEL) p->score = ls;
    if (p->ent >= 0) {
        Ent *t = &e->ents[p->ent];
        float f = powf(1.01f, (float)(level - prev));
        p->scale *= f;
        t->size *= f;
        player_calc_stats(e, p);
        if (level <= MAX_LEVEL) t->score_reward = ls;
    }
    p->stats_avail += stat_count(level) - stat_count(prev);
    player_set_fov(p);
}

static inline float log_score(const Env *e, float score) {
    return log1pf((score > 0 ? score : 0) / e->cfg.score_scale);
}

/* level a player comes back at after dying at `level` (the game's rule) */
static inline int respawn_level_for(int level) {
    int l = level - 1;
    if (l < 1) l = 1;
    int cap = (int)floorf(sqrtf((float)level) * 3.2796f);
    return l < cap ? l : cap;
}

/* what dying right now would cost this player under the log reward */
static inline float death_cost(const Env *e, const Player *p) {
    float lost = log_score(e, p->score) - log_score(e, level_to_score(respawn_level_for(p->level)));
    if (lost < 0) lost = 0;
    return e->cfg.w_death * lost + e->cfg.w_death_base;
}

static void player_calc_level(Env *e, Player *p) {
    if (p->ent < 0) return;
    float score = p->score;
    int nl = p->level;
    while (nl < MAX_LEVEL && score - level_to_score(nl + 1) >= 0) nl++;
    if (nl != p->level) {
        player_set_level(e, p, nl);
        p->score = score;
    }
}

static void player_add_score(Env *e, Player *p, float s) {
    if (e->cfg.log_reward) p->r_acc += e->cfg.w_score * (log_score(e, p->score + s) - log_score(e, p->score));
    else p->r_acc += e->cfg.w_score * s;
    p->score += s;
    p->total_gain += s;
    if (p->score > p->peak_score) p->peak_score = p->score;
    player_calc_level(e, p);
}

static int player_upgrade_stat(Env *e, Player *p, int stat) {
    if (p->ent < 0 || p->stats_avail <= 0 || stat < 0 || stat >= N_STATS) return 0;
    if (p->stats[stat] >= p->stat_lim[stat]) return 0;
    p->stats[stat]++;
    p->stats_avail--;
    player_calc_stats(e, p);
    return 1;
}

/* index into the tank's supported-upgrade list */
static int player_upgrade_tank(Env *e, Player *p, int idx) {
    if (p->ent < 0) return 0;
    const TankDef *d = tdef(p->tank);
    if (idx < 0 || idx >= d->n_upgrades) return 0;
    int to = d->upgrades[idx];
    if (!tdef(to)->supported || tdef(to)->level_req > p->level) return 0;
    player_set_tank(e, p, to);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Scripted builds                                                     */
/* ------------------------------------------------------------------ */

/* BUILD_PARENT[t]: the tank t is upgraded from (-1: Basic or not reachable) */
static int BUILD_PARENT[N_TANK_IDS], BUILD_LEAVES[N_TANK_IDS], BUILD_ALL[N_TANK_IDS], N_BUILD_LEAVES, N_BUILD_ALL;

static void build_init(void) {
    static int done = 0;
    if (done) return;
    for (int i = 0; i < N_TANK_IDS; i++) BUILD_PARENT[i] = -1;
    int queue[N_TANK_IDS], qh = 0, qt = 0;
    queue[qt++] = 0;
    while (qh < qt) {
        int t = queue[qh++];
        const TankDef *d = tdef(t);
        int kids = 0;
        for (int u = 0; u < d->n_upgrades; u++) {
            int to = d->upgrades[u];
            if (to <= 0 || to >= N_TANK_IDS || !tdef(to)->supported || BUILD_PARENT[to] >= 0) continue;
            BUILD_PARENT[to] = t;
            queue[qt++] = to;
            kids++;
        }
        BUILD_ALL[N_BUILD_ALL++] = t;
        if (!kids && t != 0) BUILD_LEAVES[N_BUILD_LEAVES++] = t;
    }
    done = 1;
}

/* stat order: move, reload, bullet damage, penetration, bullet speed, body damage, max health, regen */
static const float BUILD_TEMPLATES[4][N_STATS] = {
    {2, 7, 7, 7, 7, 0, 3, 0}, /* glass cannon */
    {3, 6, 7, 7, 5, 0, 5, 0}, /* balanced shooter */
    {2, 5, 6, 6, 3, 2, 6, 3}, /* sturdy shooter */
    {7, 5, 0, 0, 0, 7, 7, 7}, /* rammer */
};

/* Pick this life's target tank and stat allocation. */
static void build_sample(Env *e, Player *p) {
    build_init();
    int target = e->cfg.build_target;
    if (target < 0 || target >= N_TANK_IDS || (target != 0 && BUILD_PARENT[target] < 0)) {
        if (N_BUILD_LEAVES > 0 && rng_f(&e->rng) < 0.85f) target = BUILD_LEAVES[(int)(rng_f(&e->rng) * N_BUILD_LEAVES)];
        else target = BUILD_ALL[(int)(rng_f(&e->rng) * N_BUILD_ALL)];
    }
    p->build_tank = target;
    const TankDef *d = tdef(target);
    float r = rng_f(&e->rng);
    int tpl = r < 0.45f ? 0 : r < 0.75f ? 1 : r < 0.90f ? 2 : 3;
    float w[N_STATS];
    int total = 0;
    for (int s = 0; s < N_STATS; s++) {
        w[s] = BUILD_TEMPLATES[tpl][s] + (rng_f(&e->rng) - 0.5f) * 3.0f;
        if (w[s] < 0 || d->stat_max[s] == 0) w[s] = 0;
        p->build_stats[s] = 0;
    }
    /* hand out the 33 points in proportion to the weights, within the target tank's limits */
    while (total < 33) {
        int best = -1;
        float bv = -1;
        for (int s = 0; s < N_STATS; s++) {
            if (p->build_stats[s] >= d->stat_max[s]) continue;
            float v = (w[s] + 1e-3f) / (p->build_stats[s] + 1);
            if (v > bv) { bv = v; best = s; }
        }
        if (best < 0) break;
        p->build_stats[best]++;
        total++;
    }
}

/* Take every upgrade and spend every stat point the build allows right now. */
static void build_apply(Env *e, Player *p) {
    if (p->ent < 0 || p->build_tank < 0) return;
    for (int guard = 0; guard < 8 && p->tank != p->build_tank; guard++) {
        int step = p->build_tank;
        while (step > 0 && BUILD_PARENT[step] != p->tank) step = BUILD_PARENT[step];
        if (step <= 0 || tdef(step)->level_req > p->level) break;
        player_set_tank(e, p, step);
    }
    while (p->stats_avail > 0) {
        int best = -1;
        float bv = 0;
        for (int s = 0; s < N_STATS; s++) {
            int want = p->build_stats[s] - p->stats[s];
            if (want <= 0 || p->stats[s] >= p->stat_lim[s]) continue;
            float v = (float)want / p->build_stats[s];
            if (v > bv) { bv = v; best = s; }
        }
        if (best < 0 || !player_upgrade_stat(e, p, best)) break;
    }
}

/* ------------------------------------------------------------------ */
/* Spawning                                                            */
/* ------------------------------------------------------------------ */

static int tank_within(Env *e, float x, float y, float r) {
    int found = 0;
    GRID_QUERY(e, x, y, r, r, id, {
        Ent *t = &e->ents[id];
        if (t->kind == K_TANK) {
            float dx = t->x - x, dy = t->y - y;
            if (dx * dx + dy * dy < r * r) { found = 1; }
        }
    });
    return found;
}

static void find_spawn(Env *e, float *ox, float *oy) {
    float w = e->half * 2;
    float x = truncf(rng_f(&e->rng) * w - w / 2), y = truncf(rng_f(&e->rng) * w - w / 2);
    for (int i = 0; i < 20; i++) {
        if (tank_within(e, x, y, 1000.0f)) {
            x = truncf(rng_f(&e->rng) * w - w / 2);
            y = truncf(rng_f(&e->rng) * w - w / 2);
            continue;
        }
        break;
    }
    *ox = x;
    *oy = y;
}

static void find_player_spawn(Env *e, float *ox, float *oy) {
    float x, y;
    find_spawn(e, &x, &y);
    for (int i = 0; i < 20; i++) {
        if (fmaxf(x, y) < e->half / 2 && fminf(x, y) > -e->half / 2) {
            find_spawn(e, &x, &y);
            continue;
        }
        break;
    }
    *ox = x;
    *oy = y;
}

static int spawn_shape_at(Env *e, int type, float x, float y, int shiny) {
    int id = ent_alloc(e);
    if (id < 0) return -1;
    Ent *t = &e->ents[id];
    t->kind = K_SHAPE;
    t->shape = (uint8_t)type;
    t->team = TEAM_ARENA;
    t->owner = OWNER_ARENA;
    t->max_mult = 4.0f;
    float rot = 0.01f, orbit = 0.005f, vel = 1.0f;
    /* constructor order of random draws follows the reference */
    t->orbit_rate = (rng_f(&e->rng) < 0.5f ? -1.0f : 1.0f);
    t->rot_rate = (rng_f(&e->rng) < 0.5f ? -1.0f : 1.0f);
    t->orbit_angle = t->angle = rng_f(&e->rng) * D_PI2;
    switch (type) {
    case SH_SQUARE:
        t->health = t->max_health = 10; t->size = 55 * D_SQRT1_2; t->sides = 4; t->dmg = 2; t->score_reward = 10;
        break;
    case SH_TRIANGLE:
        t->health = t->max_health = 30; t->size = 55 * D_SQRT1_2; t->sides = 3; t->dmg = 2; t->score_reward = 25;
        break;
    case SH_PENTAGON:
    case SH_ALPHA: {
        int a = type == SH_ALPHA;
        rot /= 2; orbit /= 2; vel /= 2;
        t->health = t->max_health = a ? 3000 : 100;
        t->size = (a ? 200 : 75) * D_SQRT1_2;
        t->sides = 5;
        t->absorb = a ? 0.05f : 0.5f;
        t->push = 11;
        t->dmg = a ? 5 : 3;
        t->score_reward = a ? 3000 : 130;
        break;
    }
    case SH_CRASHER_S:
    case SH_CRASHER_L: {
        int l = type == SH_CRASHER_L;
        t->health = t->max_health = l ? 30 : 10;
        t->size = (l ? 55 : 35) * D_SQRT1_2;
        t->sides = 3;
        t->absorb = l ? 0.1f : 2.0f;
        t->push = l ? 12 : 8;
        t->score_reward = l ? 25 : 15;
        t->dmg = 2;
        t->crash_speed = l ? 2.64f : 2.602f;
        t->ai_hash = (int16_t)(e->ai_hash_counter++ % 16384);
        break;
    }
    }
    t->orbit_rate *= orbit;
    t->rot_rate *= rot;
    t->shape_vel = vel;
    if (shiny) {
        t->shiny = 1;
        t->score_reward *= 100;
        t->health = t->max_health *= 10;
    }
    t->x = x;
    t->y = y;
    return id;
}

static int spawn_shape(Env *e) {
    float x, y;
    find_spawn(e, &x, &y);
    float r = e->half;
    int id;
    if (fmaxf(x, y) < r / 10 && fminf(x, y) > -r / 10) {
        int alpha = rng_f(&e->rng) <= 0.05f;
        int shiny = !alpha && rng_f(&e->rng) < 1e-6f;
        id = spawn_shape_at(e, alpha ? SH_ALPHA : SH_PENTAGON, x, y, shiny);
    } else if (fmaxf(x, y) < r / 5 && fminf(x, y) > -r / 5) {
        int big = rng_f(&e->rng) < 0.2f;
        id = spawn_shape_at(e, big ? SH_CRASHER_L : SH_CRASHER_S, x, y, 0);
    } else {
        float rr = rng_f(&e->rng);
        int type = rr < 0.04f ? SH_PENTAGON : (rr < 0.20f ? SH_TRIANGLE : SH_SQUARE);
        int shiny = rng_f(&e->rng) < 1e-6f;
        id = spawn_shape_at(e, type, x, y, shiny);
    }
    return id;
}

static void spawn_player(Env *e, int pi, float x, float y) {
    Player *p = &e->players[pi];
    int id = ent_alloc(e);
    if (id < 0) return;
    Ent *t = &e->ents[id];
    t->kind = K_TANK;
    t->player = (int16_t)pi;
    t->team = PLAYER_TEAM(pi);
    t->owner = PLAYER_OWNER(pi);
    t->size = 50;
    t->sides = 1;
    t->flashing = 1;
    t->dmg_red = 0.0f;
    t->dmg = 5;
    t->max_mult = 6;
    t->x = x;
    t->y = y;
    p->ent = id;
    p->level = 1;
    p->score = 0;
    p->stats_avail = 0;
    for (int i = 0; i < N_STATS; i++) p->stats[i] = 0;
    p->scale = 1.0f;
    p->spawn_tick = e->tick;
    p->mvx = p->mvy = 0;
    p->fire = p->repel = 0;
    p->mx = x + 100;
    p->my = y;
    p->reload_time = 15.0f;
    player_set_tank(e, p, 0);
    int lvl = p->respawn_level > 0 ? p->respawn_level : 1;
    int rand_start = 0;
    if (e->cfg.rand_level_frac > 0 && rng_f(&e->rng) < e->cfg.rand_level_frac) {
        rand_start = 1;
        int lo = e->cfg.rand_level_min, hi = e->cfg.rand_level_max, sp = e->cfg.rand_level_spread;
        if (lo < 1) lo = 1;
        if (hi > MAX_LEVEL) hi = MAX_LEVEL;
        if (hi < lo) hi = lo;
        if (sp > 0) lvl = e->base_level - sp + (int)(rng_f(&e->rng) * (2 * sp + 1));
        else lvl = lo + (int)(rng_f(&e->rng) * (hi - lo + 1));
        if (lvl < lo) lvl = lo;
        if (lvl > hi) lvl = hi;
    }
    if (e->opp_level_min > 0 && p->is_agent && e->group[p - e->players] == 1) {
        rand_start = 1;
        lvl = e->opp_level_min + (int)(rng_f(&e->rng) * (MAX_LEVEL - e->opp_level_min + 1));
        if (lvl > MAX_LEVEL) lvl = MAX_LEVEL;
    }
    if (p->is_agent && e->cfg.spawn_level > 0) lvl = e->cfg.spawn_level;
    player_set_level(e, p, lvl);
    p->build_tank = -1;
    if (e->cfg.scripted_builds) {
        build_sample(e, p);
        if (!p->manual) build_apply(e, p);
    }
    p->last_pvp_tick = e->tick;
    p->peace_ticks = 0;
    p->peak_score = p->score;
    p->spawn_score = p->score;
    p->free_score = rand_start ? p->score : 0;
    p->life_ticks = 0;
    p->kills = 0;
    p->dmg_dealt = p->dmg_taken = 0;
    p->ticks_farming = p->ticks_fighting = 0;
    p->ep_return = 0;
    p->hp_frac_prev = 1.0f;
    p->near_ticks = p->fire_ticks = p->move_ticks = p->death_cause = 0;
    p->gain_kills = 0;
}

/* ------------------------------------------------------------------ */
/* Projectiles                                                         */
/* ------------------------------------------------------------------ */

static void kill_projectiles_of(Env *e, int tank_ref, int drones_only) {
    for (int i = 0; i <= e->last_id; i++) {
        Ent *t = &e->ents[i];
        if (t->kind == K_NONE || t->tank_ref != tank_ref) continue;
        if (drones_only && !IS_DRONE(t->kind)) continue;
        if (IS_DRONE(t->kind)) {
            /* barrel no longer exists: drone is removed via death animation */
            t->barrel = -1;
        }
        ent_destroy(e, t);
    }
}

static void barrel_shoot(Env *e, int tank_id, int b) {
    Ent *tk = &e->ents[tank_id];
    Player *p = &e->players[tk->player];
    const BarrelDef *bd = bdef(p->tank, b);
    if (bd->btype == BT_NECRO || bd->btype > BT_SKIMMER) return; /* claimed squares are never fired */
    float scatter = (D_PI / 180.0f) * bd->b_scatter * (rng_f(&e->rng) - 0.5f) * 10.0f;
    float ang = bd->angle + scatter + tk->angle;
    add_vel(tk, ang + D_PI, bd->recoil * 2.0f);

    int id = ent_alloc(e);
    if (id < 0) return;
    tk = &e->ents[tank_id];
    Ent *t = &e->ents[id];
    float sc = p->scale;
    float bsize = bd->size * sc, bwidth = bd->width * sc;
    float accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * bd->b_speed;
    int bdmg = p->stats[ST_BDMG], bpen = p->stats[ST_BPEN];

    t->kind = K_BULLET;
    t->player = tk->player;
    t->barrel = (int16_t)b;
    t->tank_ref = ent_ref(e->ents, tank_id);
    t->team = tk->team;
    t->owner = t->tank_ref;
    t->sides = 1;
    t->flags = F_NO_OWN_TEAM | F_ESCAPE_ARENA;
    t->size = (bwidth / 2.0f) * bd->b_size_ratio;
    t->absorb = bd->b_absorb;
    t->push = ((7.0f / 3.0f) + bdmg) * bd->b_damage * bd->b_absorb;
    t->base_accel = accel;
    t->base_speed = accel + 30.0f - rng_f(&e->rng) * bd->b_scatter;
    t->health = t->max_health = (1.5f * bpen + 2.0f) * bd->b_health;
    t->dmg = (7.0f + bdmg * 3.0f) * bd->b_damage;
    t->min_mult = 0.25f;
    t->max_mult = 1.0f;
    t->death_accel = 0.5f;
    t->life = (int32_t)(bd->b_life * 75.0f);
    t->spawn_tick = e->tick;
    t->move_angle = ang;
    t->x = tk->x + cosf(ang) * bsize - sinf(ang) * bd->offset * sc + cosf(ang) * bd->distance;
    t->y = tk->y + sinf(ang) * bsize + cosf(ang) * bd->offset * sc + sinf(ang) * bd->distance;
    t->angle = ang;
    t->opacity = 1.0f;

    if (bd->btype == 1) { /* trap */
        t->kind = K_TRAP;
        t->base_speed = accel / 2.0f + 30.0f - rng_f(&e->rng) * bd->b_scatter;
        t->base_accel = 0;
        t->sides = 3;
        t->flags = (t->flags & ~F_NO_OWN_TEAM) | F_ONLY_SAME_OWNER;
        t->coll_end = t->life >> 3;
        t->life = ((int32_t)(600.0f * bd->b_life)) >> 3;
        t->angle = rng_f(&e->rng) * D_PI2;
    } else if (bd->btype == BT_DRONE || bd->btype == BT_SWARM || bd->btype == BT_MINION) { /* drone */
        t->kind = K_DRONE;
        t->use_pos_angle = 1;
        t->can_control = bd->can_control;
        t->sides = 3;
        t->flags = (t->flags & ~F_NO_OWN_TEAM) | F_ONLY_SAME_OWNER;
        t->flags ^= F_ESCAPE_ARENA;
        t->life = bd->b_life != -1.0f ? (int32_t)(88.0f * bd->b_life) : INT32_MAX;
        t->death_accel = 1.0f;
        t->push = 4.0f;
        t->absorb = bd->b_absorb;
        t->base_speed /= 3.0f;
        t->min_mult = t->max_mult = 1.0f;
        t->rest_cycle = 1;
        t->ai_hash = (int16_t)(e->ai_hash_counter++ % 16384);
        p->drone_count[b]++;
        if (bd->btype == BT_SWARM) {
            t->kind = K_SWARM;
            t->flags |= F_ESCAPE_ARENA | F_NO_OWN_TEAM;
        } else if (bd->btype == BT_MINION) {
            t->kind = K_MINION;
            t->use_pos_angle = 0;
            t->sides = 1;
            t->size *= 1.2f;
            t->sub_reload = 1.0f;
            t->sub_pos = t->sub_reload * MINION_BARREL.reload;
            t->sub_accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * MINION_BARREL.b_speed;
            ent_reserve(e, id, 0);
        }
    } else if (bd->btype == BT_ROCKET) {
        t->kind = K_ROCKET;
        t->life = (int32_t)ceilf(bd->b_life * 75.0f);
        t->sub_reload = 1.0f;
        t->sub_pos = t->sub_reload * ROCKET_BARREL.reload;
        t->sub_accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * ROCKET_BARREL.b_speed;
        ent_reserve(e, id, 0);
    } else if (bd->btype == BT_SKIMMER) {
        t->kind = K_SKIMMER;
        t->life = (int32_t)ceilf(bd->b_life * 75.0f);
        t->spin = p->repel ? -0.1f : 0.1f;
        t->sub_fire = 1;
        t->sub_reload = 15.0f;
        t->sub_pos = t->sub_reload * SKIMMER_BARREL.reload;
        t->sub_accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * SKIMMER_BARREL.b_speed;
        ent_reserve(e, id, 0);
        ent_reserve(e, id, 1);
    }
}

/* A plain bullet from a barrel that is not in the tank table: an auto turret,
 * or the barrel of a rocket, skimmer or minion. The barrel sits at (sx, sy)
 * and points along base_ang; recoil goes to entity recoil_id. Stats come from
 * the owning player, kills are credited to the tank behind tank_ref. */
static void shoot_bullet(Env *e, const BarrelDef *bd, int recoil_id, int tank_ref, int pi, float sx, float sy,
                         float base_ang, float bsize, float bwidth, float accel) {
    float scatter = (D_PI / 180.0f) * bd->b_scatter * (rng_f(&e->rng) - 0.5f) * 10.0f;
    float ang = bd->angle + scatter + base_ang;
    add_vel(&e->ents[recoil_id], ang + D_PI, bd->recoil * 2.0f);
    int id = ent_alloc(e);
    if (id < 0) return;
    const Ent *src = &e->ents[recoil_id];
    const Player *p = &e->players[pi];
    Ent *t = &e->ents[id];
    int bdmg = p->stats[ST_BDMG], bpen = p->stats[ST_BPEN];
    t->kind = K_BULLET;
    t->player = (int16_t)pi;
    t->tank_ref = tank_ref;
    t->team = src->team;
    t->owner = ent_ref(e->ents, recoil_id);
    t->sides = 1;
    t->flags = F_NO_OWN_TEAM | F_ESCAPE_ARENA;
    t->size = (bwidth / 2.0f) * bd->b_size_ratio;
    t->absorb = bd->b_absorb;
    t->push = ((7.0f / 3.0f) + bdmg) * bd->b_damage * bd->b_absorb;
    t->base_accel = accel;
    t->base_speed = accel + 30.0f - rng_f(&e->rng) * bd->b_scatter;
    t->health = t->max_health = (1.5f * bpen + 2.0f) * bd->b_health;
    t->dmg = (7.0f + bdmg * 3.0f) * bd->b_damage;
    t->min_mult = 0.25f;
    t->max_mult = 1.0f;
    t->death_accel = 0.5f;
    t->life = (int32_t)ceilf(bd->b_life * 75.0f);
    t->spawn_tick = e->tick;
    t->move_angle = ang;
    t->x = sx + cosf(ang) * bsize;
    t->y = sy + sinf(ang) * bsize;
    t->angle = ang;
}

/* The barrels a rocket (one, pointing backwards), a skimmer (two, opposite)
 * and a minion (one) carry. They share one shoot cycle per projectile. */
static void sub_barrels_tick(Env *e, int id) {
    Ent *t = &e->ents[id];
    const BarrelDef *bd = t->kind == K_MINION ? &MINION_BARREL : t->kind == K_ROCKET ? &ROCKET_BARREL : &SKIMMER_BARREL;
    float rt = t->sub_reload * bd->reload;
    if (t->sub_pos >= rt && !t->sub_fire) { t->sub_pos = rt; return; }
    if (t->sub_pos >= rt * (1.0f + bd->delay)) {
        float sf = t->size / 50.0f;
        /* rocket and skimmer barrels keep their unscaled width; a minion's scales with it */
        float bwidth = t->kind == K_MINION ? bd->width * sf : bd->width;
        shoot_bullet(e, bd, id, t->tank_ref, t->player, t->x, t->y, t->angle, bd->size * sf, bwidth, t->sub_accel);
        if (t->kind == K_SKIMMER)
            shoot_bullet(e, bd, id, t->tank_ref, t->player, t->x, t->y, t->angle + D_PI, bd->size * sf, bwidth, t->sub_accel);
        t->sub_pos = rt * bd->delay;
    }
    t->sub_pos += 1.0f;
}

/* Necromancer: a square killed by the tank or its squares joins it as a drone. */
static void necro_claim(Env *e, Player *p, Ent *tank, Ent *sq) {
    const TankDef *d = tdef(p->tank);
    int cand[MAX_BARRELS], n = 0;
    int max = 11 + p->stats[ST_RELOAD];
    for (int b = 0; b < d->n_barrels && b < MAX_BARRELS; b++)
        if (bdef(p->tank, b)->btype == BT_NECRO && p->drone_count[b] < max) cand[n++] = b;
    if (!n) return;
    int b = cand[(int)(rng_f(&e->rng) * n)];
    const BarrelDef *bd = bdef(p->tank, b);
    sq->death_frame = 0; /* the square itself is removed on its next tick */
    int id = ent_alloc(e);
    if (id < 0) return;
    Ent *t = &e->ents[id];
    int bdmg = p->stats[ST_BDMG], bpen = p->stats[ST_BPEN];
    t->kind = K_NECRO;
    t->player = tank->player;
    t->barrel = (int16_t)b;
    t->tank_ref = ent_ref(e->ents, (int)(tank - e->ents));
    t->team = tank->team;
    t->owner = t->tank_ref;
    t->sides = sq->sides;
    t->flags = F_ONLY_SAME_OWNER;
    t->size = sq->size;
    t->absorb = bd->b_absorb;
    t->push = 4.0f;
    t->base_accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * bd->b_speed;
    (void)rng_f(&e->rng); /* the start speed is drawn, then dropped */
    t->base_speed = 0;
    t->health = t->max_health = (1.5f * bpen + 2.0f) * bd->b_health * (sq->dmg / 2.0f);
    t->dmg = (7.0f + bdmg * 3.0f) * bd->b_damage * (sq->dmg / 2.0f);
    t->min_mult = 1.0f;
    t->max_mult = 4.0f;
    t->death_accel = 1.0f;
    t->life = INT32_MAX;
    t->spawn_tick = e->tick;
    t->move_angle = t->angle = sq->angle;
    t->x = sq->x;
    t->y = sq->y;
    t->use_pos_angle = 1;
    t->can_control = bd->can_control;
    t->rest_cycle = 1;
    t->score_reward = sq->score_reward;
    /* the reference builds two AIs for a claimed square and uses the second */
    e->ai_hash_counter++;
    t->ai_hash = (int16_t)(e->ai_hash_counter++ % 16384);
    p->drone_count[b]++;
}

static void barrels_tick(Env *e, int tank_id) {
    Ent *tk = &e->ents[tank_id];
    Player *p = &e->players[tk->player];
    const TankDef *d = tdef(p->tank);
    for (int b = 0; b < d->n_barrels && b < MAX_BARRELS; b++) {
        const BarrelDef *bd = bdef(p->tank, b);
        float rt = p->reload_time * bd->reload;
        int always = bd->force_fire || bd->btype == BT_DRONE || bd->btype == BT_MINION;
        float *pos = &p->shoot_pos[b];
        if (*pos >= rt) {
            if (!p->fire && !always) { *pos = rt; continue; }
            if (bd->drone_count >= 0 && p->drone_count[b] >= bd->drone_count) { *pos = rt; continue; }
        }
        if (*pos >= rt * (1.0f + bd->delay)) {
            barrel_shoot(e, tank_id, b);
            tk = &e->ents[tank_id];
            *pos = rt * bd->delay;
        }
        *pos += 1.0f;
    }
}

/* Ring turrets (Auto 3/5) only look at their own half of the plane. */
static inline int turret_sees(float mount_ang, float wx, float wy, float tx, float ty) {
    float da = norm_angle(atan2f(ty - wy, tx - wx) - mount_ang);
    return da < D_PI / 2 || da > D_PI2 - D_PI / 2;
}

static inline void turret_world_pos(const Env *e, const Ent *tk, const TankDef *d, int pi, int i, float *wx, float *wy,
                                    float *mount) {
    *wx = tk->x;
    *wy = tk->y;
    *mount = 0;
    if (d->auto_ring) {
        *mount = D_PI2 * ((float)i / d->n_auto) + e->turret_rot[pi];
        *wx += cosf(*mount) * tk->size * TURRET_RING_OFFSET;
        *wy += sinf(*mount) * tk->size * TURRET_RING_OFFSET;
    }
}

/* Auto turrets: aim (own AI, or the player's mouse on Auto 3/5 while a button
 * is held), then run the turret barrel's shoot cycle. */
static void turrets_tick(Env *e, int tank_id) {
    Ent *tk = &e->ents[tank_id];
    int pi = tk->player;
    Player *p = &e->players[pi];
    const TankDef *d = tdef(p->tank);
    const BarrelDef *bd = turret_def(d);
    if (d->auto_ring) {
        e->turret_rot[pi] += 0.01f;
        if (e->turret_rot[pi] > D_PI2) e->turret_rot[pi] -= D_PI2;
    }
    float rt = p->reload_time * bd->reload;
    float accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * bd->b_speed;
    for (int i = 0; i < d->n_auto && i < MAX_TURRETS; i++) {
        AutoTurret *a = &e->turrets[pi][i];
        float wx, wy, mount;
        turret_world_pos(e, tk, d, pi, i, &wx, &wy, &mount);
        if (d->auto_ring && !a->has_target) a->angle = mount;
        if (a->has_target) a->passive = rng_f(&e->rng) < 0.5f ? 0.01f : -0.01f;
        a->aim_accel = a->accel;
        a->accel = accel;
        if (rt != a->reload) {
            a->pos *= rt / a->reload;
            a->reload = rt;
        }
        int use_ai = !(d->auto_ring && (p->repel || p->fire));
        if (!use_ai) {
            float flip = p->repel ? -1.0f : 1.0f;
            float dx = (p->mx - wx) * flip, dy = (p->my - wy) * flip;
            if (!turret_sees(mount, wx, wy, wx + dx, wy + dy)) use_ai = 1;
            else {
                a->fire = 1;
                a->angle = atan2f(dy, dx);
            }
        }
        if (use_ai) {
            if (!a->has_target) a->angle += a->passive;
            else a->angle = atan2f(a->my - wy, a->mx - wx);
        }
        /* the turret barrel's shoot cycle */
        if (a->pos >= rt && !a->fire) { a->pos = rt; continue; }
        if (a->pos >= rt * (1.0f + bd->delay)) {
            shoot_bullet(e, bd, tank_id, ent_ref(e->ents, tank_id), pi, wx, wy, a->angle, bd->size * p->scale,
                         bd->width * p->scale, accel);
            a->pos = rt * bd->delay;
        }
        a->pos += 1.0f;
    }
}

/* ------------------------------------------------------------------ */
/* Collisions                                                          */
/* ------------------------------------------------------------------ */

static inline int collides(const Ent *a, const Ent *b) {
    if (a->sides == 0 || b->sides == 0) return 0;
    if (a->death_frame >= 0 || b->death_frame >= 0) return 0;
    if (a->team == b->team) {
        if ((a->flags | b->flags) & F_NO_OWN_TEAM) return 0;
        if (a->owner != b->owner && ((a->flags | b->flags) & F_ONLY_SAME_OWNER)) return 0;
    }
    float dx = a->x - b->x, dy = a->y - b->y, r = a->size + b->size;
    return dx * dx + dy * dy <= r * r;
}

static void knockback(Env *e, Ent *self, const Ent *other) {
    float kb = self->absorb * other->push;
    float dy = self->y - other->y, dx = self->x - other->x;
    float ang = (dx == 0 && dy == 0) ? rng_f(&e->rng) * D_PI2 : atan2f(dy, dx);
    add_vel(self, ang, kb);
}

static void on_kill(Env *e, Ent *victim, Ent *source);

static void receive_damage(Env *e, Ent *self, Ent *src, float amount) {
    if (self->health <= 0.0001f) { self->health = 0; return; }
    if (self->kind == K_TANK && amount > 0 && self->dmg_red != 0) {
        const TankDef *d = tdef(e->players[self->player].tank);
        if (d->invisible && e->tick != self->last_dmg_tick && self->opacity < 1) self->opacity += 0.2f;
        if (self->opacity > 1) self->opacity = 1;
    }
    self->last_dmg_tick = e->tick;
    self->health -= amount;
    if (self->kind == K_TANK) e->players[self->player].dmg_taken += amount;
    if (self->health <= 0.0001f) {
        self->health = 0;
        on_kill(e, self, src);
    }
}

static void damage_pair(Env *e, Ent *a, Ent *b) {
    if (a->team && a->team == b->team) return;
    if (a->health <= 0 || b->health <= 0) return;
    if (a->dmg_red == 0 && b->dmg_red == 0) return;
    if ((a->dmg == 0 && a->push == 0) || (b->dmg == 0 && b->push == 0)) return;
    float common = fmaxf(b->min_mult, a->min_mult) * fminf(b->max_mult, a->max_mult);
    float d1 = (a->dmg * common) * b->dmg_red; /* a -> b */
    float d2 = (b->dmg * common) * a->dmg_red; /* b -> a */
    float ratio = fmaxf(1.0f - a->health / d2, 1.0f - b->health / d1);
    float a2b = d1 * fminf(1.0f, 1.0f - ratio);
    float b2a = d2 * fminf(1.0f, 1.0f - ratio);
    /* damage dealt to tanks, credited to the owning player (for shaping/logs) */
    if (b->kind == K_TANK && a->player >= 0 && a->team != b->team) {
        e->players[a->player].dmg_dealt += a2b;
        e->players[a->player].last_pvp_tick = e->players[b->player].last_pvp_tick = e->tick;
    }
    if (a->kind == K_TANK && b->player >= 0 && a->team != b->team) {
        e->players[b->player].dmg_dealt += b2a;
        e->players[b->player].last_pvp_tick = e->players[a->player].last_pvp_tick = e->tick;
    }
    receive_damage(e, a, b, b2a);
    receive_damage(e, b, a, a2b);
}

static void handle_pair(Env *e, int ia, int ib) {
    Ent *a = &e->ents[ia], *b = &e->ents[ib];
    if (!collides(a, b)) return;
    knockback(e, a, b);
    knockback(e, b, a);
    damage_pair(e, a, b);
}

static void collide_all(Env *e) {
    Grid *g = &e->grid;
    for (int c = 0; c < g->nx * g->ny; c++) {
        int s = g->start[c], n = g->start[c + 1];
        if (n - s < 2) continue;
        int cx = c % g->nx, cy = c / g->nx;
        for (int i = s; i < n - 1; i++) {
            int ia = g->items[i];
            Ent *a = &e->ents[ia];
            if (a->kind == K_NONE) continue;
            for (int j = i + 1; j < n; j++) {
                int ib = g->items[j];
                Ent *b = &e->ents[ib];
                if (b->kind == K_NONE) continue;
                /* process each pair only in the first cell their boxes share */
                float mx = fmaxf(a->x - a->size, b->x - b->size);
                float my = fmaxf(a->y - a->size, b->y - b->size);
                int ox = gclamp((int)((mx - g->ox) * g->inv), g->nx);
                int oy = gclamp((int)((my - g->oy) * g->inv), g->ny);
                if (ox != cx || oy != cy) continue;
                if (ia < ib) handle_pair(e, ia, ib); else handle_pair(e, ib, ia);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Kills and deaths                                                    */
/* ------------------------------------------------------------------ */

static void on_kill(Env *e, Ent *victim, Ent *source) {
    /* the killer is the source's owning tank if it still exists */
    Ent *killer = source;
    if (source->tank_ref >= 0) {
        Ent *tk = ref_get(e, source->tank_ref);
        if (tk) killer = tk; else killer = NULL;
    }
    if (killer && killer->kind == K_TANK && killer != victim) {
        Player *kp = &e->players[killer->player];
        if (kp->ent >= 0 && &e->ents[kp->ent] == killer) {
            float bounty = victim->score_reward;
            if (victim->kind == K_TANK) {   /* a random start level's free score is not part of the bounty */
                bounty -= e->players[victim->player].free_score;
                if (bounty < 0) bounty = 0;
            }
            player_add_score(e, kp, bounty);
            if (victim->kind == K_TANK) {
                kp->kills++;
                kp->kills_total++;
                e->kill_matrix[killer->player][victim->player]++;
                kp->gain_kills += bounty;
                if ((e->kill_agents_only && !e->players[victim->player].is_agent) ||
                    (e->kill_agents_only == 2 && e->group[victim->player] != 1)) { /* no kill reward */ }
                else if (e->cfg.log_reward) kp->r_acc += fminf(e->cfg.w_kill, death_cost(e, kp));
                else kp->r_acc += e->cfg.w_kill;
            }
            if (victim->kind == K_SHAPE && victim->shape == SH_SQUARE && tdef(kp->tank)->claim_squares)
                necro_claim(e, kp, killer, victim);
        }
    }
    if (victim->kind == K_TANK) {
        Player *vp = &e->players[victim->player];
        vp->died = 1;
        vp->deaths_total++;
        vp->death_cause = source->kind == K_TANK ? CAUSE_TANK : (source->kind == K_SHAPE ? CAUSE_SHAPE : CAUSE_PROJECTILE);
        vp->r_acc -= e->cfg.log_reward ? death_cost(e, vp) : e->cfg.w_death;
    }
}

static void log_life_end(Env *e, Player *p);

/* finishing the death animation */
static void ent_delete(Env *e, int id) {
    Ent *t = &e->ents[id];
    if (t->kind == K_TANK) {
        Player *p = &e->players[t->player];
        if (p->ent == id) {
            if (!p->is_agent) log_life_end(e, p);
            p->respawn_level = respawn_level_for(p->level);
            p->ent = -1;
            /* agents are respawned by diep_step at the decision boundary */
            p->respawn_at = p->is_agent ? INT32_MAX : e->tick + 1;
        }
        kill_projectiles_of(e, ent_ref(e->ents, id), 1);
    } else if (IS_DRONE(t->kind) && t->barrel >= 0) {
        Ent *tk = ref_get(e, t->tank_ref);
        if (tk) {
            Player *p = &e->players[tk->player];
            if (p->ent >= 0 && &e->ents[p->ent] == tk && t->barrel < MAX_BARRELS && p->drone_count[t->barrel] > 0)
                p->drone_count[t->barrel]--;
        }
    }
    ent_free(e, id);
}

/* returns 1 if the entity was deleted */
static int death_anim_tick(Env *e, int id) {
    Ent *t = &e->ents[id];
    if (t->death_frame < 0) return 0;
    if (t->death_frame == 0) {
        ent_delete(e, id);
        return 1;
    }
    t->vx *= t->death_accel;
    t->vy *= t->death_accel;
    t->size *= 1.1f;
    t->death_frame--;
    return 0;
}

static inline void keep_in_arena(Env *e, Ent *t) {
    if (t->flags & F_ESCAPE_ARENA) return;
    float lim = e->half + ARENA_PADDING;
    if (t->x < -lim) t->x = -lim; else if (t->x > lim) t->x = lim;
    if (t->y < -lim) t->y = -lim; else if (t->y > lim) t->y = lim;
}

/* ------------------------------------------------------------------ */
/* Per-entity physics and behaviour                                    */
/* ------------------------------------------------------------------ */

static void apply_physics(Env *e, Ent *t) {
    if (t->vx * t->vx + t->vy * t->vy < 0.0001f) t->vx = t->vy = 0;
    t->x += t->vx;
    t->y += t->vy;
    t->vx *= 0.9f;
    t->vy *= 0.9f;
    if (t->health <= 0) {
        if (t->death_frame < 0) t->death_frame = 5;
        return;
    }
    if (t->health < t->max_health) {
        t->health += t->regen;
        if (e->tick - t->last_dmg_tick >= REGEN_BOOST_TICKS) t->health += t->max_health / 250.0f;
    }
    if (t->health > t->max_health) t->health = t->max_health;
}

static void tank_tick(Env *e, int id) {
    Ent *t = &e->ents[id];
    Player *p = &e->players[t->player];
    t->angle = atan2f(p->my - t->y, p->mx - t->x);
    if (death_anim_tick(e, id)) return;
    t = &e->ents[id];
    if (t->death_frame < 0) barrels_tick(e, id);
    t = &e->ents[id];
    if (t->death_frame < 0 && p->ent == id && tdef(p->tank)->n_auto) turrets_tick(e, id);
    keep_in_arena(e, t);
    if (t->death_frame >= 0) return;

    const TankDef *d = tdef(p->tank);
    p->zoomed = d->zoom && p->repel;
    if (d->invisible) {
        if (p->fire) t->opacity += d->vis_shoot;
        if (p->mvx != 0 || p->mvy != 0) t->opacity += d->vis_move;
        t->opacity -= d->invis_rate;
        if (t->opacity < 0) t->opacity = 0;
        if (t->opacity > 1) t->opacity = 1;
    }
    if (t->flashing && (e->tick >= p->spawn_tick + SPAWN_PROTECT_TICKS || p->fire || p->mvx != 0 || p->mvy != 0)) {
        t->flashing = 0;
        t->dmg_red = 1.0f;
    }
    t->vx += p->mvx * p->move_speed;
    t->vy += p->mvy * p->move_speed;
}

static void bullet_tick_common(Env *e, int id) {
    if (death_anim_tick(e, id)) return;
    Ent *t = &e->ents[id];
    if (HAS_SUB_BARRELS(t->kind) && t->death_frame < 0) sub_barrels_tick(e, id);
    keep_in_arena(e, t);
    if (e->tick == t->spawn_tick + 1) add_vel(t, t->move_angle, t->base_speed);
    else add_vel(t, t->use_pos_angle ? t->angle : t->move_angle, t->base_accel * 0.1f);
    if (e->tick - t->spawn_tick >= t->life) ent_destroy(e, t);
}

/* A rocket fires backwards once it has flown for one reload; a skimmer spins
 * and fires from the start. Their barrels reload at the shooter's rate. */
static void rocket_tick(Env *e, int id) {
    Ent *t = &e->ents[id];
    Ent *tk = ref_get(e, t->tank_ref);
    if (tk) t->sub_reload = e->players[tk->player].reload_time;
    if (t->kind == K_SKIMMER) t->angle += t->spin;
    bullet_tick_common(e, id);
    if (t->kind == K_ROCKET && t->death_frame < 0 && (float)(e->tick - t->spawn_tick) >= t->sub_reload) t->sub_fire = 1;
}

static void trap_tick(Env *e, int id) {
    bullet_tick_common(e, id);
    Ent *t = &e->ents[id];
    if (t->kind == K_NONE) return;
    if (e->tick - t->spawn_tick == t->coll_end) {
        t->flags &= ~F_ONLY_SAME_OWNER;
        t->flags |= F_NO_OWN_TEAM;
    }
}

static void drone_tick(Env *e, int id) {
    Ent *t = &e->ents[id];
    Ent *tk = ref_get(e, t->tank_ref);
    if (!tk || (t->barrel < 0 && t->kind == K_DRONE)) {
        /* owner or barrel gone. Swarms, claimed squares and minions whose barrel
         * went with a tank change keep steering while they fade, as in the reference. */
        ent_destroy(e, t);
        bullet_tick_common(e, id);
        return;
    }
    Player *p = &e->players[tk->player];
    int minion = t->kind == K_MINION;
    if (minion) t->sub_reload = p->reload_time;
    int using_ai = !t->can_control || (!p->fire && !p->repel);
    if (using_ai && !t->ai_has_target) {
        float dx = t->x - tk->x, dy = t->y - tk->y;
        float base = t->base_accel;
        float unit = (dx * dx + dy * dy) / (400.0f * 400.0f);
        if (unit <= 1 && t->rest_cycle) {
            t->base_accel /= 6;
            t->angle += 0.01f + 0.012f * unit;
        } else {
            float off = atan2f(dy, dx) + D_PI / 2;
            float tx = tk->x + cosf(off) * tk->size * 1.2f - t->x;
            float ty = tk->y + sinf(off) * tk->size * 1.2f - t->y;
            t->angle = atan2f(ty, tx);
            if (unit < 0.5f) t->base_accel /= 3;
            t->rest_cycle = (tx * tx + ty * ty) <= 4 * (tk->size * tk->size);
        }
        if (minion) t->move_angle = t->angle;
        bullet_tick_common(e, id);
        t = &e->ents[id];
        if (t->kind != K_NONE) t->base_accel = base;
        return;
    }
    float mx = using_ai ? t->ai_mx : p->mx, my = using_ai ? t->ai_my : p->my;
    t->angle = atan2f(my - t->y, mx - t->x);
    t->rest_cycle = 0;
    if (t->can_control && !using_ai && p->repel) t->angle += D_PI;
    if (minion) {
        /* a minion shoots at its aim point and keeps a distance from it */
        float dx = mx - t->x, dy = my - t->y, d2 = dx * dx + dy * dy;
        t->sub_fire = 1;
        t->move_angle = t->angle + (d2 < 640000.0f / 7.0f ? D_PI : d2 < 640000.0f ? D_PI / 2 : 0.0f);
    }
    bullet_tick_common(e, id);
}

static void shape_tick(Env *e, int id) {
    Ent *t = &e->ents[id];
    int crasher = t->shape == SH_CRASHER_S || t->shape == SH_CRASHER_L;
    int idle = !crasher || !t->ai_has_target;
    if (crasher && !idle) {
        t->angle = atan2f(t->ai_my - t->y, t->ai_mx - t->x);
        t->vx += t->ai_mvx * t->crash_speed;
        t->vy += t->ai_mvy * t->crash_speed;
    }
    if (crasher) t->ai_mvx = t->ai_mvy = 0;
    if (idle) {
        float x = t->x, y = t->y, r = e->half;
        if (t->turning == 0) {
            float tt = 1e9f;
            if (x > r - 400 || x < -r + 400 || y < -r + 400 || y > r - 400) tt = D_PI + atan2f(y, x);
            else if (x > r - 500) tt = (t->orbit_rate > 0 ? 1.0f : -1.0f) * D_PI / 2;
            else if (x < -r + 500) tt = -(t->orbit_rate > 0 ? 1.0f : -1.0f) * D_PI / 2;
            else if (y < -r + 500) tt = t->orbit_rate > 0 ? 0 : D_PI;
            else if (y > r - 500) tt = t->orbit_rate > 0 ? D_PI : 0;
            if (tt < 1e8f && norm_angle(t->orbit_angle - tt) >= 0.20f) {
                t->turn_target = tt;
                t->turning = 300;
            }
        }
        t->angle += t->rot_rate;
        t->orbit_angle += t->orbit_rate + (t->turning == 300 ? t->orbit_rate * 10 : 0);
        if (t->turning == 300 && fmodf(fmodf(t->orbit_angle - t->turn_target, D_PI2) + D_PI2, D_PI2) < 0.20f) t->turning--;
        else if (t->turning != 300 && t->turning != 0) t->turning--;
        add_vel(t, t->orbit_angle, t->shape_vel * 0.1f);
    }
    if (death_anim_tick(e, id)) return;
    keep_in_arena(e, &e->ents[id]);
}

/* ------------------------------------------------------------------ */
/* AI for drones, crashers and auto turrets                             */
/* ------------------------------------------------------------------ */

static int ai_valid_target(const Ent *self, const Ent *c) {
    if (c->kind == K_NONE || c->sides == 0) return 0;
    if (c->kind != K_TANK && c->kind != K_SHAPE) return 0; /* projectiles are never targets */
    if (c->team == self->team) return 0;
    return 1;
}

/* cell index in the reference's collision grid (256 units, origin at the arena's corner) */
static inline int ref_cell(float v) { return (int)floorf(truncf(v) / 256.0f); }

/* Auto turret AI: every turret keeps the nearest enemy tank or shape within
 * view of its tank (ring turrets: inside their half plane) and leads it. */
static void turrets_ai_tick(Env *e) {
    for (int pi = 0; pi < e->n_players; pi++) {
        Player *p = &e->players[pi];
        const TankDef *d = tdef(p->tank);
        if (p->ent < 0 || !d->n_auto) continue;
        Ent *tk = &e->ents[p->ent];
        int n = d->n_auto < MAX_TURRETS ? d->n_auto : MAX_TURRETS;
        float wx[MAX_TURRETS], wy[MAX_TURRETS], mount[MAX_TURRETS], best[MAX_TURRETS];
        int best_id[MAX_TURRETS], search[MAX_TURRETS], any = 0;
        Ent *found[MAX_TURRETS];
        for (int i = 0; i < n; i++) {
            AutoTurret *a = &e->turrets[pi][i];
            turret_world_pos(e, tk, d, pi, i, &wx[i], &wy[i], &mount[i]);
            Ent *cur = ref_get(e, a->target);
            found[i] = NULL;
            search[i] = 0;
            if ((e->tick + a->ai_hash) % 2 != 1) { found[i] = cur; continue; }
            if (cur && cur->team != tk->team && cur->sides != 0) {
                float dx = cur->x - tk->x, dy = cur->y - tk->y;
                if ((!d->auto_ring || turret_sees(mount[i], wx[i], wy[i], cur->x, cur->y)) &&
                    dx * dx + dy * dy < TURRET_VIEW * TURRET_VIEW * 2)
                    found[i] = cur;
            }
            if (!found[i]) { search[i] = 1; any = 1; best[i] = TURRET_VIEW * TURRET_VIEW; best_id[i] = -1; }
        }
        if (any) {
            GRID_QUERY(e, tk->x, tk->y, TURRET_VIEW, TURRET_VIEW, cid, {
                Ent *c = &e->ents[cid];
                if (ai_valid_target(tk, c)) {
                    float dx = c->x - tk->x, dy = c->y - tk->y, d2 = dx * dx + dy * dy;
                    for (int i = 0; i < n; i++) {
                        if (!search[i] || d2 >= best[i]) continue;
                        if (d->auto_ring && !turret_sees(mount[i], wx[i], wy[i], c->x, c->y)) continue;
                        best[i] = d2;
                        best_id[i] = cid;
                    }
                }
            });
        }
        for (int i = 0; i < n; i++) {
            AutoTurret *a = &e->turrets[pi][i];
            float speed = a->aim_accel * 1.6f;
            if (search[i]) {
                if (best_id[i] >= 0) found[i] = &e->ents[best_id[i]];
                a->target = found[i] ? ent_ref(e->ents, best_id[i]) : -1;
            } else if ((e->tick + a->ai_hash) % 2 == 1) {
                a->target = found[i] ? ent_ref(e->ents, (int)(found[i] - e->ents)) : -1;
            }
            Ent *c = found[i];
            if (!c) { a->has_target = 0; a->fire = 0; continue; }
            a->has_target = 1;
            a->fire = 1;
            /* aim ahead of the target by its sideways speed */
            float dx = c->x - wx[i], dy = c->y - wy[i], dist = sqrtf(dx * dx + dy * dy);
            if (dist == 0) dist = 1;
            float ux = dy / dist, uy = -dx / dist;
            float perp = ux * c->vx + uy * c->vy;
            if (perp > speed * 0.9f) perp = speed * 0.9f;
            if (perp < speed * -0.9f) perp = speed * -0.9f;
            float off = (perp / sqrtf(speed * speed - perp * perp) * dist) / 2;
            a->mx = c->x + off * ux;
            a->my = c->y + off * uy;
        }
    }
}

static void ai_tick(Env *e) {
    for (int i = e->last_id; i >= 0; i--) {
        Ent *t = &e->ents[i];
        int crasher = t->kind == K_SHAPE && (t->shape == SH_CRASHER_S || t->shape == SH_CRASHER_L);
        if (!(IS_DRONE(t->kind) || crasher)) continue;
        float range = crasher || t->kind == K_SWARM ? 2000.0f : 900.0f;
        /* a claimed square has no leash to its tank; it looks around itself, but
         * only among what the reference's 256-unit grid returns around the tank */
        int necro = t->kind == K_NECRO;
        int interval = crasher ? TPS : 2;
        float rx, ry; /* search centre */
        Ent *tk = NULL;
        if (crasher) { rx = t->x; ry = t->y; }
        else {
            tk = ref_get(e, t->tank_ref);
            if (!tk) continue;
            rx = tk->x; ry = tk->y;
        }
        Ent *cur = ref_get(e, t->target);
        Ent *found = NULL;
        if ((e->tick + t->ai_hash) % interval != 1) {
            found = cur;
        } else {
            if (cur && ai_valid_target(t, cur)) {
                float dx = cur->x - t->x, dy = cur->y - t->y;
                int ok = dx * dx + dy * dy < range * range * 2;
                if (!crasher && !necro) {
                    float fx = cur->x - tk->x, fy = cur->y - tk->y;
                    ok = ok && fx * fx + fy * fy <= range * range;
                }
                if (ok) found = cur;
            }
            /* when one drone finds nothing in reach of its tank, the tank's other drones of that kind won't either */
            if (!found && !(tk && tk->ai_none_tick == e->tick && tk->ai_none_kind == t->kind)) {
                float best = range * range;
                int best_id = -1, any = 0;
                float qr = necro ? range + 320.0f : range;
                int cx0 = 0, cx1 = 0, cy0 = 0, cy1 = 0;
                if (necro) {
                    cx0 = ref_cell(rx - range + e->half); cx1 = ref_cell(rx + range + e->half);
                    cy0 = ref_cell(ry - range + e->half); cy1 = ref_cell(ry + range + e->half);
                }
                GRID_QUERY(e, rx, ry, qr, qr, cid, {
                    Ent *c = &e->ents[cid];
                    if (ai_valid_target(t, c)) {
                        int ok = 1;
                        if (necro) {
                            ok = ref_cell(c->x - c->size + e->half) <= cx1 && ref_cell(c->x + c->size + e->half) >= cx0 &&
                                 ref_cell(c->y - c->size + e->half) <= cy1 && ref_cell(c->y + c->size + e->half) >= cy0;
                        } else if (!crasher) {
                            float fx = c->x - tk->x, fy = c->y - tk->y;
                            ok = fx * fx + fy * fy <= range * range;
                        } else {
                            ok = c->kind == K_TANK;
                        }
                        if (ok) {
                            float dx = c->x - t->x, dy = c->y - t->y;
                            float d2 = dx * dx + dy * dy;
                            any = 1;
                            if (d2 < best) { best = d2; best_id = cid; }
                        }
                    }
                });
                if (best_id >= 0) found = &e->ents[best_id];
                if (tk && !any) { tk->ai_none_tick = e->tick; tk->ai_none_kind = t->kind; }
            }
            t->target = found ? ent_ref(e->ents, (int)(found - e->ents)) : -1;
        }
        if (t->kind == K_MINION) t->sub_fire = found != NULL;
        if (!found) {
            t->ai_has_target = 0;
        } else {
            t->ai_has_target = 1;
            t->ai_mx = found->x;
            t->ai_my = found->y;
            if (crasher) {
                float dx = found->x - t->x, dy = found->y - t->y, d = sqrtf(dx * dx + dy * dy);
                if (d > 0) { t->ai_mvx = dx / d; t->ai_mvy = dy / d; }
            }
        }
    }
    turrets_ai_tick(e);
}

/* ------------------------------------------------------------------ */
/* Arena step and full tick                                            */
/* ------------------------------------------------------------------ */

static void arena_tick(Env *e) {
    for (int i = e->cfg.n_shapes; i-- > 0;) {
        if (!ref_get(e, e->shape_refs[i])) {
            int id = spawn_shape(e);
            e->shape_refs[i] = id >= 0 ? ent_ref(e->ents, id) : -1;
        }
    }
    for (int pi = 0; pi < e->n_players; pi++) {
        Player *p = &e->players[pi];
        if (!p->active || p->ent >= 0 || e->tick < p->respawn_at) continue;
        float x, y;
        find_player_spawn(e, &x, &y);
        spawn_player(e, pi, x, y);
    }
}

static void diep_tick(Env *e) {
    e->tick++;
    grid_build(e);
    collide_all(e);
    arena_tick(e);
    for (int i = 0; i <= e->last_id; i++) {
        Ent *t = &e->ents[i];
        if (t->kind == K_NONE) continue;
        apply_physics(e, t);
        switch (t->kind) {
        case K_TANK: tank_tick(e, i); break;
        case K_BULLET: bullet_tick_common(e, i); break;
        case K_TRAP: trap_tick(e, i); break;
        case K_DRONE: case K_SWARM: case K_NECRO: case K_MINION: drone_tick(e, i); break;
        case K_ROCKET: case K_SKIMMER: rocket_tick(e, i); break;
        case K_SHAPE: shape_tick(e, i); break;
        }
    }
    ai_tick(e);
    for (int pi = 0; pi < e->n_players; pi++) {
        Player *p = &e->players[pi];
        if (p->ent < 0) continue;
        p->life_ticks++;
        Ent *t = &e->ents[p->ent];
        p->fire_ticks += p->fire != 0;
        p->move_ticks += p->mvx != 0 || p->mvy != 0;
        {   /* is another tank on this player's screen? is one close while neither has hurt the other for a long time? */
            float hw = VIEW_HALF_W / p->fov, hh = VIEW_HALF_H / p->fov;
            int near = 0, close = 0;
            for (int qi = 0; qi < e->n_players; qi++) {
                const Player *q = &e->players[qi];
                if (qi == pi || q->ent < 0) continue;
                const Ent *u = &e->ents[q->ent];
                float dx = u->x - t->x, dy = u->y - t->y;
                if (fabsf(dx) - u->size <= hw && fabsf(dy) - u->size <= hh) near = 1;
                if (dx * dx + dy * dy <= PEACE_DIST * PEACE_DIST && !u->flashing) close = 1;
            }
            p->near_ticks += near;
            p->peace_ticks += close && !t->flashing && e->tick - p->last_pvp_tick > PEACE_TICKS;
        }
        p->cam_x = t->x;
        p->cam_y = t->y;
        if (p->zoomed) {
            float a = atan2f(p->my - t->y, p->mx - t->x);
            p->cam_x += cosf(a) * 1500;
            p->cam_y += sinf(a) * 1500;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */

static void diep_free(Env *e) {
    free(e->ents);
    free(e->shape_refs);
    free(e->grid.start);
    free(e->grid.fill);
    free(e->grid.items);
    free(e->grid.stamp);
    memset(e, 0, sizeof *e);
}

static void diep_reset(Env *e, uint64_t seed);

static int diep_init(Env *e, const DiepConfig *cfg, uint64_t seed) {
    init_level_table();
    memset(e, 0, sizeof *e);
    e->cfg = *cfg;
    if (e->cfg.n_agents + e->cfg.n_bots > MAX_PLAYERS) return -1;
    if (e->cfg.frameskip < 1) e->cfg.frameskip = 1;
    e->cap = cfg->max_entities;
    e->ents = calloc(e->cap, sizeof(Ent));
    e->shape_refs = malloc(sizeof(int) * (cfg->n_shapes > 0 ? cfg->n_shapes : 1));
    e->half = cfg->arena_size / 2;
    grid_init(e);
    diep_reset(e, seed);
    return 0;
}

static void diep_reset(Env *e, uint64_t seed) {
    rng_seed(&e->rng, seed);
    e->rng.parity = e->cfg.parity_mode;
    memset(e->ents, 0, sizeof(Ent) * e->cap);
    e->last_id = -1;
    e->free_hint = 0;
    e->tick = 0;
    e->ai_hash_counter = 0;
    memset(e->turrets, 0, sizeof e->turrets);
    memset(e->turret_rot, 0, sizeof e->turret_rot);
    for (int i = 0; i < e->cfg.n_shapes; i++) e->shape_refs[i] = -1;
    e->base_level = 1;
    if (e->cfg.rand_level_frac > 0 && e->cfg.rand_level_spread > 0) {
        int lo = e->cfg.rand_level_min, hi = e->cfg.rand_level_max;
        if (hi < lo) hi = lo;
        e->base_level = lo + (int)(rng_f(&e->rng) * (hi - lo + 1));
    }
    memset(e->players, 0, sizeof e->players);
    memset(e->kill_matrix, 0, sizeof e->kill_matrix);
    e->n_players = e->cfg.n_agents + e->cfg.n_bots;
    for (int pi = 0; pi < e->n_players; pi++) {
        Player *p = &e->players[pi];
        p->active = 1;
        p->is_agent = pi < e->cfg.n_agents;
        p->ent = -1;
        p->respawn_at = 0;
        p->respawn_level = 1;
        int k = e->cfg.bot_kind;
        if (k == BOT_MIXED) k = (pi % 3 == 0) ? BOT_HUNTER : BOT_FARMER;
        p->bot_kind = k;
        p->bot_target = -1;
    }
}

/* ------------------------------------------------------------------ */
/* Scripted bots                                                       */
/* ------------------------------------------------------------------ */

static const int BOT_STAT_ORDER[] = {ST_RELOAD, ST_BDMG, ST_BPEN, ST_BSPD, ST_RELOAD, ST_BDMG, ST_BPEN,
                                     ST_MOVE, ST_HP, ST_REGEN, ST_BSPD, ST_BODY};

static float bullet_speed_est(Player *p) {
    const TankDef *d = tdef(p->tank);
    const BarrelDef *bd = d->n_barrels == 0 && d->n_auto ? turret_def(d) : bdef(p->tank, 0);
    float accel = (20.0f + p->stats[ST_BSPD] * 3.0f) * bd->b_speed;
    return accel + 15.0f; /* rough mean speed over the flight */
}

static void bot_act(Env *e, int pi) {
    Player *p = &e->players[pi];
    if (p->ent < 0) return;
    Ent *t = &e->ents[p->ent];
    /* stats and upgrades */
    const TankDef *d = tdef(p->tank);
    if (e->cfg.scripted_builds) {
        build_apply(e, p);
        d = tdef(p->tank);
    } else {
    for (int k = 0; k < 12 && p->stats_avail > 0; k++) {
        int s = BOT_STAT_ORDER[(p->level + k) % 12];
        if (player_upgrade_stat(e, p, s)) break;
    }
    if (d->n_upgrades > 0) {
        int idx = (int)(rng_u32(&e->rng) % (uint32_t)d->n_upgrades);
        if (tdef(d->upgrades[idx])->level_req <= p->level) player_upgrade_tank(e, p, idx);
    }
    }
    if (p->bot_kind == BOT_IDLE) { p->mvx = p->mvy = 0; p->fire = 0; return; }
    if (p->bot_kind == BOT_RANDOM) {
        if (--p->bot_timer <= 0) {
            float a = rng_f(&e->rng) * D_PI2;
            p->mvx = cosf(a); p->mvy = sinf(a);
            p->bot_timer = 10 + (int)(rng_f(&e->rng) * 40);
            p->fire = rng_f(&e->rng) < 0.5f;
            float b = rng_f(&e->rng) * D_PI2;
            p->mx = t->x + cosf(b) * 300; p->my = t->y + sinf(b) * 300;
        }
        return;
    }
    /* view rectangle like a player's screen */
    float hw = VIEW_HALF_W / p->fov, hh = VIEW_HALF_H / p->fov;
    int best = -1; float best_score = -1e30f;
    int threat = -1; float threat_d = 1e30f;
    GRID_QUERY(e, t->x, t->y, hw + VIEW_MARGIN, hh + VIEW_MARGIN, i, {
        Ent *c = &e->ents[i];
        if (c->death_frame >= 0 || c->team == t->team) continue;
        float dx = c->x - t->x, dy = c->y - t->y;
        if (fabsf(dx) > hw || fabsf(dy) > hh) continue;
        if (c->kind == K_TANK && c->opacity <= 0) continue;
        float dist = sqrtf(dx * dx + dy * dy);
        if (c->kind == K_TANK) {
            if (dist < threat_d) { threat_d = dist; threat = i; }
            if (p->bot_kind == BOT_HUNTER) {
                float sc = 2000.0f - dist;
                if (sc > best_score) { best_score = sc; best = i; }
            }
        } else if (c->kind == K_SHAPE) {
            float val = c->score_reward / (c->max_health + 10.0f);
            if (c->shape == SH_ALPHA) val *= 0.05f;
            float sc = val * 1000.0f - dist;
            if (p->bot_kind == BOT_HUNTER) sc -= 1500.0f;
            if (sc > best_score) { best_score = sc; best = i; }
        }
    });
    p->fire = 0;
    p->mvx = p->mvy = 0;
    if (best >= 0) {
        Ent *c = &e->ents[best];
        float dx = c->x - t->x, dy = c->y - t->y, dist = sqrtf(dx * dx + dy * dy);
        float lead = dist / bullet_speed_est(p);
        float ax = c->x + c->vx * lead * 0.6f, ay = c->y + c->vy * lead * 0.6f;
        p->mx = ax; p->my = ay;
        if (e->cfg.bot_aim_bins > 0) {
            float step = D_PI2 / e->cfg.bot_aim_bins;
            float ang = roundf(atan2f(ay - t->y, ax - t->x) / step) * step;
            float r = sqrtf((ax - t->x) * (ax - t->x) + (ay - t->y) * (ay - t->y));
            p->mx = t->x + cosf(ang) * r; p->my = t->y + sinf(ang) * r;
        }
        p->fire = 1;
        float want = c->kind == K_TANK ? 600.0f : 350.0f;
        float dir = dist > want ? 1.0f : -0.6f;
        if (dist > 0) {
            float mvx = dx / dist * dir, mvy = dy / dist * dir;
            if (c->kind == K_TANK) {
                if (--p->bot_timer <= 0) { p->bot_strafe = rng_f(&e->rng) < 0.5f ? 1 : -1; p->bot_timer = 20 + (int)(rng_f(&e->rng) * 30); }
                mvx += -dy / dist * p->bot_strafe;
                mvy += dx / dist * p->bot_strafe;
            }
            float m = sqrtf(mvx * mvx + mvy * mvy);
            if (m > 0) { p->mvx = mvx / m; p->mvy = mvy / m; }
        }
    } else {
        /* wander toward the arena centre band */
        if (--p->bot_timer <= 0) {
            float a = rng_f(&e->rng) * D_PI2;
            p->bot_strafe = (int)(a * 1000);
            p->bot_timer = 50;
        }
        float a = p->bot_strafe / 1000.0f;
        p->mvx = cosf(a); p->mvy = sinf(a);
        if (fabsf(t->x) > e->half * 0.8f) p->mvx = t->x > 0 ? -1 : 1;
        if (fabsf(t->y) > e->half * 0.8f) p->mvy = t->y > 0 ? -1 : 1;
        float m = sqrtf(p->mvx * p->mvx + p->mvy * p->mvy);
        p->mvx /= m; p->mvy /= m;
    }
    /* farmers flee from nearby tanks when hurt */
    if (p->bot_kind == BOT_FARMER && threat >= 0 && threat_d < 700.0f && t->health < t->max_health * 0.6f) {
        Ent *c = &e->ents[threat];
        float dx = t->x - c->x, dy = t->y - c->y, dd = sqrtf(dx * dx + dy * dy) + 1e-3f;
        p->mvx = dx / dd; p->mvy = dy / dd;
    }
}

/* ------------------------------------------------------------------ */
/* Agent interface: observations, actions, rewards                     */
/* ------------------------------------------------------------------ */

/* self block: 40 scalars, tank one-hot, then the scripted build: on flag, target stats, target tank one-hot */
#define OBS_BUILD (40 + N_TANK_IDS)
#define OBS_SELF (OBS_BUILD + 1 + N_STATS + N_TANK_IDS)
#define K_TANKS 8
#define TANK_F 16
#define K_PROJ 24
#define PROJ_F 12
#define K_SHAPES 16
#define SHAPE_F 13
#define OBS_SIZE (OBS_SELF + K_TANKS * TANK_F + K_PROJ * PROJ_F + K_SHAPES * SHAPE_F)

enum { A_MOVE, A_AIM, A_AIMDIST, A_FIRE, A_REPEL, A_STAT, A_UPG, N_HEADS };
#define N_MOVE 9
#define N_AIM 32            /* fixed aim directions: aim actions 0..31 */
#define N_AIM_TANKS 4       /* then: aim at the k-th nearest tank on screen, leading it ... */
#define N_AIM_SHAPES 4      /* ... and at the k-th nearest shape (the order the observation lists them in) */
#define N_AIM_ACT (N_AIM + N_AIM_TANKS + N_AIM_SHAPES)
#define N_AIMDIST 4
#define N_STAT_ACT (N_STATS + 1)
#define N_UPG_ACT 9
#define MASK_SIZE (N_STAT_ACT + N_UPG_ACT)
static const int ACTION_DIMS[N_HEADS] = {N_MOVE, N_AIM_ACT, N_AIMDIST, 2, 2, N_STAT_ACT, N_UPG_ACT};
static const float AIM_DISTS[N_AIMDIST] = {150.0f, 400.0f, 800.0f, 1500.0f};

#define BT_IS_DRONE(bt) ((bt) == BT_DRONE || (bt) == BT_SWARM || (bt) == BT_NECRO || (bt) == BT_MINION)

/* drones a player has out and the most it can have (swarms have no cap and add nothing to the cap) */
static void player_drones(const Player *p, int *n, int *max) {
    const TankDef *d = tdef(p->tank);
    *n = *max = 0;
    for (int b = 0; b < d->n_barrels && b < MAX_BARRELS; b++) {
        const BarrelDef *bd = bdef(p->tank, b);
        if (!BT_IS_DRONE(bd->btype)) continue;
        *n += p->drone_count[b];
        if (bd->btype == BT_NECRO) *max += 11 + p->stats[ST_RELOAD];
        else if (bd->drone_count > 0) *max += bd->drone_count;
    }
}

typedef struct { float d; int id; } Near;

static inline void near_insert(Near *arr, int *n, int k, float d, int id) {
    if (*n < k) {
        int i = (*n)++;
        while (i > 0 && arr[i - 1].d > d) { arr[i] = arr[i - 1]; i--; }
        arr[i].d = d; arr[i].id = id;
    } else if (d < arr[k - 1].d) {
        int i = k - 1;
        while (i > 0 && arr[i - 1].d > d) { arr[i] = arr[i - 1]; i--; }
        arr[i].d = d; arr[i].id = id;
    }
}

static int player_rank(Env *e, int pi, float *top) {
    int rank = 0; float best = 0;
    for (int j = 0; j < e->n_players; j++) {
        Player *q = &e->players[j];
        if (q->ent < 0) continue;
        if (q->score > best) best = q->score;
        if (j != pi && q->score > e->players[pi].score) rank++;
    }
    *top = best;
    return rank;
}

static void write_masks(Env *e, int pi, uint8_t *m) {
    Player *p = &e->players[pi];
    memset(m, 0, MASK_SIZE);
    m[0] = 1;
    m[N_STAT_ACT] = 1;
    if (p->ent < 0 || e->cfg.scripted_builds) return;
    for (int s = 0; s < N_STATS; s++) m[1 + s] = p->stats_avail > 0 && p->stats[s] < p->stat_lim[s];
    const TankDef *d = tdef(p->tank);
    for (int u = 0; u < d->n_upgrades && u < N_UPG_ACT - 1; u++)
        m[N_STAT_ACT + 1 + u] = tdef(d->upgrades[u])->level_req <= p->level;
}

static void write_obs(Env *e, int pi, float *o) {
    memset(o, 0, sizeof(float) * OBS_SIZE);
    Player *p = &e->players[pi];
    if (p->ent < 0) return;
    Ent *t = &e->ents[p->ent];
    const TankDef *d = tdef(p->tank);
    float top;
    int rank = player_rank(e, pi, &top);
    int alive_players = 0;
    for (int j = 0; j < e->n_players; j++) alive_players += e->players[j].ent >= 0;
    float *s = o;
    s[0] = 1.0f;
    s[1] = t->health / t->max_health;
    s[2] = t->max_health / 500.0f;
    s[3] = p->level / 45.0f;
    s[4] = log1pf(p->score) / 10.0f;
    s[5] = t->x / e->half;
    s[6] = t->y / e->half;
    s[7] = t->vx / 20.0f;
    s[8] = t->vy / 20.0f;
    s[9] = t->size / 100.0f;
    s[10] = p->fov;
    s[11] = p->stats_avail / 33.0f;
    for (int k = 0; k < N_STATS; k++) {
        s[12 + k] = p->stat_lim[k] ? (float)p->stats[k] / p->stat_lim[k] : 0;
        s[20 + k] = p->stat_lim[k] / 10.0f;
    }
    s[28] = d->n_barrels ? fminf(p->shoot_pos[0] / fmaxf(p->shoot_reload[0], 1e-3f), 2.0f) : 0;
    s[29] = t->opacity;
    s[30] = t->flashing;
    s[31] = alive_players > 1 ? (float)rank / (alive_players - 1) : 0;
    s[32] = log1pf(top) / 10.0f;
    s[33] = p->move_speed / 5.0f;
    s[34] = p->reload_time / 15.0f;
    s[35] = (e->tick - t->last_dmg_tick) >= REGEN_BOOST_TICKS ? 1.0f : 0.0f;
    int ndrones, maxdrones;
    player_drones(p, &ndrones, &maxdrones);
    s[36] = ndrones / 8.0f;
    s[37] = maxdrones / 8.0f;
    s[38] = p->kills / 10.0f;
    s[39] = e->cfg.max_ticks ? (float)e->tick / e->cfg.max_ticks : 0;
    s[40 + p->tank] = 1.0f;
    if (e->cfg.scripted_builds && p->build_tank >= 0) {
        s[OBS_BUILD] = 1.0f;
        for (int k = 0; k < N_STATS; k++) s[OBS_BUILD + 1 + k] = p->build_stats[k] / 10.0f;
        s[OBS_BUILD + 1 + N_STATS + p->build_tank] = 1.0f;
    }

    float cx = p->cam_x, cy = p->cam_y;
    float hw = VIEW_HALF_W / p->fov, hh = VIEW_HALF_H / p->fov;
    Near nt[K_TANKS], np[K_PROJ], ns[K_SHAPES];
    int ntn = 0, npn = 0, nsn = 0;
    GRID_QUERY(e, cx, cy, hw + VIEW_MARGIN, hh + VIEW_MARGIN, i, {
        Ent *c = &e->ents[i];
        if (i == p->ent) continue;
        if (fabsf(c->x - cx) - c->size > hw || fabsf(c->y - cy) - c->size > hh) continue;
        if (c->opacity <= 0 && c->death_frame < 0) continue;
        float dx = c->x - t->x, dy = c->y - t->y, d2 = dx * dx + dy * dy;
        if (c->kind == K_TANK) near_insert(nt, &ntn, K_TANKS, d2, i);
        else if (c->kind == K_SHAPE) near_insert(ns, &nsn, K_SHAPES, d2, i);
        else if (c->team != t->team) near_insert(np, &npn, K_PROJ, d2, i);
    });
    float *q = o + OBS_SELF;
    for (int k = 0; k < ntn; k++, q += TANK_F) {
        Ent *c = &e->ents[nt[k].id];
        Player *cp = &e->players[c->player];
        float dx = c->x - t->x, dy = c->y - t->y;
        const TankDef *cd = tdef(cp->tank);
        int hasdrone = 0;
        for (int b = 0; b < cd->n_barrels; b++) hasdrone |= BT_IS_DRONE(bdef(cp->tank, b)->btype);
        q[0] = dx / 1000.0f; q[1] = dy / 1000.0f; q[2] = sqrtf(nt[k].d) / 2000.0f;
        q[3] = (c->vx - t->vx) / 20.0f; q[4] = (c->vy - t->vy) / 20.0f;
        q[5] = c->size / 100.0f; q[6] = c->health / c->max_health; q[7] = c->max_health / 500.0f;
        q[8] = cp->level / 45.0f; q[9] = cosf(c->angle); q[10] = sinf(c->angle);
        q[11] = c->opacity; q[12] = c->dmg / 20.0f; q[13] = (cd->n_barrels + cd->n_auto) / 8.0f;
        q[14] = (float)hasdrone; q[15] = 1.0f;
    }
    q = o + OBS_SELF + K_TANKS * TANK_F;
    for (int k = 0; k < npn; k++, q += PROJ_F) {
        Ent *c = &e->ents[np[k].id];
        float dx = c->x - t->x, dy = c->y - t->y;
        q[0] = dx / 1000.0f; q[1] = dy / 1000.0f; q[2] = sqrtf(np[k].d) / 2000.0f;
        q[3] = (c->vx - t->vx) / 20.0f; q[4] = (c->vy - t->vy) / 20.0f;
        q[5] = c->size / 50.0f; q[6] = c->dmg / 50.0f; q[7] = c->health / 50.0f;
        /* rockets and skimmers are shown as bullets; swarms, claimed squares and minions as drones */
        q[8] = c->kind == K_BULLET || c->kind == K_ROCKET || c->kind == K_SKIMMER;
        q[9] = c->kind == K_TRAP; q[10] = IS_DRONE(c->kind); q[11] = 1.0f;
    }
    q = o + OBS_SELF + K_TANKS * TANK_F + K_PROJ * PROJ_F;
    for (int k = 0; k < nsn; k++, q += SHAPE_F) {
        Ent *c = &e->ents[ns[k].id];
        float dx = c->x - t->x, dy = c->y - t->y;
        q[0] = dx / 1000.0f; q[1] = dy / 1000.0f; q[2] = sqrtf(ns[k].d) / 2000.0f;
        q[3] = (c->vx - t->vx) / 20.0f; q[4] = (c->vy - t->vy) / 20.0f;
        q[5] = c->size / 100.0f; q[6] = c->health / c->max_health; q[7] = log1pf(c->max_health) / 8.0f;
        q[8] = c->shape == SH_SQUARE; q[9] = c->shape == SH_TRIANGLE;
        q[10] = c->shape == SH_PENTAGON || c->shape == SH_ALPHA;
        q[11] = c->shape == SH_CRASHER_S || c->shape == SH_CRASHER_L; q[12] = 1.0f;
    }
}

static const float MOVE_DX[N_MOVE] = {0, 1, 0.70710678f, 0, -0.70710678f, -1, -0.70710678f, 0, 0.70710678f};
static const float MOVE_DY[N_MOVE] = {0, 0, 0.70710678f, 1, 0.70710678f, 0, -0.70710678f, -1, -0.70710678f};

/* Entity behind aim action a (>= N_AIM): the k-th nearest tank or shape on screen, in the order the
 * observation just showed them (the state has not changed since). -1 if there is no k-th one. */
static int aim_target_ref(Env *e, int pi, int act) {
    int k = act - N_AIM, kind = K_TANK, cap = K_TANKS;
    if (k >= N_AIM_TANKS) { k -= N_AIM_TANKS; kind = K_SHAPE; cap = K_SHAPES; }
    Player *p = &e->players[pi];
    Ent *t = &e->ents[p->ent];
    float hw = VIEW_HALF_W / p->fov, hh = VIEW_HALF_H / p->fov;
    Near nr[K_TANKS > K_SHAPES ? K_TANKS : K_SHAPES];
    int n = 0;
    GRID_QUERY(e, p->cam_x, p->cam_y, hw + VIEW_MARGIN, hh + VIEW_MARGIN, i, {
        Ent *c = &e->ents[i];
        if (i == p->ent || c->kind != kind) continue;
        if (fabsf(c->x - p->cam_x) - c->size > hw || fabsf(c->y - p->cam_y) - c->size > hh) continue;
        if (c->opacity <= 0 && c->death_frame < 0) continue;
        float dx = c->x - t->x, dy = c->y - t->y;
        near_insert(nr, &n, cap, dx * dx + dy * dy, i);
    });
    return k < n ? ent_ref(e->ents, nr[k].id) : -1;
}

/* Point the mouse at the entity being followed, where a bullet fired now would meet it. If it is gone or
 * off the screen the mouse stays where it was. */
static void aim_follow(Env *e, int pi) {
    Player *p = &e->players[pi];
    Ent *t = &e->ents[p->ent], *c = e->aim_ref[pi] >= 0 ? ref_get(e, e->aim_ref[pi]) : NULL;
    if (!c || c->death_frame >= 0 || c->opacity <= 0) return;
    float hw = VIEW_HALF_W / p->fov, hh = VIEW_HALF_H / p->fov;
    if (fabsf(c->x - p->cam_x) - c->size > hw || fabsf(c->y - p->cam_y) - c->size > hh) return;
    p->mx = c->x; p->my = c->y;
    const TankDef *d = tdef(p->tank);
    if (d->n_barrels > 0 && !BT_IS_DRONE(bdef(p->tank, 0)->btype)) {   /* drones chase the mouse: no lead */
        float speed = bullet_speed_est(p);
        for (int it = 0; it < 2; it++) {
            float dx = p->mx - t->x, dy = p->my - t->y;
            float ticks = sqrtf(dx * dx + dy * dy) / speed;
            p->mx = c->x + c->vx * ticks; p->my = c->y + c->vy * ticks;
        }
    }
}

static void apply_action(Env *e, int pi, const int32_t *a) {
    Player *p = &e->players[pi];
    if (p->ent < 0 || p->manual) return;
    Ent *t = &e->ents[p->ent];
    int mv = a[A_MOVE];
    if (mv < 0 || mv >= N_MOVE) mv = 0;
    p->mvx = MOVE_DX[mv];
    p->mvy = MOVE_DY[mv];
    if (a[A_AIM] >= N_AIM && a[A_AIM] < N_AIM_ACT) {
        e->aim_ref[pi] = aim_target_ref(e, pi, a[A_AIM]);
        aim_follow(e, pi);
    } else {
        float ang = (a[A_AIM] % N_AIM) * (D_PI2 / N_AIM);
        float dist = AIM_DISTS[(a[A_AIMDIST] % N_AIMDIST + N_AIMDIST) % N_AIMDIST];
        p->mx = t->x + cosf(ang) * dist;
        p->my = t->y + sinf(ang) * dist;
    }
    p->fire = a[A_FIRE] != 0;
    p->repel = a[A_REPEL] != 0;
    if (e->cfg.scripted_builds) { build_apply(e, p); return; }
    if (a[A_STAT] > 0) player_upgrade_stat(e, p, a[A_STAT] - 1);
    if (a[A_UPG] > 0) player_upgrade_tank(e, p, a[A_UPG] - 1);
}

/* aim angle is world-relative so the mouse follows the tank between decisions */
static void refresh_aim(Env *e, int pi, const int32_t *a) {
    Player *p = &e->players[pi];
    if (p->ent < 0 || p->manual) return;
    Ent *t = &e->ents[p->ent];
    if (a[A_AIM] >= N_AIM && a[A_AIM] < N_AIM_ACT) { aim_follow(e, pi); return; }
    float ang = (a[A_AIM] % N_AIM) * (D_PI2 / N_AIM);
    float dist = AIM_DISTS[(a[A_AIMDIST] % N_AIMDIST + N_AIMDIST) % N_AIMDIST];
    p->mx = t->x + cosf(ang) * dist;
    p->my = t->y + sinf(ang) * dist;
}

static void log_life_end(Env *e, Player *p) {
    int opp = p->is_agent && e->group[p - e->players];
    DiepLog *l = !p->is_agent ? &e->bot_log : opp ? &e->opp_log : &e->log;
    l->sum_return += p->ep_return;
    l->sum_len += p->life_ticks;
    l->sum_score += p->peak_score;
    l->sum_kills += p->kills;
    l->sum_level += p->level;
    l->sum_gain += p->peak_score - p->spawn_score;
    l->n += 1;
    DiepBeh *b = !p->is_agent ? &e->bot_beh : opp ? &e->opp_beh : &e->beh;
    b->n += 1;
    b->dmg_dealt += p->dmg_dealt; b->dmg_taken += p->dmg_taken;
    b->near_ticks += p->near_ticks; b->fire_ticks += p->fire_ticks; b->move_ticks += p->move_ticks;
    b->life_ticks += p->life_ticks;
    b->gain_kills += p->gain_kills;
    b->peace_ticks += p->peace_ticks;
    b->gain_shapes += (p->peak_score - p->spawn_score) - p->gain_kills;
    b->cause[p->death_cause < N_CAUSES ? p->death_cause : 0] += 1;
    for (int k = 0; k < N_STATS; k++) b->stats[k] += p->stats[k];
    b->unspent += p->stats_avail;
    b->tank_hist[p->tank] += 1;
}

static void write_agent_outputs(Env *e) {
    int na = e->cfg.n_agents;
    if (na > 0 && e->obs) grid_build(e); /* current positions, incl. entities spawned last tick */
    for (int ai = 0; ai < na; ai++) {
        if (e->obs) write_obs(e, ai, e->obs + (size_t)ai * OBS_SIZE);
        if (e->masks) write_masks(e, ai, e->masks + (size_t)ai * MASK_SIZE);
    }
}

/* One agent decision is begin + frameskip ticks + end. The three parts are
 * exposed separately so a viewer can draw every tick. */
static void diep_step_begin(Env *e) {
    int na = e->cfg.n_agents;
    for (int ai = 0; ai < na; ai++) {
        e->players[ai].r_acc = 0;
        e->players[ai].died = 0;
        if (e->actions) apply_action(e, ai, e->actions + (size_t)ai * N_HEADS);
    }
}

static void diep_step_tick(Env *e, int k) {
    int na = e->cfg.n_agents;
    int every = e->cfg.bot_every > 0 ? e->cfg.bot_every : 2;
    if (k % every == 0)
        for (int pi = na; pi < e->n_players; pi++) bot_act(e, pi);
    if (k > 0 && e->actions)
        for (int ai = 0; ai < na; ai++) refresh_aim(e, ai, e->actions + (size_t)ai * N_HEADS);
    diep_tick(e);
    for (int ai = 0; ai < na; ai++) {
        Player *p = &e->players[ai];
        if (p->ent >= 0 && !p->died) {
            Ent *t = &e->ents[p->ent];
            float f = t->health / t->max_health;
            p->r_acc += e->cfg.w_health * (f - p->hp_frac_prev);
            p->hp_frac_prev = f;
            if (e->cfg.w_hold != 0)
                p->r_acc += e->cfg.w_hold / (float)TPS * (e->cfg.log_reward ? log_score(e, p->score) : p->score);
        }
    }
}

static void diep_step_end(Env *e) {
    int na = e->cfg.n_agents;
    int trunc = e->cfg.max_ticks > 0 && e->tick >= e->cfg.max_ticks;
    for (int ai = 0; ai < na; ai++) {
        Player *p = &e->players[ai];
        float r = p->r_acc;
        p->ep_return += r;
        if (e->rewards) e->rewards[ai] = r;
        if (e->terminals) e->terminals[ai] = (uint8_t)p->died;
        if (e->truncations) e->truncations[ai] = (uint8_t)(trunc && !p->died);
        if (p->died || trunc) log_life_end(e, p);
        if (p->died && p->ent >= 0) {
            /* body is in its death animation: detach it and respawn at once */
            p->respawn_level = respawn_level_for(p->level);
            p->ent = -1;
            float x, y;
            find_player_spawn(e, &x, &y);
            spawn_player(e, ai, x, y);
        } else if (p->died && p->ent < 0) {
            float x, y;
            find_player_spawn(e, &x, &y);
            spawn_player(e, ai, x, y);
        }
    }
    if (trunc) {
        for (int pi = na; pi < e->n_players; pi++)
            if (e->players[pi].ent >= 0) log_life_end(e, &e->players[pi]);
        uint64_t seed = ((uint64_t)rng_u32(&e->rng) << 32) | rng_u32(&e->rng);
        DiepLog lg = e->log, blg = e->bot_log, olg = e->opp_log;
        DiepBeh bh = e->beh, bbh = e->bot_beh, obh = e->opp_beh;
        float *o = e->obs; int32_t *a = e->actions; float *r = e->rewards;
        uint8_t *te = e->terminals, *tr = e->truncations, *m = e->masks;
        diep_reset(e, seed);
        e->log = lg;
        e->bot_log = blg;
        e->beh = bh;
        e->bot_beh = bbh;
        e->opp_log = olg;
        e->opp_beh = obh;
        e->obs = o; e->actions = a; e->rewards = r; e->terminals = te; e->truncations = tr; e->masks = m;
        diep_tick(e); /* spawn everyone */
    }
    write_agent_outputs(e);
}

/* One agent decision: apply actions, run frameskip ticks, write outputs. */
static void diep_step(Env *e) {
    diep_step_begin(e);
    for (int k = 0; k < e->cfg.frameskip; k++) diep_step_tick(e, k);
    diep_step_end(e);
}

/* Reset and spawn all players; writes initial observations. */
static void diep_start(Env *e, uint64_t seed) {
    diep_reset(e, seed);
    diep_tick(e);
    write_agent_outputs(e);
}

/* deterministic state hash for replay/determinism tests */
static uint64_t diep_hash(const Env *e) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i <= e->last_id; i++) {
        const Ent *t = &e->ents[i];
        if (t->kind == K_NONE) continue;
        const unsigned char *b = (const unsigned char *)t;
        for (size_t k = 0; k < sizeof(Ent); k++) { h ^= b[k]; h *= 1099511628211ull; }
    }
    for (int pi = 0; pi < e->n_players; pi++) {
        const unsigned char *b = (const unsigned char *)&e->players[pi].score;
        for (size_t k = 0; k < sizeof(float); k++) { h ^= b[k]; h *= 1099511628211ull; }
    }
    return h;
}
