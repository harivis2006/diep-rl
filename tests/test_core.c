/* Core tests: determinism, replay round-trip, and randomized invariant fuzzing.
 * Build with sanitizers: make test   (see Makefile)
 * usage: test_core [fuzz_steps_total] */
#include "../src/diep.h"

static int failures = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            failures++;                                                        \
            return;                                                            \
        }                                                                      \
    } while (0)

typedef struct {
    float *obs, *rew;
    int32_t *act;
    uint8_t *term, *trunc, *mask;
} Bufs;

static void bufs_attach(Env *e, Bufs *b) {
    int n = e->cfg.n_agents > 0 ? e->cfg.n_agents : 1;
    b->obs = calloc((size_t)n * OBS_SIZE, sizeof(float));
    b->act = calloc((size_t)n * N_HEADS, sizeof(int32_t));
    b->rew = calloc(n, sizeof(float));
    b->term = calloc(n, 1);
    b->trunc = calloc(n, 1);
    b->mask = calloc((size_t)n * MASK_SIZE, 1);
    e->obs = b->obs; e->actions = b->act; e->rewards = b->rew;
    e->terminals = b->term; e->truncations = b->trunc; e->masks = b->mask;
}

static void bufs_free(Bufs *b) {
    free(b->obs); free(b->act); free(b->rew); free(b->term); free(b->trunc); free(b->mask);
}

/* random but mask-respecting actions */
static void random_actions(Env *e, Rng *r) {
    for (int a = 0; a < e->cfg.n_agents; a++) {
        int32_t *act = e->actions + (size_t)a * N_HEADS;
        uint8_t *m = e->masks + (size_t)a * MASK_SIZE;
        for (int h = 0; h < N_HEADS; h++) act[h] = (int32_t)(rng_u32(r) % (uint32_t)ACTION_DIMS[h]);
        if (!m[act[A_STAT]]) act[A_STAT] = 0;
        if (!m[N_STAT_ACT + act[A_UPG]]) act[A_UPG] = 0;
    }
}

static void test_determinism(void) {
    DiepConfig c = diep_default_config();
    c.max_ticks = 600;
    Env a, b;
    Bufs ba, bb;
    diep_init(&a, &c, 123);
    diep_init(&b, &c, 123);
    bufs_attach(&a, &ba);
    bufs_attach(&b, &bb);
    diep_start(&a, 123);
    diep_start(&b, 123);
    Rng ra, rb;
    rng_seed(&ra, 9);
    rng_seed(&rb, 9);
    for (int s = 0; s < 1500; s++) {
        random_actions(&a, &ra);
        random_actions(&b, &rb);
        diep_step(&a);
        diep_step(&b);
        CHECK(diep_hash(&a) == diep_hash(&b), "same seed diverged at step %d", s);
        CHECK(!memcmp(ba.obs, bb.obs, sizeof(float) * c.n_agents * OBS_SIZE), "obs differ at step %d", s);
    }
    Env d;
    Bufs bd;
    diep_init(&d, &c, 124);
    bufs_attach(&d, &bd);
    diep_start(&d, 124);
    CHECK(diep_hash(&a) != diep_hash(&d), "different seeds gave identical states");
    diep_free(&a); diep_free(&b); diep_free(&d);
    bufs_free(&ba); bufs_free(&bb); bufs_free(&bd);
    printf("ok determinism (1500 steps, 2 resets)\n");
}

static void test_replay(void) {
    const char *path = "build/test_replay.bin";
    DiepConfig c = diep_default_config();
    c.n_agents = 3;
    uint64_t seed = 77;
    Env e;
    Bufs b;
    diep_init(&e, &c, seed);
    bufs_attach(&e, &b);
    diep_start(&e, seed);
    FILE *f = fopen(path, "wb");
    CHECK(f, "cannot write %s", path);
    fwrite("DIEPRPL1", 1, 8, f);
    fwrite(&seed, sizeof seed, 1, f);
    fwrite(&c, sizeof c, 1, f);
    Rng r;
    rng_seed(&r, 5);
    for (int s = 0; s < 800; s++) {
        random_actions(&e, &r);
        fwrite(e.actions, sizeof(int32_t), (size_t)c.n_agents * N_HEADS, f);
        diep_step(&e);
    }
    fclose(f);
    uint64_t want = diep_hash(&e);

    /* replay from file */
    f = fopen(path, "rb");
    char magic[8];
    uint64_t s2;
    DiepConfig c2;
    CHECK(fread(magic, 1, 8, f) == 8 && !memcmp(magic, "DIEPRPL1", 8), "bad magic");
    CHECK(fread(&s2, sizeof s2, 1, f) == 1 && fread(&c2, sizeof c2, 1, f) == 1, "bad header");
    Env g;
    Bufs bg;
    diep_init(&g, &c2, s2);
    bufs_attach(&g, &bg);
    diep_start(&g, s2);
    int steps = 0;
    while (fread(g.actions, sizeof(int32_t), (size_t)c2.n_agents * N_HEADS, f) == (size_t)c2.n_agents * N_HEADS) {
        diep_step(&g);
        steps++;
    }
    fclose(f);
    CHECK(steps == 800, "replayed %d steps", steps);
    CHECK(diep_hash(&g) == want, "replay final state differs");
    diep_free(&e); diep_free(&g);
    bufs_free(&b); bufs_free(&bg);
    printf("ok replay (800 steps round-trip)\n");
}

static int check_invariants(Env *e, const char **why) {
    float lim = e->half + ARENA_PADDING + 1.0f;
    for (int i = 0; i <= e->last_id; i++) {
        Ent *t = &e->ents[i];
        if (t->kind == K_NONE) continue;
        if (!isfinite(t->x) || !isfinite(t->y) || !isfinite(t->vx) || !isfinite(t->vy)) { *why = "non-finite position"; return 0; }
        if (!isfinite(t->health) || t->health < 0) { *why = "bad health"; return 0; }
        if (t->death_frame < 0 && t->health > t->max_health * 1.0001f + 1e-3f) { *why = "health above max"; return 0; }
        /* a drone fired past the edge this tick is pulled back on its first own tick */
        int fresh = IS_DRONE(t->kind) && t->spawn_tick == e->tick;
        if (!fresh && !(t->flags & F_ESCAPE_ARENA) && (fabsf(t->x) > lim + 60 || fabsf(t->y) > lim + 60)) { *why = "entity outside arena"; return 0; }
        if ((t->flags & F_ESCAPE_ARENA) && (fabsf(t->x) > lim + 20000 || fabsf(t->y) > lim + 20000)) { *why = "projectile escaped far away"; return 0; }
        if (t->kind == K_TANK && (t->player < 0 || t->player >= e->n_players)) { *why = "tank without player"; return 0; }
        if (t->kind >= N_KINDS) { *why = "unknown entity kind"; return 0; }
        if (t->reserved) { *why = "live entity in a held slot"; return 0; }
        if (!isfinite(t->angle) || !isfinite(t->size) || t->size <= 0) { *why = "bad angle or size"; return 0; }
        /* rockets, skimmers and minions hold one id per barrel while they live; nothing else does */
        int want = t->kind == K_SKIMMER ? 2 : HAS_SUB_BARRELS(t->kind) ? 1 : 0;
        for (int k = 0; k < 2; k++) {
            int s = t->sub_slot[k];
            if ((s >= 0) != (k < want)) {
                /* a full pool is the one case where a barrel id cannot be held */
                if (s < 0 && e->last_id >= e->cap - 3) continue;
                *why = "wrong number of held barrel ids";
                return 0;
            }
            if (s >= 0 && (e->ents[s].kind != K_NONE || !e->ents[s].reserved)) { *why = "held barrel id is not free and held"; return 0; }
        }
        if (HAS_SUB_BARRELS(t->kind) && (!isfinite(t->sub_pos) || t->sub_pos < 0 || t->sub_pos > 64)) { *why = "bad projectile shoot cycle"; return 0; }
    }
    /* every held slot belongs to exactly one live projectile */
    int held = 0, owned = 0;
    for (int i = 0; i < e->cap; i++) {
        held += e->ents[i].reserved;
        if (e->ents[i].kind != K_NONE) owned += (e->ents[i].sub_slot[0] >= 0) + (e->ents[i].sub_slot[1] >= 0);
    }
    if (held != owned) { *why = "held barrel ids leaked"; return 0; }
    for (int pi = 0; pi < e->n_players; pi++) {
        Player *p = &e->players[pi];
        if (p->ent < 0) continue;
        if (p->level < 1 || p->level > MAX_LEVEL) { *why = "level out of range"; return 0; }
        if (p->stats_avail < 0) { *why = "negative stat points"; return 0; }
        int used = 0;
        for (int s = 0; s < N_STATS; s++) {
            if (p->stats[s] < 0 || p->stats[s] > p->stat_lim[s]) { *why = "stat over limit"; return 0; }
            used += p->stats[s];
        }
        if (used + p->stats_avail != stat_count(p->level)) { *why = "stat points not conserved"; return 0; }
        if (!tdef(p->tank)->supported) { *why = "unsupported tank"; return 0; }
        if (e->ents[p->ent].kind != K_TANK) { *why = "player body is not a tank"; return 0; }
        const TankDef *d = tdef(p->tank);
        int counted[MAX_BARRELS] = {0};
        int body = ent_ref(e->ents, p->ent);
        for (int i = 0; i <= e->last_id; i++) {
            Ent *t = &e->ents[i];
            if (t->kind == K_NONE || t->tank_ref != body || !IS_DRONE(t->kind) || t->barrel < 0) continue;
            if (t->barrel >= d->n_barrels) { *why = "drone from a barrel the tank does not have"; return 0; }
            const BarrelDef *bd = bdef(p->tank, t->barrel);
            int kind = bd->btype == BT_DRONE ? K_DRONE : bd->btype == BT_SWARM ? K_SWARM : bd->btype == BT_NECRO ? K_NECRO : bd->btype == BT_MINION ? K_MINION : -1;
            if (t->kind != kind) { *why = "drone kind does not match its barrel"; return 0; }
            counted[t->barrel]++;
        }
        for (int b = 0; b < d->n_barrels; b++) {
            const BarrelDef *bd = bdef(p->tank, b);
            int max = bd->btype == BT_NECRO ? 11 + p->stats[ST_RELOAD] : bd->drone_count;
            if (max >= 0 && p->drone_count[b] > max) { *why = "drone count over limit"; return 0; }
            if (p->drone_count[b] < 0) { *why = "negative drone count"; return 0; }
            if (p->drone_count[b] != counted[b]) { *why = "drone count does not match live drones"; return 0; }
            if (!BT_IS_DRONE(bd->btype) && p->drone_count[b]) { *why = "drone count on a barrel without drones"; return 0; }
        }
        if (d->n_auto > MAX_TURRETS) { *why = "too many auto turrets"; return 0; }
        for (int k = 0; k < d->n_auto; k++) {
            const AutoTurret *a = &e->turrets[pi][k];
            if (!isfinite(a->angle) || !isfinite(a->mx) || !isfinite(a->my)) { *why = "auto turret aim not finite"; return 0; }
            if (!isfinite(a->pos) || a->pos < 0 || a->pos > 17) { *why = "bad auto turret shoot cycle"; return 0; }
            if (a->has_target && !ref_get(e, a->target) && (e->tick + a->ai_hash) % 2 == 1) { *why = "auto turret aims at nothing"; return 0; }
        }
        if (!isfinite(e->turret_rot[pi])) { *why = "turret ring angle not finite"; return 0; }
    }
    if (e->cfg.n_agents > 0) {
        for (int a = 0; a < e->cfg.n_agents; a++) {
            if (e->players[a].ent < 0) { *why = "agent not alive at decision boundary"; return 0; }
            const float *o = e->obs + (size_t)a * OBS_SIZE;
            for (int k = 0; k < OBS_SIZE; k++)
                if (!isfinite(o[k]) || fabsf(o[k]) > 1e4f) { *why = "obs not finite or huge"; return 0; }
            const uint8_t *m = e->masks + (size_t)a * MASK_SIZE;
            if (!m[0] || !m[N_STAT_ACT]) { *why = "no-op action masked"; return 0; }
            if (!isfinite(e->rewards[a])) { *why = "reward not finite"; return 0; }
        }
    }
    return 1;
}

/* Random upgrades seldom reach every level-45 tank, so half of the fuzz runs put
 * each freshly spawned player straight into a random playable tank at level 45. */
static void force_random_tanks(Env *e, Rng *r) {
    for (int pi = 0; pi < e->n_players; pi++) {
        Player *p = &e->players[pi];
        if (p->ent < 0 || p->tank != 0 || p->life_ticks > e->cfg.frameskip) continue;
        int id;
        do id = (int)(rng_u32(r) % N_TANK_IDS); while (!TANK_DEFS[id].exists || !TANK_DEFS[id].supported || !TANK_DEFS[id].name[0]);
        if (p->level < MAX_LEVEL) player_set_level(e, p, MAX_LEVEL);
        player_set_tank(e, p, id);
    }
}

static void test_fuzz(long total_steps) {
    Rng r = {{0}, 0}; /* rng_seed leaves .parity alone; left unset it could pin every rng_f() draw to 0.5 */
    rng_seed(&r, 2026);
    long done = 0, seen[N_KINDS] = {0};
    int runs = 0;
    while (done < total_steps) {
        DiepConfig c = diep_default_config();
        c.arena_size = 2000.0f + rng_f(&r) * 14000.0f;
        c.n_shapes = (int)(rng_f(&r) * 300);
        c.n_agents = 1 + (int)(rng_f(&r) * 8);
        c.n_bots = (int)(rng_f(&r) * 12);
        c.bot_kind = (int)(rng_u32(&r) % 5);
        c.frameskip = 1 + (int)(rng_f(&r) * 6);
        c.max_ticks = (int)(rng_f(&r) * 3000);
        c.spawn_level = rng_f(&r) < 0.5f ? 0 : 1 + (int)(rng_f(&r) * 45);
        c.max_entities = 4096;
        c.w_health = rng_f(&r);
        Env e;
        Bufs b;
        if (diep_init(&e, &c, rng_u32(&r))) continue;
        bufs_attach(&e, &b);
        diep_start(&e, rng_u32(&r));
        int steps = 500 + (int)(rng_f(&r) * 2500);
        int forced = rng_f(&r) < 0.5f;
        for (int s = 0; s < steps; s++) {
            if (forced) force_random_tanks(&e, &r);
            random_actions(&e, &r);
            /* occasionally aggressive play: always fire, spend points, upgrade */
            if (s % 7 == 0)
                for (int a = 0; a < c.n_agents; a++) e.actions[a * N_HEADS + A_FIRE] = 1;
            diep_step(&e);
            for (int i = 0; i <= e.last_id; i++) seen[e.ents[i].kind]++;
            const char *why = NULL;
            if (!check_invariants(&e, &why)) {
                fprintf(stderr, "FAIL fuzz run %d step %d: %s (arena %.0f shapes %d agents %d bots %d fs %d)\n", runs, s,
                        why, c.arena_size, c.n_shapes, c.n_agents, c.n_bots, c.frameskip);
                failures++;
                diep_free(&e);
                bufs_free(&b);
                return;
            }
        }
        done += steps;
        runs++;
        diep_free(&e);
        bufs_free(&b);
    }
    if (total_steps >= 100000)
        for (int k = K_TANK; k < N_KINDS; k++)
            if (!seen[k]) { fprintf(stderr, "FAIL fuzz never saw entity kind %d\n", k); failures++; }
    printf("ok fuzz (%d random configs, %ld steps, invariants held; entity-steps: swarm %ld, claimed square %ld, minion %ld, rocket %ld, skimmer %ld)\n",
           runs, done, seen[K_SWARM], seen[K_NECRO], seen[K_MINION], seen[K_ROCKET], seen[K_SKIMMER]);
}

/* what each tank's weapons must put into the world when it holds fire among shapes */
static int expected_kind(int id, int *second) {
    const TankDef *d = &TANK_DEFS[id];
    *second = 0;
    if (d->claim_squares) return K_NECRO;
    for (int b = 0; b < d->n_barrels; b++) {
        switch (bdef(id, b)->btype) {
        case BT_SWARM: return K_SWARM;
        case BT_MINION: *second = K_BULLET; return K_MINION;  /* minions shoot */
        case BT_ROCKET: *second = K_BULLET; return K_ROCKET;  /* rockets fire backwards */
        case BT_SKIMMER: *second = K_BULLET; return K_SKIMMER;
        default: break;
        }
    }
    if (d->n_auto) return K_BULLET; /* auto turrets */
    return 0;
}

/* Every supported tank can be selected, fires, and keeps its invariants. */
static void test_all_tanks(void) {
    DiepConfig c = diep_default_config();
    c.n_agents = 1;
    c.n_bots = 3;
    c.spawn_level = 45;
    c.max_ticks = 0;
    int n_ok = 0;
    for (int id = 0; id < N_TANK_IDS; id++) {
        if (!TANK_DEFS[id].exists || !TANK_DEFS[id].supported) continue;
        Env e;
        Bufs b;
        diep_init(&e, &c, id + 1);
        bufs_attach(&e, &b);
        diep_start(&e, id + 1);
        Player *p = &e.players[0];
        player_set_tank(&e, p, id);
        int fired = 0, second, seen1 = 0, seen2 = 0;
        int want = expected_kind(id, &second);
        for (int s = 0; s < 150; s++) {
            if (TANK_DEFS[id].claim_squares && s % 10 == 0 && p->ent >= 0) {
                /* a Necromancer needs squares to run over */
                Ent *t = &e.ents[p->ent];
                for (int k = 0; k < 4; k++) spawn_shape_at(&e, SH_SQUARE, t->x + (k % 2 ? 80.0f : -80.0f), t->y + (k / 2 ? 80.0f : -80.0f), 0);
            }
            b.act[A_FIRE] = 1;
            b.act[A_AIM] = s % N_AIM;
            b.act[A_MOVE] = (s / 20) % N_MOVE;
            b.act[A_STAT] = 1 + s % N_STATS;
            b.act[A_UPG] = 0;
            diep_step(&e);
            if (e.players[0].tank != id) player_set_tank(&e, &e.players[0], id); /* respawned */
            for (int i = 0; i <= e.last_id; i++) {
                int k = e.ents[i].kind;
                if (k == K_NONE || k == K_TANK || k == K_SHAPE || e.ents[i].player != 0) continue;
                fired = 1;
                seen1 |= k == want;
                seen2 |= k == second;
            }
            const char *why = NULL;
            if (!check_invariants(&e, &why)) {
                fprintf(stderr, "FAIL tank %s: %s\n", TANK_DEFS[id].name, why);
                failures++;
                break;
            }
        }
        int needs_barrels = TANK_DEFS[id].n_barrels > 0 || TANK_DEFS[id].n_auto > 0;
        if (needs_barrels && !fired) { fprintf(stderr, "FAIL tank %s never fired\n", TANK_DEFS[id].name); failures++; }
        else if ((want && !seen1) || (second && !seen2)) { fprintf(stderr, "FAIL tank %s never produced its projectiles (kind %d%s)\n", TANK_DEFS[id].name, want, second && !seen2 ? " and their bullets" : ""); failures++; }
        else n_ok++;
        diep_free(&e);
        bufs_free(&b);
    }
    printf("ok all tanks (%d supported tanks fire and hold invariants)\n", n_ok);
}

int main(int argc, char **argv) {
    long fuzz = argc > 1 ? atol(argv[1]) : 200000;
    test_determinism();
    test_replay();
    test_all_tanks();
    test_fuzz(fuzz);
    if (failures) {
        printf("%d FAILURES\n", failures);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
}
