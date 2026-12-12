/* Throughput benchmark: random actions, single core.
 * usage: bench [seconds] [arena_size] [n_shapes] [n_agents] [n_bots] */
#include "diep.h"
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 5.0;
    DiepConfig cfg = diep_default_config();
    if (argc > 2) cfg.arena_size = (float)atof(argv[2]);
    if (argc > 3) cfg.n_shapes = atoi(argv[3]);
    if (argc > 4) cfg.n_agents = atoi(argv[4]);
    if (argc > 5) cfg.n_bots = atoi(argv[5]);
    if (cfg.n_shapes > 1500) cfg.max_entities = 8192;
    Env e;
    diep_init(&e, &cfg, 1);
    float *obs = calloc((size_t)cfg.n_agents * OBS_SIZE, sizeof(float));
    int32_t *act = calloc((size_t)cfg.n_agents * N_HEADS, sizeof(int32_t));
    float *rew = calloc(cfg.n_agents, sizeof(float));
    uint8_t *term = calloc(cfg.n_agents, 1), *trunc = calloc(cfg.n_agents, 1);
    uint8_t *mask = calloc((size_t)cfg.n_agents * MASK_SIZE, 1);
    e.obs = obs; e.actions = act; e.rewards = rew; e.terminals = term; e.truncations = trunc; e.masks = mask;
    diep_start(&e, 1);
    Rng r;
    rng_seed(&r, 42);
    long steps = 0, ticks0 = e.tick;
    double t0 = now();
    int max_ents = 0;
    while (now() - t0 < secs) {
        for (int k = 0; k < 64; k++) {
            for (int a = 0; a < cfg.n_agents * N_HEADS; a++) act[a] = (int32_t)(rng_u32(&r) % (uint32_t)ACTION_DIMS[a % N_HEADS]);
            diep_step(&e);
            steps++;
            if (e.last_id > max_ents) max_ents = e.last_id;
        }
    }
    double dt = now() - t0;
    long ticks = e.tick - ticks0 + (long)(e.cfg.max_ticks ? (steps * cfg.frameskip / e.cfg.max_ticks) * e.cfg.max_ticks : 0);
    (void)ticks;
    double agent_steps = (double)steps * cfg.n_agents;
    printf("arena %.0f shapes %d agents %d bots %d frameskip %d\n", cfg.arena_size, cfg.n_shapes, cfg.n_agents,
           cfg.n_bots, cfg.frameskip);
    printf("env steps/s %.0f | agent steps/s %.0f | game ticks/s %.0f | max entity id %d\n", steps / dt,
           agent_steps / dt, steps * cfg.frameskip / dt, max_ents);
    diep_free(&e);
    return 0;
}
