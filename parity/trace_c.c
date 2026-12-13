/* C side of the parity suite. Reads a flattened scenario on stdin
 * (written by run_parity.py) and prints the same JSON lines as trace_ref.ts.
 *
 * input lines:
 *   scenario <name> <ticks>
 *   tank <id> <level> <x> <y> <s0..s7>
 *   shape <type> <x> <y>          type: 0 square 1 triangle 2 pentagon 3 alpha 4 crasher_s 5 crasher_l
 *   ev <t> <i> <flags> <mvx> <mvy> <mx> <my> <fire> <repel> <stat> <upgrade>
 *        flags bitmask of fields present: 1 move 2 mouse 4 fire 8 repel 16 stat 32 upgrade
 *   end
 */
#include "../src/diep.h"

#define MAX_EV 256
typedef struct { int t, i, flags, fire, repel, stat, upg; float mvx, mvy, mx, my; } Ev;

int main(void) {
    char cmd[64];
    while (scanf("%63s", cmd) == 1) {
        if (strcmp(cmd, "scenario")) continue;
        char name[128];
        int ticks;
        if (scanf("%127s %d", name, &ticks) != 2) return 1;
        DiepConfig cfg = diep_default_config();
        cfg.arena_size = 22300;
        cfg.n_shapes = 0;
        cfg.n_agents = 0;
        cfg.n_bots = 0;
        cfg.max_entities = 4096;
        cfg.parity_mode = 1;
        Env e;
        diep_init(&e, &cfg, 1);
        Ev evs[MAX_EV];
        int nev = 0;
        while (scanf("%63s", cmd) == 1 && strcmp(cmd, "end")) {
            if (!strcmp(cmd, "tank")) {
                int id, lvl, st[N_STATS];
                float x, y;
                if (scanf("%d %d %f %f", &id, &lvl, &x, &y) != 4) return 1;
                for (int k = 0; k < N_STATS; k++) if (scanf("%d", &st[k]) != 1) return 1;
                int pi = e.n_players++;
                Player *p = &e.players[pi];
                memset(p, 0, sizeof *p);
                p->respawn_level = 1;
                spawn_player(&e, pi, x, y);
                player_set_tank(&e, p, id);
                player_set_level(&e, p, lvl);
                for (int k = 0; k < N_STATS; k++) {
                    p->stats[k] = st[k];
                    if (st[k]) player_calc_stats(&e, p);
                }
                p->spawn_tick = 0;
                p->mx = x + 100;
                p->my = y;
                p->active = 0; /* no automatic respawn in the harness */
            } else if (!strcmp(cmd, "shape")) {
                int type;
                float x, y;
                if (scanf("%d %f %f", &type, &x, &y) != 3) return 1;
                spawn_shape_at(&e, type, x, y, 0);
            } else if (!strcmp(cmd, "ev")) {
                Ev *v = &evs[nev++];
                if (scanf("%d %d %d %f %f %f %f %d %d %d %d", &v->t, &v->i, &v->flags, &v->mvx, &v->mvy, &v->mx, &v->my,
                          &v->fire, &v->repel, &v->stat, &v->upg) != 11)
                    return 1;
            }
        }
        int *keys = malloc(sizeof(int) * e.cap * 2);
        int *key_ref = malloc(sizeof(int) * e.cap * 64);
        int nkeys = 0;
        for (int i = 0; i < e.cap * 2; i++) keys[i] = -1;
        printf("{\"scenario\": \"%s\", \"ticks\": %d}\n", name, ticks);
        for (int t = 1; t <= ticks; t++) {
            for (int k = 0; k < nev; k++) {
                Ev *v = &evs[k];
                if (v->t != t) continue;
                Player *p = &e.players[v->i];
                if (v->flags & 1) { p->mvx = v->mvx; p->mvy = v->mvy; }
                if (v->flags & 2) { p->mx = v->mx; p->my = v->my; }
                if (v->flags & 4) p->fire = v->fire;
                if (v->flags & 8) p->repel = v->repel;
                if (p->ent >= 0 && (v->flags & 16)) {
                    int s = v->stat - 1;
                    if (p->stats[s] < p->stat_lim[s]) { p->stats[s]++; player_calc_stats(&e, p); }
                }
                if (p->ent >= 0 && (v->flags & 32)) player_set_tank(&e, p, v->upg);
            }
            diep_tick(&e);
            printf("{\"t\": %d, \"rows\": [", t);
            int first = 1;
            for (int id = 0; id <= e.last_id; id++) {
                Ent *x = &e.ents[id];
                if (x->kind == K_NONE) continue;
                int ref = ent_ref(e.ents, id);
                int key = -1;
                for (int k = 0; k < nkeys; k++) if (key_ref[k] == ref) { key = k; break; }
                if (key < 0) { key = nkeys; key_ref[nkeys++] = ref; }
                printf("%s[%d, %d, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %d]", first ? "" : ", ", key, x->kind, x->x, x->y,
                       x->vx, x->vy, x->health, x->size, x->death_frame >= 0);
                first = 0;
            }
            printf("], \"players\": [");
            for (int pi = 0; pi < e.n_players; pi++) {
                Player *p = &e.players[pi];
                printf("%s[%.6f, %d, [", pi ? ", " : "", p->score, p->level);
                /* world angles of the tank's auto turrets while it is alive */
                if (p->ent >= 0 && e.ents[p->ent].death_frame < 0)
                    for (int k = 0; k < tdef(p->tank)->n_auto; k++) printf("%s%.6f", k ? ", " : "", e.turrets[pi][k].angle);
                printf("]]");
            }
            printf("]}\n");
        }
        free(keys);
        free(key_ref);
        diep_free(&e);
    }
    return 0;
}
