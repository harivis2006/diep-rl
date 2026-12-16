/* raylib viewer.
 *   viewer play   [arena] [shapes] [bots]   you control player 0 (WASD + mouse, 1-8 stats, U/Y upgrade)
 *   viewer watch  [arena] [shapes] [bots]   watch scripted bots; TAB cycles the followed player
 *   viewer replay <file> [out.png steps]    replay a recorded run (seed + actions); optional headless screenshot
 *   viewer shot   <out.png> [ticks]          headless screenshot after N ticks of bots
 * Keys: TAB follow next, M overview, +/- speed, SPACE pause, F fog-of-view box. */
#include "diep.h"
#include "raylib.h"

static Color team_color(int pi) {
    static const Color pal[] = {{0, 178, 225, 255}, {241, 78, 84, 255}, {191, 127, 245, 255}, {0, 225, 110, 255},
                                {250, 180, 60, 255}, {120, 200, 220, 255}, {230, 120, 180, 255}, {160, 160, 100, 255}};
    return pal[pi % 8];
}

static Color shape_color(int s) {
    switch (s) {
    case SH_SQUARE: return (Color){255, 232, 105, 255};
    case SH_TRIANGLE: return (Color){252, 118, 119, 255};
    case SH_PENTAGON: case SH_ALPHA: return (Color){118, 141, 252, 255};
    default: return (Color){241, 119, 221, 255};
    }
}

static void draw_poly(float x, float y, int sides, float r, float ang, Color c) {
    if (sides <= 1) { DrawCircleV((Vector2){x, y}, r, c); DrawCircleLinesV((Vector2){x, y}, r, ColorBrightness(c, -0.3f)); return; }
    DrawPoly((Vector2){x, y}, sides, r, ang * RAD2DEG, c);
    DrawPolyLinesEx((Vector2){x, y}, sides, r, ang * RAD2DEG, 3, ColorBrightness(c, -0.3f));
}

static void draw_barrel(float x, float y, float ang, float len, float width, Color c) {
    Rectangle r = {x, y, len, width};
    DrawRectanglePro(r, (Vector2){0, width / 2}, ang * RAD2DEG, c);
}

static void draw_world(Env *e, int follow, int show_fov) {
    float h = e->half;
    DrawRectangle((int)-h, (int)-h, (int)(2 * h), (int)(2 * h), (Color){205, 205, 205, 255});
    for (float g = -h; g <= h; g += 25 * 8) {
        DrawLine((int)g, (int)-h, (int)g, (int)h, (Color){195, 195, 195, 255});
        DrawLine((int)-h, (int)g, (int)h, (int)g, (Color){195, 195, 195, 255});
    }
    float nest = h / 10, cz = h / 5;
    DrawRectangleLines((int)-cz, (int)-cz, (int)(2 * cz), (int)(2 * cz), (Color){180, 150, 180, 255});
    DrawRectangle((int)-nest, (int)-nest, (int)(2 * nest), (int)(2 * nest), (Color){190, 190, 205, 255});
    for (int i = 0; i <= e->last_id; i++) {
        Ent *t = &e->ents[i];
        if (t->kind == K_NONE) continue;
        float a = t->death_frame >= 0 ? t->death_frame / 6.0f : t->opacity;
        if (t->kind == K_SHAPE) {
            draw_poly(t->x, t->y, t->sides, t->size, t->angle, Fade(shape_color(t->shape), a));
        } else if (t->kind == K_TANK) {
            Player *p = &e->players[t->player];
            if (a <= 0.02f) a = t->player == follow ? 0.3f : 0;
            const TankDef *d = tdef(p->tank);
            for (int b = 0; b < d->n_barrels; b++) {
                const BarrelDef *bd = bdef(p->tank, b);
                float ang = t->angle + bd->angle;
                float sc = p->scale;
                float ox = -sinf(ang) * bd->offset * sc, oy = cosf(ang) * bd->offset * sc;
                draw_barrel(t->x + ox, t->y + oy, ang, bd->size * sc + bd->distance, bd->width * sc, Fade((Color){153, 153, 153, 255}, a));
            }
            Color c = team_color(t->player);
            if (t->flashing && (e->tick / 3) % 2) c = ColorBrightness(c, 0.4f);
            draw_poly(t->x, t->y, d->sides == 4 ? 4 : 1, t->size, t->angle + (d->sides == 4 ? D_PI / 4 : 0), Fade(c, a));
            if (p->ent == i) {
                /* auto turrets sit on top of the body */
                const BarrelDef *td = turret_def(d);
                for (int k = 0; k < d->n_auto && k < MAX_TURRETS; k++) {
                    float wx, wy, mount, ang = e->turrets[t->player][k].angle;
                    turret_world_pos(e, t, d, t->player, k, &wx, &wy, &mount);
                    draw_barrel(wx, wy, ang, td->size * p->scale, td->width * p->scale, Fade((Color){153, 153, 153, 255}, a));
                    DrawCircleV((Vector2){wx, wy}, TURRET_BASE_SIZE * p->scale, Fade((Color){153, 153, 153, 255}, a));
                }
            }
            if (t->health < t->max_health && t->death_frame < 0) {
                float w = t->size * 2;
                DrawRectangle((int)(t->x - w / 2), (int)(t->y + t->size + 10), (int)w, 8, DARKGRAY);
                DrawRectangle((int)(t->x - w / 2), (int)(t->y + t->size + 10), (int)(w * t->health / t->max_health), 8, (Color){133, 227, 125, 255});
            }
            DrawText(TextFormat("%s L%d", d->name, p->level), (int)(t->x - 60), (int)(t->y - t->size - 34), 22, Fade(BLACK, a));
        } else {
            Color c = Fade(team_color(t->player >= 0 ? t->player : 0), a);
            if (HAS_SUB_BARRELS(t->kind)) {
                /* minions, rockets and skimmers carry barrels */
                const BarrelDef *sd = t->kind == K_MINION ? &MINION_BARREL : t->kind == K_ROCKET ? &ROCKET_BARREL : &SKIMMER_BARREL;
                float sf = t->size / 50.0f, w = t->kind == K_MINION ? sd->width * sf : sd->width;
                draw_barrel(t->x, t->y, t->angle + sd->angle, sd->size * sf, w, Fade((Color){153, 153, 153, 255}, a));
                if (t->kind == K_SKIMMER) draw_barrel(t->x, t->y, t->angle + D_PI, sd->size * sf, w, Fade((Color){153, 153, 153, 255}, a));
            }
            if (t->kind == K_DRONE || t->kind == K_SWARM) draw_poly(t->x, t->y, 3, t->size, t->angle, c);
            else if (t->kind == K_NECRO) draw_poly(t->x, t->y, 4, t->size, t->angle, c);
            else if (t->kind == K_TRAP) draw_poly(t->x, t->y, 3, t->size, t->angle, c);
            else draw_poly(t->x, t->y, 1, t->size, 0, c);
        }
        if (t->kind == K_SHAPE && t->health < t->max_health && t->death_frame < 0) {
            float w = t->size * 2;
            DrawRectangle((int)(t->x - w / 2), (int)(t->y + t->size + 6), (int)(w * t->health / t->max_health), 6, (Color){133, 227, 125, 200});
        }
    }
    if (show_fov && follow >= 0 && e->players[follow].ent >= 0) {
        Player *p = &e->players[follow];
        float hw = VIEW_HALF_W / p->fov, hh = VIEW_HALF_H / p->fov;
        DrawRectangleLinesEx((Rectangle){p->cam_x - hw, p->cam_y - hh, 2 * hw, 2 * hh}, 6, RED);
    }
}

static void draw_hud(Env *e, int follow, int speed, int paused, const char *mode) {
    DrawText(TextFormat("%s  tick %d  (%.1fs)  speed x%d%s", mode, e->tick, e->tick / (float)TPS, speed, paused ? "  PAUSED" : ""), 10, 10, 20, BLACK);
    int order[MAX_PLAYERS], n = 0;
    for (int i = 0; i < e->n_players; i++) if (e->players[i].ent >= 0) order[n++] = i;
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && e->players[order[j]].score > e->players[order[j - 1]].score; j--) { int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t; }
    int sw = GetScreenWidth();
    DrawText("Scoreboard", sw - 260, 10, 20, BLACK);
    for (int k = 0; k < n && k < 10; k++) {
        Player *p = &e->players[order[k]];
        DrawText(TextFormat("%c P%d %-12s %7.0f", order[k] == follow ? '>' : ' ', order[k], tdef(p->tank)->name, p->score), sw - 300, 36 + 22 * k, 18, team_color(order[k]));
    }
    if (follow >= 0 && e->players[follow].ent >= 0) {
        Player *p = &e->players[follow];
        static const char *names[N_STATS] = {"Move Speed", "Reload", "Bullet Dmg", "Bullet Pen", "Bullet Spd", "Body Dmg", "Max Health", "Regen"};
        int y = GetScreenHeight() - 230;
        DrawText(TextFormat("P%d  %s  level %d  score %.0f  points %d  kills %d", follow, tdef(p->tank)->name, p->level, p->score, p->stats_avail, p->kills), 10, y, 20, BLACK);
        for (int s = 0; s < N_STATS; s++)
            DrawText(TextFormat("[%d] %-11s %d/%d", s + 1, names[s], p->stats[s], p->stat_lim[s]), 10, y + 26 + 22 * s, 18, DARKGRAY);
        const TankDef *d = tdef(p->tank);
        int x = 320;
        for (int u = 0; u < d->n_upgrades; u++) {
            const TankDef *ud = tdef(d->upgrades[u]);
            DrawText(TextFormat("%s(L%d)", ud->name, ud->level_req), x, y + 26, 18, ud->level_req <= p->level ? DARKGREEN : GRAY);
            x += MeasureText(TextFormat("%s(L%d)", ud->name, ud->level_req), 18) + 16;
        }
    }
}

static int next_alive(Env *e, int cur) {
    for (int k = 1; k <= e->n_players; k++) {
        int i = (cur + k) % e->n_players;
        if (e->players[i].ent >= 0) return i;
    }
    return cur;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "watch";
    DiepConfig cfg = diep_default_config();
    cfg.max_ticks = 0;
    uint64_t seed = 7;
    FILE *rp = NULL;
    int play = !strcmp(mode, "play"), replay = !strcmp(mode, "replay"), shot = !strcmp(mode, "shot");
    if (replay) {
        if (argc < 3) { fprintf(stderr, "usage: viewer replay <file>\n"); return 1; }
        rp = fopen(argv[2], "rb");
        char magic[8];
        int v2 = 0;  /* version 2 files predate w_hold, the last config field */
        if (!rp || fread(magic, 1, 8, rp) != 8 ||
            (memcmp(magic, "DIEPRPL3", 8) && !(v2 = !memcmp(magic, "DIEPRPL2", 8))) ||
            fread(&seed, sizeof seed, 1, rp) != 1 ||
            fread(&cfg, v2 ? sizeof cfg - sizeof cfg.w_hold : sizeof cfg, 1, rp) != 1) {
            fprintf(stderr, "bad replay file\n");
            return 1;
        }
    } else if (!shot) {
        if (argc > 2) cfg.arena_size = (float)atof(argv[2]);
        if (argc > 3) cfg.n_shapes = atoi(argv[3]);
        if (argc > 4) cfg.n_bots = atoi(argv[4]);
        cfg.n_agents = play ? 1 : 0;
        if (cfg.n_shapes > 1500 || cfg.arena_size > 12000) cfg.max_entities = 8192;
    } else {
        cfg.n_agents = 0; cfg.n_bots = 8;
    }
    Env e;
    if (diep_init(&e, &cfg, seed)) { fprintf(stderr, "bad config\n"); return 1; }
    int na = cfg.n_agents;
    int32_t *actions = calloc((size_t)(na > 0 ? na : 1) * N_HEADS, sizeof(int32_t));
    e.actions = na ? actions : NULL;
    diep_start(&e, seed);

    if (shot || (replay && argc > 4)) SetConfigFlags(FLAG_WINDOW_HIDDEN);
    InitWindow(1600, 900, "diepsim");
    SetTargetFPS(TPS);
    Camera2D cam = {0};
    cam.offset = (Vector2){800, 450};
    int follow = 0, speed = 1, paused = 0, overview = 0, show_fov = 0;
    int shot_frames = 0;
    if (shot) paused = 1;
    int shot_ticks = shot && argc > 3 ? atoi(argv[3]) : 2000;
    /* replay <file> <out.png> <steps>: headless screenshot of a replay */
    const char *replay_shot = replay && argc > 4 ? argv[3] : NULL;
    if (replay_shot) {
        int n = atoi(argv[4]);
        for (int k = 0; k < n; k++) {
            if (fread(actions, sizeof(int32_t), (size_t)na * N_HEADS, rp) != (size_t)na * N_HEADS) break;
            e.actions = actions;
            diep_step(&e);
        }
        paused = 1;
        show_fov = 1;
    }
    if (shot) { while (e.tick < shot_ticks) diep_step(&e); follow = next_alive(&e, 0); show_fov = 1; }
    while (!WindowShouldClose()) {
        if (IsKeyPressed(KEY_TAB)) follow = next_alive(&e, follow);
        if (IsKeyPressed(KEY_M)) overview = !overview;
        if (IsKeyPressed(KEY_F)) show_fov = !show_fov;
        if (IsKeyPressed(KEY_SPACE)) paused = !paused;
        if (IsKeyPressed(KEY_EQUAL) && speed < 64) speed *= 2;
        if (IsKeyPressed(KEY_MINUS) && speed > 1) speed /= 2;
        if (e.players[follow].ent < 0 && !play) follow = next_alive(&e, follow);
        Player *fp = &e.players[follow];
        if (fp->ent >= 0) { cam.target = (Vector2){fp->cam_x, fp->cam_y}; cam.zoom = fp->fov * 1600.0f / 1920.0f * 0.75f; }
        if (overview) { cam.target = (Vector2){0, 0}; cam.zoom = 850.0f / (2 * (e.half + ARENA_PADDING)); }

        if (play && fp->ent >= 0) {
            /* human input becomes player 0's per-tick input */
            int32_t *a = actions;
            int up = IsKeyDown(KEY_W), dn = IsKeyDown(KEY_S), lf = IsKeyDown(KEY_A), rt = IsKeyDown(KEY_D);
            int dx = rt - lf, dy = dn - up;
            static const int dir[3][3] = {{6, 7, 8}, {5, 0, 1}, {4, 3, 2}};
            a[A_MOVE] = dir[dy + 1][dx + 1];
            Vector2 m = GetScreenToWorld2D(GetMousePosition(), cam);
            Ent *t = &e.ents[fp->ent];
            float ang = atan2f(m.y - t->y, m.x - t->x);
            if (ang < 0) ang += D_PI2;
            a[A_AIM] = ((int)lroundf(ang / (D_PI2 / N_AIM))) % N_AIM;
            float dist = hypotf(m.x - t->x, m.y - t->y);
            a[A_AIMDIST] = dist < 275 ? 0 : dist < 600 ? 1 : dist < 1150 ? 2 : 3;
            a[A_FIRE] = IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsKeyDown(KEY_E);
            a[A_REPEL] = IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
            a[A_STAT] = 0;
            for (int s = 0; s < N_STATS; s++) if (IsKeyPressed(KEY_ONE + s)) a[A_STAT] = s + 1;
            a[A_UPG] = 0;
            if (IsKeyPressed(KEY_U)) a[A_UPG] = 1;
            if (IsKeyPressed(KEY_Y)) a[A_UPG] = 2;
            if (IsKeyPressed(KEY_I)) a[A_UPG] = 3;
            if (IsKeyPressed(KEY_O)) a[A_UPG] = 4;
            e.cfg.frameskip = 1;
        }
        if (!paused) {
            for (int k = 0; k < speed; k++) {
                if (replay) {
                    if (fread(actions, sizeof(int32_t), (size_t)na * N_HEADS, rp) != (size_t)na * N_HEADS) { paused = 1; break; }
                    e.actions = actions;
                }
                diep_step(&e);
            }
        }
        BeginDrawing();
        ClearBackground((Color){185, 185, 185, 255});
        BeginMode2D(cam);
        draw_world(&e, follow, show_fov);
        EndMode2D();
        draw_hud(&e, follow, speed, paused, mode);
        EndDrawing();
        if ((shot || replay_shot) && ++shot_frames >= 3) {
            TakeScreenshot(shot ? argv[2] : replay_shot);
            break;
        }
    }
    CloseWindow();
    diep_free(&e);
    return 0;
}
