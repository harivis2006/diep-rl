/*
 * Reference trace: runs parity scenarios through the diepcustom server code
 * (imported from a local checkout, not vendored) and prints per-tick entity
 * states as JSON lines. Math.random is pinned to 0.5 so the run is deterministic.
 *
 * usage: npx tsx parity/trace_ref.ts <diepcustom/src> <scenarios.json>
 */
import * as fs from "fs";
import * as path from "path";

Math.random = () => 0.5;

// Client.ts imports `bannedClients` from the server entry point, which would
// start a web server; resolve that import to a stub instead.
const Module = require("module");
const origResolve = Module._resolveFilename;
Module._resolveFilename = function (request: string, parent: any, ...rest: any[]) {
    if (request === "." && parent?.filename?.endsWith(path.join("src", "Client.ts")))
        return path.join(__dirname, "index_stub.js");
    return origResolve.call(this, request, parent, ...rest);
};

// entity kind numbers as in src/diep.h (K_*)
const PROJECTILE_KINDS: Record<string, number> = {
    Bullet: 2, Trap: 3, Drone: 4, Swarm: 6, NecromancerSquare: 7, Minion: 8, Rocket: 9, Skimmer: 10,
};

const src = path.resolve(process.argv[2]);
const scenarios = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

async function main() {
    const GameServer = (await import(path.join(src, "Game.ts"))).default;
    const FFAArena = (await import(path.join(src, "Gamemodes/FFA.ts"))).default;
    const { CameraEntity } = await import(path.join(src, "Native/Camera.ts"));
    const TankBody = (await import(path.join(src, "Entity/Tank/TankBody.ts"))).default;
    const ObjectEntity = (await import(path.join(src, "Entity/Object.ts"))).default;
    const AbstractShape = (await import(path.join(src, "Entity/Shape/AbstractShape.ts"))).default;
    const Square = (await import(path.join(src, "Entity/Shape/Square.ts"))).default;
    const Triangle = (await import(path.join(src, "Entity/Shape/Triangle.ts"))).default;
    const Pentagon = (await import(path.join(src, "Entity/Shape/Pentagon.ts"))).default;
    const Crasher = (await import(path.join(src, "Entity/Shape/Crasher.ts"))).default;
    const { AI, Inputs } = await import(path.join(src, "Entity/AI.ts"));

    const all: string[] = [];
    for (const sc of scenarios) {
        (AI as any)._aiHashCounter = 0;
        const game = new GameServer(FFAArena, "parity");
        clearInterval((game as any)._tickInterval);
        game.enableAchievements = false;
        game.arena.shapes.tick = () => {};
        game.arena.bossManager = null;

        const tanks: any[] = [];
        const inputs: any[] = [];
        const state: any[] = [];
        for (const td of sc.tanks) {
            const camera = new CameraEntity(game);
            camera.cameraData.values.level = 1;
            const inp = new Inputs();
            const tank = new TankBody(game, camera, inp);
            camera.cameraData.player = tank;
            camera.relationsData.owner = camera.relationsData.parent = tank;
            tank.setTank(td.tank);
            camera.setLevel(td.level);
            (td.stats || []).forEach((n: number, i: number) => { if (n) camera.addStat(i, n); });
            tank.positionData.values.x = td.x;
            tank.positionData.values.y = td.y;
            tanks.push(tank);
            inputs.push(inp);
            state.push({ move: [0, 0], mouse: [td.x + 100, td.y], fire: 0, repel: 0 });
        }
        for (const s of sc.shapes || []) {
            let shape: any;
            if (s.type === "square") shape = new Square(game);
            else if (s.type === "triangle") shape = new Triangle(game);
            else if (s.type === "pentagon") shape = new Pentagon(game);
            else if (s.type === "alpha") shape = new Pentagon(game, true);
            else if (s.type === "crasher_small") shape = new Crasher(game, false);
            else if (s.type === "crasher_large") shape = new Crasher(game, true);
            shape.positionData.values.x = s.x;
            shape.positionData.values.y = s.y;
        }

        const keys = new Map<any, number>();
        const out: string[] = [];
        for (let t = 1; t <= sc.ticks; t++) {
            for (const ev of sc.events.filter((e: any) => e.t === t)) {
                const st = state[ev.i];
                if (ev.move) st.move = ev.move;
                if (ev.mouse) st.mouse = ev.mouse;
                if (ev.fire !== undefined) st.fire = ev.fire;
                if (ev.repel !== undefined) st.repel = ev.repel;
                const tank = tanks[ev.i];
                if (ev.stat) {
                    const cam = tank.cameraEntity;
                    if (cam.cameraData.values.statLevels.values[ev.stat - 1] < cam.cameraData.values.statLimits.values[ev.stat - 1])
                        cam.addStat(ev.stat - 1, 1);
                }
                if (ev.upgrade !== undefined) tank.setTank(ev.upgrade);
            }
            for (let i = 0; i < tanks.length; i++) {
                const st = state[i], inp = inputs[i];
                inp.movement.set({ x: st.move[0], y: st.move[1] });
                inp.mouse.set({ x: st.mouse[0], y: st.mouse[1] });
                inp.flags = (st.fire ? 1 : 0) | (st.repel ? 128 : 0);
            }
            (game as any).tickLoop();
            const rows: any[] = [];
            const inner = game.entities.inner;
            for (let id = 0; id <= game.entities.lastId; id++) {
                const e = inner[id];
                if (!e || e.hash === 0 || !ObjectEntity.isObject(e) || !e.isPhysical || e.isChild) continue;
                let kind = 0;
                if (TankBody.isTank(e)) kind = 1;
                else if (AbstractShape.isShape(e)) kind = 5;
                else kind = PROJECTILE_KINDS[e.constructor.name] || 0;
                if (!kind) continue;
                if (!keys.has(e)) keys.set(e, keys.size);
                const p = e.positionData.values, ph = e.physicsData.values;
                rows.push([keys.get(e), kind, p.x, p.y, e.velocity.x, e.velocity.y,
                    e.healthData ? e.healthData.values.health : 0, ph.size, e.deletionAnimation ? 1 : 0]);
            }
            // third entry: world angles of the tank's auto turrets while it is alive
            const players = tanks.map((tk: any) => [tk.cameraEntity.cameraData.values.score, tk.cameraEntity.cameraData.values.level,
                tk.hash === 0 || tk.deletionAnimation ? [] :
                    tk.children.filter((c: any) => c.constructor.name === "AutoTurret").map((c: any) => c.positionData.values.angle)]);
            out.push(JSON.stringify({ t, rows, players }));
        }
        all.push(JSON.stringify({ scenario: sc.name, ticks: out.length }), ...out);
        game.entities.clear();
    }
    // exit only once stdout has drained; process.exit can truncate piped output
    process.stdout.write(all.join("\n") + "\n", () => process.exit(0));
}

main();
