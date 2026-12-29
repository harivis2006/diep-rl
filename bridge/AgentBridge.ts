/*
 * diep-rl agent bridge for diepcustom.
 *
 * Spawns policy-controlled tanks inside a diepcustom game. Every few ticks it
 * sends the raw game state to the diep-rl app (POST /api/bridge/act), which
 * builds the observations, runs the policy and returns one action per agent.
 * The actions are applied through the same Inputs object a human client uses:
 * movement direction, mouse position, left and right click, stat and tank upgrades.
 *
 * Installed into a diepcustom checkout by bridge/install.py (copied to
 * src/AgentBridge.ts and attached in src/index.ts). This file is written for
 * diep-rl and is licensed AGPL-3.0, the same licence as diepcustom.
 *
 * Environment variables:
 *   DIEPRL_AGENTS   number of agent tanks (default 4, 0 disables the bridge)
 *   DIEPRL_URL      policy endpoint (default http://127.0.0.1:8000/api/bridge/act)
 *   DIEPRL_RUN      run id whose policy to use (default: the app's most recent run with a checkpoint)
 *   DIEPRL_CKPT     checkpoint file inside the run (default policy.pt)
 *   DIEPRL_FRAMESKIP ticks per decision (default 4, as in training)
 */
import GameServer from "./Game";
import TankBody from "./Entity/Tank/TankBody";
import ObjectEntity from "./Entity/Object";
import AbstractShape from "./Entity/Shape/AbstractShape";
import Bullet from "./Entity/Tank/Projectile/Bullet";
import Trap from "./Entity/Tank/Projectile/Trap";
import Drone from "./Entity/Tank/Projectile/Drone";
import { Swarm } from "./Entity/Tank/Projectile/Swarm";
import NecromancerSquare from "./Entity/Tank/Projectile/NecromancerSquare";
import Minion from "./Entity/Tank/Projectile/Minion";
import Rocket from "./Entity/Tank/Projectile/Rocket";
import Skimmer from "./Entity/Tank/Projectile/Skimmer";
import { CameraEntity } from "./Native/Camera";
import { Inputs } from "./Entity/AI";
import { Entity } from "./Native/Entity";
import { getTankById } from "./Const/TankDefinitions";
import { Tank } from "./Const/Enums";

const N_AGENTS = parseInt(process.env.DIEPRL_AGENTS || "4");
const URL_ACT = process.env.DIEPRL_URL || "http://127.0.0.1:8000/api/bridge/act";
const FRAMESKIP = parseInt(process.env.DIEPRL_FRAMESKIP || "4");
const MOVE_DX = [0, 1, Math.SQRT1_2, 0, -Math.SQRT1_2, -1, -Math.SQRT1_2, 0, Math.SQRT1_2];
const MOVE_DY = [0, 0, Math.SQRT1_2, 1, Math.SQRT1_2, 0, -Math.SQRT1_2, -1, -Math.SQRT1_2];
const AIM_DISTS = [150, 400, 800, 1500];
const N_AIM = 32;             // aim actions 0..31 are fixed directions; higher ones follow an entity the server names
const VIEW_HALF_W = 960, VIEW_HALF_H = 540;   // half the 16:9 screen, before the tank's field of view
const SHAPE_IDS: Record<string, number> = { square: 0, triangle: 1, pentagon: 2, alphaPentagon: 3 };

interface Agent {
    name: string;
    camera: CameraEntity | null;
    tank: TankBody | null;
    inputs: Inputs;
    action: number[];            // move, aim, aim_dist, fire, repel
    aimAt: any;                  // entity an aim-at-target action follows until the next decision, or null
    aimHash: number;             // its hash when it was picked: ids are reused, and a deleted entity has hash 0
    leadSpeed: number;           // bullet speed to lead it by; 0 points straight at it
    mouse: { x: number, y: number };
    kills: number;
    respawnLevel: number;
    lastLevel: number;
    spawnTick: number;
}

export function attach(game: GameServer) {
    if (!(N_AGENTS > 0)) return;
    const agents: Agent[] = [];
    for (let i = 0; i < N_AGENTS; i++) {
        agents.push({ name: `agent ${i + 1}`, camera: null, tank: null, inputs: new Inputs(), action: [0, 0, 0, 0, 0],
                      aimAt: null, aimHash: 0, leadSpeed: 0, mouse: { x: 0, y: 0 }, kills: 0, respawnLevel: 1, lastLevel: 1, spawnTick: 0 });
    }
    let pending = false;
    let warned = 0;

    function spawn(a: Agent) {
        const camera = new CameraEntity(game);
        camera.cameraData.values.level = 1;
        a.inputs = new Inputs();
        const tank = new TankBody(game, camera, a.inputs);
        camera.cameraData.player = tank;
        camera.relationsData.owner = camera.relationsData.parent = tank;
        tank.setTank(Tank.Basic);
        tank.nameData.values.name = a.name;
        camera.setLevel(a.respawnLevel);
        const { x, y } = game.arena.findPlayerSpawnLocation();
        tank.positionData.values.x = x;
        tank.positionData.values.y = y;
        const onKill = tank.onKill.bind(tank);
        tank.onKill = (entity: any, weapon: any) => {
            if (TankBody.isTank(entity) && entity !== tank) a.kills += 1;
            onKill(entity, weapon);
        };
        a.camera = camera; a.tank = tank; a.kills = 0; a.action = [0, 0, 0, 0, 0]; a.spawnTick = game.tick;
        a.aimAt = null; a.mouse = { x, y };
    }

    function kindOf(e: any): number {
        if (TankBody.isTank(e)) return 1;
        if (AbstractShape.isShape(e)) return 5;
        if (e instanceof Swarm) return 6;
        if (e instanceof NecromancerSquare) return 7;
        if (e instanceof Minion) return 8;
        if (e instanceof Rocket) return 9;
        if (e instanceof Skimmer) return 10;
        if (e instanceof Trap) return 3;
        if (e instanceof Drone) return 4;
        if (e instanceof Bullet) return 2;
        return 0;
    }

    function shapeOf(e: any): number {
        if (e.arenaMobID === "crasher") return e.physicsData.values.size > 30 ? 5 : 4;
        return SHAPE_IDS[e.arenaMobID as string] ?? 0;
    }

    /** Raw state tables in the layout of diepsim's vec_export_state. */
    function snapshot() {
        const tanks: TankBody[] = [];
        for (const a of agents) if (a.tank) tanks.push(a.tank);
        const inner = game.entities.inner;
        for (let id = 0; id <= game.entities.lastId; id++) {
            const e = inner[id] as any;
            if (e && e.hash !== 0 && TankBody.isTank(e) && !tanks.includes(e)) tanks.push(e);
        }
        const playerIndex = new Map<any, number>();
        const players: number[][] = [];
        const addPlayer = (tank: TankBody | null, a: Agent | null) => {
            const row = new Array(48).fill(0);
            row[0] = 1; row[1] = a ? 1 : 0; row[3] = -1;
            if (tank && Entity.exists(tank) && !tank.deletionAnimation) {
                const cam = tank.cameraEntity.cameraData.values;
                const def = tank.definition;
                playerIndex.set(tank, players.length);
                row[3] = tank.id; row[4] = tank.currentTank as number; row[5] = cam.level; row[6] = cam.score;
                row[7] = cam.statsAvailable;
                for (let s = 0; s < 8; s++) { row[8 + s] = cam.statLevels.values[s]; row[16 + s] = cam.statLimits.values[s]; }
                row[24] = cam.movementSpeed; row[25] = tank.reloadTime; row[26] = cam.FOV; row[27] = tank.scaleFactor;
                row[28] = tank.inputs.mouse.x; row[29] = tank.inputs.mouse.y;
                row[32] = cam.cameraX; row[33] = cam.cameraY;
                row[35] = a ? a.kills : 0; row[36] = game.tick - cam.spawnTick;
                const b0 = tank.barrels[0];
                if (b0) { row[37] = b0.shootCycle.pos; row[38] = tank.reloadTime * b0.definition.reload; }
                let nd = 0, md = 0;
                for (const b of tank.barrels) {
                    if (b.definition.bullet.type === "drone") { nd += b.droneCount; md += b.definition.droneCount ?? 0; }
                }
                row[39] = nd; row[40] = md; row[41] = cam.spawnTick;
            }
            players.push(row);
        };
        agents.forEach((a) => addPlayer(a.tank, a));
        for (const t of tanks) if (!playerIndex.has(t)) addPlayer(t, null);

        const ents: number[][] = [];
        for (let id = 0; id <= game.entities.lastId; id++) {
            const obj = inner[id];
            if (!obj || obj.hash === 0 || !ObjectEntity.isObject(obj) || !obj.isPhysical || obj.isChild) continue;
            const e: any = obj;
            const kind = kindOf(e);
            if (!kind) continue;
            const p = e.positionData.values, ph = e.physicsData.values;
            let owner: any = e;
            if (kind !== 1 && kind !== 5) owner = e.tank && e.tank.rootParent ? e.tank.rootParent : e.relationsData.values.owner;
            const pl = playerIndex.has(owner) ? playerIndex.get(owner)! : -1;
            const team = e.relationsData.values.team ? e.relationsData.values.team.id : -1;
            ents.push([id, 0, kind, kind === 5 ? shapeOf(e) : 0, ph.sides, pl, team, p.x, p.y, e.velocity.x, e.velocity.y,
                p.angle, ph.size, e.healthData ? e.healthData.values.health : 1, e.healthData ? e.healthData.values.maxHealth : 1,
                e.damagePerTick ?? 0, e.styleData.values.opacity, e.deletionAnimation ? e.deletionAnimation.frame : -1,
                kind === 1 && e.damageReduction === 0 ? 1 : 0, e.isShiny ? 1 : 0, e.lastDamageTick ?? -1]);
        }
        return { tick: game.tick, half: game.arena.arenaData.values.rightX, n_agents: agents.length, ents, players,
                 run: process.env.DIEPRL_RUN || null, checkpoint: process.env.DIEPRL_CKPT || null };
    }

    /** Move the mouse as the simulator does (aim_follow in src/diep.h): to where a bullet fired now would meet
     *  the followed entity. If it is gone, dying, invisible or off the screen the mouse stays where it was. */
    function follow(a: Agent, tank: TankBody) {
        const e = a.aimAt;
        if (!e || e.hash === 0 || e.hash !== a.aimHash || e.deletionAnimation || e.styleData.values.opacity <= 0) return;
        const cam = a.camera!.cameraData.values, p = e.positionData.values, me = tank.positionData.values;
        const size = e.physicsData.values.size;
        if (Math.abs(p.x - cam.cameraX) - size > VIEW_HALF_W / cam.FOV || Math.abs(p.y - cam.cameraY) - size > VIEW_HALF_H / cam.FOV) return;
        let x = p.x, y = p.y;
        for (let i = 0; i < 2 && a.leadSpeed > 0; i++) {
            const ticks = Math.hypot(x - me.x, y - me.y) / a.leadSpeed;
            x = p.x + e.velocity.x * ticks;
            y = p.y + e.velocity.y * ticks;
        }
        a.mouse = { x, y };
    }

    function applyDecision(a: Agent, d: any, seen: Map<number, [any, number]>) {
        a.action = [d.move | 0, d.aim | 0, d.aim_dist | 0, d.fire ? 1 : 0, d.repel ? 1 : 0];
        [a.aimAt, a.aimHash] = seen.get(d.aim_id) ?? [null, 0];
        a.leadSpeed = d.lead_speed || 0;
        const tank = a.tank, camera = a.camera;
        if (!tank || !camera || !Entity.exists(tank) || tank.deletionAnimation) return;
        const cam = camera.cameraData;
        if (d.stat >= 0 && d.stat < 8 && cam.values.statsAvailable > 0 &&
            cam.values.statLevels.values[d.stat] < cam.values.statLimits.values[d.stat]) {
            camera.addStat(d.stat, 1);
            cam.statsAvailable -= 1;
        }
        if (d.upgrade_to >= 0) {
            const def = getTankById(tank.currentTank), to = getTankById(d.upgrade_to);
            if (def && to && def.upgrades.includes(d.upgrade_to) && to.levelRequirement <= cam.values.level) tank.setTank(d.upgrade_to);
        }
    }

    async function decide() {
        pending = true;
        try {
            const state = snapshot();
            // the reply names entities by id; remember which entity each id meant when the state was sent
            const seen = new Map<number, [any, number]>();
            for (const [id] of state.ents) { const e = game.entities.inner[id] as any; seen.set(id, [e, e.hash]); }
            const res = await fetch(URL_ACT, { method: "POST", headers: { "Content-Type": "application/json" },
                                              body: JSON.stringify(state) });
            if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
            const out: any = await res.json();
            out.actions.forEach((d: any, i: number) => { if (agents[i]) applyDecision(agents[i], d, seen); });
        } catch (err) {
            if (warned++ % 250 === 0) console.log(`[diep-rl] policy server not answering at ${URL_ACT}: ${err}`);
        } finally {
            pending = false;
        }
    }

    function preTick() {
        for (const a of agents) {
            const alive = a.tank && Entity.exists(a.tank) && !a.tank.deletionAnimation;
            if (alive) {
                a.lastLevel = a.camera!.cameraData.values.level;
            } else if (!a.tank || !Entity.exists(a.tank)) {
                // the body is gone: respawn with the game's level rule
                if (a.tank) a.respawnLevel = Math.min(Math.max(a.lastLevel - 1, 1), Math.floor(Math.sqrt(a.lastLevel) * 3.2796));
                a.tank = null; a.camera = null;
                spawn(a);
                continue;
            } else continue;
            const tank = a.tank!, [mv, aim, dist, fire, repel] = a.action;
            if (aim >= N_AIM) {
                follow(a, tank);
            } else {
                const ang = aim * (2 * Math.PI / N_AIM), r = AIM_DISTS[dist] ?? 400;
                a.mouse = { x: tank.positionData.values.x + Math.cos(ang) * r, y: tank.positionData.values.y + Math.sin(ang) * r };
            }
            a.inputs.movement.set({ x: MOVE_DX[mv] ?? 0, y: MOVE_DY[mv] ?? 0 });
            a.inputs.mouse.set(a.mouse);
            a.inputs.flags = (fire ? 1 : 0) | (repel ? 128 : 0);
        }
        if (game.tick % FRAMESKIP === 0 && !pending) decide();
    }

    // Run just before entities are ticked: the collision grid is filled by then, which
    // spawning needs. The entity manager is replaced when a game restarts, so re-hook it.
    const g = game as any;
    const hookEntities = () => {
        const em = g.entities;
        if (em.__dieprl) return;
        const tick = em.tick.bind(em);
        em.tick = (t: number) => { preTick(); tick(t); };
        em.__dieprl = true;
    };
    const tickLoop = g.tickLoop.bind(game);
    g.tickLoop = () => { hookEntities(); tickLoop(); };

    // show agents on the leaderboard next to human players
    const arena = game.arena as any;
    const getAlive = arena.getAlivePlayers.bind(arena);
    arena.getAlivePlayers = () => {
        const out = getAlive();
        for (const a of agents) if (a.tank && Entity.exists(a.tank) && !out.includes(a.tank)) out.push(a.tank);
        return out;
    };
    console.log(`[diep-rl] agent bridge attached to ${game.name}: ${N_AGENTS} agents, policy server ${URL_ACT}`);
}
