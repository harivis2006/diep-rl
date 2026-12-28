"""Copy a trained policy's behaviour into a new, usually larger, network.

The new network (the student) learns to output the same action probabilities and value as the
trained one (the teacher) on the observations of a curriculum phase. Training it with PPO from
scratch would take billions of steps to get back to the teacher's level; this takes minutes.

The games are played by a mix of the two: at first the teacher picks the learners' actions;
later the student picks a growing share of them, so the student also learns what the teacher
would do in the situations its own mistakes lead to (DAgger). Opponents are the teacher and any --pool-fixed.

With --teacher-small, a second teacher is copied in the small crowded arenas, and --init continues from an
existing student.

    PYTHONPATH=python python python/distill.py --teacher runs/branch-A/policy.pt --size large \\
        --out runs/large-distilled.pt --device cuda --agents 4096 --threads 16
"""
import argparse
import os
import time

import numpy as np
import torch

import diepsim as ds
from diepsim import curriculum as cur
from diepsim.policy import SIZES, Policy, act, load_policy, masked_logits


def head_kls(t_logits, s_logits, masks):
    """KL(teacher || student) for each action head, averaged over rows."""
    t = masked_logits([l.float() for l in t_logits], masks)
    s = masked_logits([l.float() for l in s_logits], masks)
    out = []
    for tl, sl in zip(t, s):
        tlp, slp = torch.log_softmax(tl, -1), torch.log_softmax(sl, -1)
        out.append((tlp.exp() * (tlp - slp)).sum(-1).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher-small", default=None, help="teacher for the small free-for-all arenas")
    ap.add_argument("--init", default=None, help="start the student from these weights instead of a new network of --size")
    ap.add_argument("--size", default="large", choices=list(SIZES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="D-builds", choices=list(cur.PHASES))
    ap.add_argument("--steps", type=int, default=60_000_000, help="environment steps of data to learn from")
    ap.add_argument("--student-share", type=float, default=0.75, help="share of actions the student picks by the end")
    ap.add_argument("--teacher-temp", type=float, default=1.0, help="copy the teachers at this temperature: below 1, less random")
    ap.add_argument("--pool-fixed", default="", help="comma-separated policy files that also play as opponents, besides the teacher")
    ap.add_argument("--agents", type=int, default=768)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatches", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    teacher = load_policy(args.teacher, dev)
    small = load_policy(args.teacher_small, dev) if args.teacher_small else None
    for p in [*teacher.parameters(), *(small.parameters() if small else [])]:
        p.requires_grad_(False)
    student = load_policy(args.init, dev) if args.init else Policy(**SIZES[args.size]).to(dev)
    student.kill_cap.copy_(teacher.kill_cap)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr, eps=1e-5)
    n_t = sum(p.numel() for p in teacher.parameters())
    n_s = sum(p.numel() for p in student.parameters())
    print(f"teacher {n_t:,} params -> student ({args.size}) {n_s:,} params")

    env = cur.MultiEnv(args.phase, agents=args.agents, threads=args.threads, seed=args.seed)
    fixed = [f for f in args.pool_fixed.split(",") if f]
    pool = cur.OpponentPool(1, 1 + len(fixed), args.seed, device=dev, fixed=fixed)
    pool.add(0, teacher.state_dict())
    N, T = len(env.learner_rows), args.horizon
    L = torch.from_numpy(env.learner_rows).to(dev)
    PR = torch.from_numpy(env.past_rows).to(dev)
    PA = torch.from_numpy(env.past_arena).to(dev)
    act_all = torch.zeros((env.n_rows, ds.N_HEADS), dtype=torch.long, device=dev)
    obs_buf = torch.zeros((T, N, ds.OBS_SIZE), device=dev)
    mask_buf = torch.zeros((T, N, ds.MASK_SIZE), dtype=torch.uint8, device=dev)
    obs_np, mask_np = env.reset()

    in_small = np.zeros(env.n_rows, dtype=bool)          # learners that copy the second teacher
    for p in env.parts:
        in_small[p["lo"]:p["hi"]] = small is not None and p["group"] == "small_ffa"
    in_small = torch.from_numpy(in_small[env.learner_rows]).to(dev)
    small_flat = in_small.repeat(T)

    def teach(o, sel):
        """Logits and value of each row's own teacher."""
        logits, value = teacher(o)
        if small is not None:
            l2, v2 = small(o)
            logits = [torch.where(sel.unsqueeze(1), b, a) for a, b in zip(logits, l2)]
            value = torch.where(sel, v2, value)
        return [l.float() / args.teacher_temp for l in logits], value

    def pick(logits, masks):
        lps = [torch.log_softmax(l.float(), -1) for l in masked_logits(logits, masks)]
        return torch.stack([(lp - torch.log(-torch.log(torch.rand_like(lp).clamp_min(1e-20)))).argmax(-1) for lp in lps], 1)

    steps, it, t0 = 0, 0, time.time()
    while steps < args.steps:
        it += 1
        share = args.student_share * min(1.0, steps / (0.5 * args.steps))   # ramps up over the first half
        student.eval()
        for t in range(T):
            obs_all = torch.from_numpy(obs_np).to(dev)
            masks_all = torch.from_numpy(mask_np).to(dev)
            obs, masks = obs_all[L], masks_all[L]
            with torch.no_grad():
                a_t = pick(teach(obs, in_small)[0], masks)
                a_s, _, _, _ = act(student, obs, masks)
            use_s = (torch.rand(N, device=dev) < share).unsqueeze(1)
            act_all[L] = torch.where(use_s, a_s, a_t)
            obs_buf[t], mask_buf[t] = obs, masks
            pool.act_t(obs_all, masks_all, PR, PA, act_all)
            obs_np, _, _, _, mask_np = env.step(act_all.cpu().numpy().astype(np.int32))
        steps += T * N

        student.train()
        for g in opt.param_groups:                       # the learning rate falls to a tenth by the end
            g["lr"] = args.lr * max(0.1, 1 - steps / args.steps)
        flat_obs, flat_mask = obs_buf.reshape(T * N, -1), mask_buf.reshape(T * N, -1)
        mb = T * N // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(T * N, device=dev)
            for k in range(args.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                o, m = flat_obs[idx], flat_mask[idx]
                with torch.no_grad():
                    t_logits, t_value = teach(o, small_flat[idx])
                s_logits, s_value = student(o)
                kls = head_kls(t_logits, s_logits, m)
                v_loss = ((s_value.float() - t_value.float()) ** 2).mean()
                loss = sum(kls) + args.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
        if it % 10 == 0 or steps >= args.steps:
            kl_txt = " ".join(f"{float(x.detach()):.4f}" for x in kls)
            print(f"{steps / 1e6:7.1f}M steps  {steps / (time.time() - t0):8,.0f}/s  student acts {share:.0%}  "
                  f"KL total {float(sum(kls).detach()):.4f} [{kl_txt}]  value MSE {float(v_loss.detach()):.4f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(student.state_dict(), args.out)
    print(f"saved {args.out}")
    env.close()


if __name__ == "__main__":
    main()
