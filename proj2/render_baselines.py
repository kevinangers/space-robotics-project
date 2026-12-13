"""Replay the primary benchmark. Run with 'sim' then 'render' (optional episode IDs and --touchdown-only or --rebound-aware)."""
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw
from env import BennuHopEnv, EnvConfig, TEST_SITES
from terrain import TerrainPatch
import render_p2 as R
import hud

ROOT = Path(R.OUT)
ORIGINAL = ROOT / "baseline_replays"
TOUCHDOWN = "--touchdown-only" in sys.argv
REBOUND = "--rebound-aware" in sys.argv
if REBOUND and TOUCHDOWN:
    raise ValueError("Choose one stabilization mode")
OUT = ROOT / "rebound_replays" if REBOUND else ROOT / "touchdown_replays" if TOUCHDOWN else ORIGINAL
OUT.mkdir(exist_ok=True)
BENCH = ROOT / "mission_eval" / "primary" / "baseline.npz"
CASES = [12, 2, 38, 25, 35]


def simulate(number):
    d = np.load(BENCH)
    i = number - 1
    draw, worker = divmod(i, int(d["workers"]))
    rng = np.random.default_rng(int(d["seed"]) + 1000 * worker)
    seed = int(rng.integers(1 << 60, size=draw+1)[-1])
    env = BennuHopEnv(EnvConfig(sites=tuple(TEST_SITES), touchdown_only=TOUCHDOWN, rebound_aware=REBOUND))
    env.reset(seed=seed, blocked=bool(d["blocked"][i]))
    np.testing.assert_allclose([env.start, env.goal], [d["start"][i], d["goal"][i]], atol=1e-7)
    hops = []
    while True:
        _, _, done, info = env.step(env.baseline_action())
        hops.append(env.last_result)
        if not (TOUCHDOWN or REBOUND):
            np.testing.assert_allclose(info["distance"], d["trace"][i,len(hops)-1], atol=1e-6)
        if done:
            break
    if TOUCHDOWN or REBOUND:
        original = np.load(ORIGINAL / f"trace_{number}.npz")
        impact = hops[0].first_contact
        np.testing.assert_allclose(impact, original["run_td"][0, 0], atol=1e-6)
        for key in ("t", "r", "q", "ws"):
            new = getattr(hops[0], "wheel_speed" if key == "ws" else key)
            before = hops[0].t <= impact
            np.testing.assert_allclose(new[before], original["run_"+key][:before.sum()], atol=1e-8)
        print("Matched initial launch through contact", number, impact)
    else:
        assert info["outcome"] == d["outcome"][i] and info["success"] == d["success"][i]
        assert len(hops) == d["hops"][i] and sum(h.n_bounces for h in hops) == d["bounces"][i]
        np.testing.assert_allclose(env.elapsed, d["sim_time"][i], atol=1e-5)
    patch = env.sim.patch
    patch.save(OUT / f"patch_{number}.npz")
    saved = dict(goal=env.goal, start=env.start, outcome=info["outcome"], blocked=env.goal_blocked)
    R.pack("run", hops, saved)
    saved["cutoff"] = saved["run_hop_start"] + [h.first_contact for h in hops]
    if REBOUND:
        events = [(start+t, mode, gap, since) for start, h in zip(saved["run_hop_start"], hops)
                  for t, mode, gap, since in h.guidance]
        assert all(gap >= 0.02 and since >= 2 for _, mode, gap, since in events if mode == "rebound")
        saved["event_time"], saved["mode"], saved["gap"], saved["since"] = map(np.asarray, zip(*events))
    np.savez_compressed(OUT / f"trace_{number}.npz", **saved)
    local = patch.to_local(saved["run_r"])
    print(number, info["outcome"], info["distance"], env.elapsed, 'start',env.start,'goal',env.goal,
          'span',np.ptp(local,axis=0),'final contacts', hops[-1].contact[-1], 'touchdowns', saved['run_td'][:,0])


class Replay(R.View):
    def setup(self, number, saved):
        self.number = number
        if REBOUND:
            idx = np.searchsorted(saved["event_time"], self.times, side="right") - 1
            self.modes = saved["mode"][idx]
        self.cutoff = saved["cutoff"] if TOUCHDOWN else None
        self.route = "OBSTRUCTED" if saved["blocked"] else "CLEAR"
        self.result = str(saved["outcome"])
        self.forward = self.goal - self.local[0,:2]
        self.forward /= np.linalg.norm(self.forward)
        self.side = self.forward[::-1] * [-1, 1]
        xy = np.vstack([self.local[:,:2],self.goal]) @ np.stack([self.forward,-self.side]).T
        self.plan = (xy - (xy.min(0)+xy.max(0))/2) * (150/(np.ptp(xy,axis=0).max()+0.42))
        self.plan += [1163,177]
        self.radius = 0.15 * 150/(np.ptp(xy,axis=0).max()+0.42)

    def camera(self, i):
        p = self.cam_targets[i]
        # Track from the side, keeping the initial goal direction screen-right.
        progress = i/(len(self.times)-1)
        wide = max(0,1-progress*5)**2
        xy = self.local[i,:2]
        lead = np.clip((self.goal-xy) @ self.forward, -0.45, 0.45)
        target = p + self.patch.frame @ np.r_[self.forward*(0.45*lead+0.35*wide),0.025]
        offset = -self.side*(1.16+wide*0.7)
        zoom = (0.8 + 0.2*wide) if TOUCHDOWN or REBOUND else 1.
        return target+self.patch.frame @ np.r_[offset,1.28+0.68*wide]*zoom, target

    def draw_hud(self, img, i):
        t = self.times[i]
        end = i == len(self.times)-1
        hop = np.searchsorted(self.hop_start,t,side="right")
        count = np.searchsorted(self.td[:,0], t, side="right")
        distance = np.linalg.norm(self.local[i,:2]-self.goal)
        green, blue, amber = hud.GOAL, (112,209,255), (255,180,92)
        title = f"BENNU   /   CLASSICAL BASELINE   /   {self.number:02d}"
        if TOUCHDOWN:
            title = f"BENNU   /   TOUCHDOWN CONTROL   /   {self.number:02d}"
        if REBOUND:
            title = f"BENNU   /   REBOUND-AWARE CONTROL   /   {self.number:02d}"
        state = f"{self.route}   •   TIME LAPSE"
        color = blue
        if end:
            state = {"left_patch":"FAILURE   /   LEFT PATCH", "timeout":"FAILURE   /   TIMEOUT", "settled":"SUCCESS   /   SETTLED", "budget":"FAILURE   /   HOPS EXHAUSTED",
                     "deadline":"FAILURE   /   TIME EXPIRED"}[self.result]
            color = green if self.result == "settled" else amber
        d = ImageDraw.Draw(img)
        hud.shade(img,(0,0,self.w,60),0.82)
        d.text((28,30),title,font=hud.TITLE,fill=hud.WHITE,anchor="lm")
        d.text((1252,30),state,font=hud.TITLE,fill=color,anchor="rm")
        if TOUCHDOWN:
            passive = t >= self.cutoff[hop-1]
            hud.shade(img,(24,78,342,124),0.76)
            d.text((40,101),"PASSIVE AFTER CONTACT" if passive else "TOUCHDOWN GUIDANCE",
                   fill=amber if passive else blue,font=hud.BODY,anchor="lm")
        if REBOUND:
            label, tint = {"launch": ("LAUNCH GUIDANCE", blue),
                           "passive": ("PASSIVE", amber),
                           "rebound": ("REBOUND GUIDANCE", (114, 238, 207))}[self.modes[i]]
            hud.shade(img,(24,78,318,125),0.78)
            d.ellipse((40,96,51,107),fill=tint)
            d.text((66,101),label,fill=tint,font=hud.BODY,anchor="lm")
        hud.shade(img,(1066,78,1260,276),0.7)
        d.line([tuple(pt) for pt in self.plan[:i+1]],fill=blue,width=3)
        x,y=self.plan[0]
        d.rectangle((x-4,y-4,x+4,y+4),fill="white")
        x,y=self.plan[-1]
        r=self.radius
        d.ellipse((x-r,y-r,x+r,y+r),outline=green,width=3)
        x,y=self.plan[i]
        d.ellipse((x-5,y-5,x+5,y+5),fill=amber,outline="black")
        hud.shade(img,(0,638,1280,720),0.84)
        d.rectangle((0,638,1280*t/2700,641),fill=color)
        left=max(0,int(np.ceil(2700-t-1e-6)))
        entries=[(28,"HOP",f"{hop} / 6"),(210,"TOUCHDOWNS",str(count)),
                 (451,"TIME LEFT",f"{left//60:02d}:{left%60:02d}"),
                 (706,"GOAL DISTANCE",f"{100*distance:.1f} cm"),(1002,"REQUIREMENT","Settled < 15 cm")]
        for x,label,value in entries:
            d.text((x,661),label,font=hud.SMALL,fill=hud.LABEL,anchor="lm")
            d.text((x,692),value,font=hud.TITLE,fill=green if x==1002 else hud.WHITE,anchor="lm")
        if end and self.result=="deadline" and distance<0.15:
            hud.shade(img,(25,552,585,610),0.78)
            d.text((44,581),"Inside goal radius, still moving at cutoff",font=hud.BODY,fill=amber,anchor="lm")


def render(number):
    R.FPS = 24
    R.HOLD_SECONDS = 2.5
    patch = TerrainPatch.load(OUT / f"patch_{number}.npz")
    saved = np.load(OUT / f"trace_{number}.npz")
    model = R.build_model(patch,1280,720)
    model.vis.headlight.ambient[:] = 0.18
    model.vis.headlight.diffuse[:] = 0.24
    run = tuple(saved["run_"+k] for k in ("t","r","q"))
    n = 24 * min(26, 10+3*len(saved["run_hop_start"]))
    if TOUCHDOWN or REBOUND:
        n = 24 * (14 if number == 12 else 27)
    times = R.frame_times([run],n)
    if len(times)<240:
        times=np.interp(np.linspace(0,1,240),np.linspace(0,1,len(times)),times)
    times=np.r_[np.zeros(15),times]
    view=Replay(model,patch,saved,"run",times,1280,720,(0.36,0.80,1),"Baseline",goal=saved["goal"])
    view.setup(number,saved)
    try:
        R.write_video(str(OUT / f"baseline_{number:02d}.mp4"),view.render,len(times),False)
    finally:
        view.renderer.close()


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as scratch:
        R.OUT=scratch
        R.FARFIELD=str(Path(scratch)/"farfield.stl")
        for number in [int(x) for x in sys.argv[2:] if not x.startswith("--")] or CASES:
            {"sim": simulate, "render":render}[sys.argv[1]](number)
