"""Classical controller on a fixed, deliberately obstructed demo route.
Run python proj2/render_outcrops.py sim render to regenerate the time lapse.
"""
import os
import sys
import numpy as np

import render_p2 as R
from render_hazards import make_env, episode, demo_site

TRACE = os.path.join(R.OUT, "outcrop_trace.npz")
VIDEO = os.path.join(R.OUT, "bennu_outcrops.mp4")


def simulate():
    patch = demo_site()
    env = make_env(patch)
    start, goal = (0.6, 0.9), (2.55, 0.9)
    hops, info = episode(env, start, goal, "baseline_action")
    for hop in hops:
        print(hop.outcome, patch.to_local(hop.final_position), hop.duration, hop.peak_risk)
    print(info)
    store = dict(goal=goal, outcome=info["outcome"], success=info["success"])
    R.pack("run", hops, store)
    np.savez_compressed(TRACE, **store)


if __name__ == "__main__":
    if "sim" in sys.argv:
        simulate()


class OutcropView(R.View):
    def camera(self, i):
        # Pull back at launch to establish the route. Keep the camera on
        # the open side of the ridge and rise for the crossing.
        phase = i / (len(self.times) - 1)
        wide = max(0, 1 - 6 * phase)**2
        target = self.cam_targets[i]
        aim = target + self.patch.frame @ [0.83 * wide, 0, 0.08]
        offset = [-0.45 + 1.15 * phase, -1.32 - wide, 1.25 + wide]
        return aim + self.patch.frame @ offset, aim

    def draw_hud(self, img, i):
        from PIL import ImageDraw
        import hud
        draw = ImageDraw.Draw(img)
        t = self.times[i]
        hop = np.searchsorted(self.hop_start, t, side="right")
        distance = np.linalg.norm(self.local[i, :2] - self.goal)
        state = self.final_state if i == len(self.times)-1 else f"HOP {hop:02d} / 06"
        hud.shade(img, (0, 0, self.w, 68), 0.76)
        draw.text((30, 34), "BENNU   /   FRACTURED OUTCROPS", font=hud.TITLE, fill=hud.WHITE, anchor="lm")
        draw.text((self.w-30, 34), "CLASSICAL GUIDANCE    •    TIME LAPSE", font=hud.BODY,
                  fill=(127, 205, 255), anchor="rm")
        hud.shade(img, (0, self.h-70, self.w, self.h), 0.8)
        y = self.h - 35
        draw.text((30, y), state, font=hud.TITLE, fill=hud.WHITE, anchor="lm")
        draw.text((self.w//2, y), f"ELAPSED  {int(t//60):02d}m {int(t%60):02d}s",
                  font=hud.BODY, fill=hud.WHITE, anchor="mm")
        draw.text((self.w-30, y), f"GOAL  {distance:.2f} m", font=hud.TITLE, fill=hud.GOAL, anchor="rm")


def render():
    patch = demo_site()
    saved = np.load(TRACE)
    w, h = 1280, 720
    model = R.build_model(patch, w, h)
    times = R.frame_times([(saved["run_t"], saved["run_r"], saved["run_q"])], 24 * R.FPS)
    view = OutcropView(model, patch, saved, "run", times, w, h, (0.32, 0.77, 1),
                       "Classical guidance", goal=saved["goal"])
    view.final_state = "GOAL REACHED" if saved["success"] else str(saved["outcome"]).upper()
    try:
        R.write_video(VIDEO, view.render, len(times), "--preview" in sys.argv)
    finally:
        view.renderer.close()


if __name__ == "__main__" and "render" in sys.argv:
    render()
