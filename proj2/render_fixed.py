"""Fixed-camera, constant-rate playback of the five saved rebound-aware runs.
python proj2/render_fixed.py [episode numbers] [--preview]
"""
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import hud
import render_p2 as R
from rover import quat2mat, face_down_error
from terrain import TerrainPatch

SRC = Path(R.OUT) / "rebound_replays"
OUT = SRC / "fixed"
OUT.mkdir(exist_ok=True)
FPS = 24
W, H = 1280, 720
CASES = [12, 2, 38, 25, 35]


def framing(patch, path, goal, close):
    """Choose one camera per clip, favoring clear sight lines and side views."""
    pts = patch.to_local(path)
    if not close:
        pts = np.vstack([pts, [*goal, patch.height(*goal)]])
    tangent = pts[-1,:2] - pts[0,:2]
    heading = np.arctan2(tangent[1], tangent[0])
    best = np.inf
    for el in ([26, 40, 55, 68] if close else [43, 54, 65, 76]):
        for a in heading + np.radians([-90, 90, -65, 65, -115, 115, -45, 45, -135, 135]):
            c, s = np.cos(np.radians(el)), np.sin(np.radians(el))
            back = np.array([c*np.cos(a), c*np.sin(a), s])
            right = np.array([-np.sin(a), np.cos(a), 0])
            axes = np.stack([right, np.cross(back,right), back], axis=1)
            xyz = pts @ axes
            mid = (xyz.max(0)+xyz.min(0))/2
            x,y,z = (xyz-mid).T
            radius = .10 if close else .17
            dist = max(.405 if close else 1.1, (z+np.maximum((abs(x)+radius)/.62,(abs(y)+radius)/.305)).max())
            cam = axes @ mid + dist*back
            # Test visibility near the rover and through intervening rocks.
            rays = pts[::max(1,len(pts)//85),None,:]
            steps = np.geomspace(.065/dist, 1., 45)[:,None]
            xx,yy,zz = np.moveaxis(rays + (cam-rays)*steps, -1, 0)
            clearance = (zz-patch.height(xx,yy)).min(axis=1)
            score = dist + el*(.003 if close else .012) + 200*np.mean(clearance < .025)
            if score < best:
                best = score
                camera = patch.to_world(cam), patch.to_world(axes @ mid)
    return camera


def clip(number, patch, saved, model, renderer, close, preview):
    rate = 1 if close else 60
    impact = saved["cutoff"][0]
    t = saved["run_t"]
    begin, end = (impact-5, impact+20) if close else (0., t[-1])
    n = round((end-begin)*FPS/rate)
    times = begin + np.arange(n)*rate/FPS
    positions = R.sample(t,saved["run_r"],times)
    rotations = R.slerp_q(t,saved["run_q"],times)
    modes = saved["mode"][np.searchsorted(saved["event_time"], times, side="right")-1]
    goal = saved["goal"]
    local = patch.to_local(positions)
    cam = model.camera("follow")
    origin, target = framing(patch,positions,goal,close)
    cam.pos[:] = origin
    cam.quat[:] = R.look_at_quat(origin,target,patch.up)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    data = mujoco.MjData(model)
    blue, green, orange = (120,209,255), (107,238,186), (255,188,102)
    name = ("impact" if close else "mission")+f"_{number:02d}"
    path = OUT / (name+".mp4")
    # Camera is static. Preserve the original trajectory samples in the trail.
    def frame(i):
        data.qpos[:3] = positions[i]
        data.qpos[3:7] = rotations[i]
        mujoco.mj_forward(model,data)
        renderer.update_scene(data,camera="follow",scene_option=opt)
        if not close:
            R.add_goal(renderer.scene,patch,goal)
        img = Image.fromarray(renderer.render())
        if not close:
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            R.View.draw_trail(view, img, depth, positions[:i+1], origin,cam.quat,cam.fovy[0])
        draw = ImageDraw.Draw(img)
        hud.shade(img,(0,0,W,60),.83)
        hud.shade(img,(0,H-68,W,H),.83)
        sec = times[i]
        title = "FIRST CONTACT" if close else "FULL MISSION"
        draw.text((26,30), f"BENNU   /   {number:02d}   /   {title}",font=hud.TITLE,fill=hud.WHITE,anchor="lm")
        label, color = {"passive":("PASSIVE",orange),"launch":("LAUNCH GUIDANCE",blue),
                        "rebound":("REBOUND GUIDANCE",green)}[modes[i]]
        draw.text((715,30),label,font=hud.BODY,fill=color,anchor="mm")
        speed = "1×   REAL TIME" if close else "60×   CONSTANT"
        draw.text((W-28,30),speed,font=hud.TITLE,fill=hud.WHITE,anchor="rm")
        if close:
            stamp = f"CONTACT  {sec-impact:+06.2f} s"
            err = face_down_error(quat2mat(rotations[i]),patch.up)
            middle = f"FACE TILT  {err:04.1f}°"
            travel = np.linalg.norm(positions[i]-positions[5*FPS])
            right = f"FROM IMPACT  {travel*100:.1f} cm"
            progress = i/n
            draw.rectangle((W//5-2,H-74,W//5+2,H-59),fill=hud.WHITE)
        else:
            stamp = f"ELAPSED  {int(sec//60):02d}:{int(sec%60):02d}"
            hop = np.searchsorted(saved['run_hop_start'],sec,side="right")
            middle = f"HOP  {hop} / 6"
            right = f"TO GOAL  {100*np.linalg.norm(local[i,:2]-goal):.1f} cm"
            progress = sec/2700
        draw.rectangle((0,H-69,W*progress,H-66),fill=color)
        for pos,txt,anchor in [(28,stamp,"lm"),(W//2,middle,"mm"),(W-28,right,"rm")]:
            draw.text((pos,H-33),txt,font=hud.TITLE,fill=hud.WHITE,anchor=anchor)
        return img

    if not close:
        from types import SimpleNamespace
        view = SimpleNamespace(w=W,h=H,color=(.36,.8,1))
    if preview:
        frame(120 if close else min(n-1,round(impact*FPS/rate))).save(path.with_suffix(".png"))
        return
    with R.imageio.get_writer(str(path),fps=FPS,quality=8,macro_block_size=8) as writer:
        for i in range(n):
            writer.append_data(np.asarray(frame(i)))
    print(name, n, "frames",flush=True)


def render(number, preview=False):
    patch = TerrainPatch.load(SRC/f"patch_{number}.npz")
    model = R.build_model(patch,W,H)
    model.vis.headlight.ambient[:]=.2
    model.vis.headlight.diffuse[:]=.23
    with np.load(SRC/f"trace_{number}.npz") as saved, mujoco.Renderer(model,height=H,width=W) as renderer:
        for close in (True,False):
            clip(number,patch,saved,model,renderer,close,preview)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        R.OUT=tmp
        R.FARFIELD=str(Path(tmp)/"farfield.stl")
        for number in [int(x) for x in sys.argv[1:] if x.isdigit()] or CASES:
            render(number, "--preview" in sys.argv)
