"""Assemble and verify the two fixed-speed reels and plot measured body rotation."""
import subprocess
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from render_fixed import SRC,OUT,CASES,FPS


def combine(kind):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        files=folder/"clips.txt"
        meta=folder/"chapters.txt"
        title = "First impacts at 1x" if kind=="impact" else "Complete missions at 60x"
        chapters = [";FFMETADATA1", f"title=Bennu | {title}"]
        clips=[]
        start=0
        for n in CASES:
            f=OUT/f"{kind}_{n:02d}.mp4"
            frames=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                "-show_entries","stream=nb_frames","-of","csv=p=0",str(f)]))
            with np.load(SRC/f"trace_{n}.npz") as s:
                expected = 25*FPS if kind=="impact" else round(s["run_t"][-1]*FPS/60)
            assert frames==expected
            print(kind,n, start/FPS,frames/FPS)
            clips.append(f"file '{f.resolve()}'")
            chapters.extend(["[CHAPTER]",f"TIMEBASE=1/{FPS}",f"START={start}",f"END={start+frames}",f"title=Mission {n:02d}"])
            start+=frames
        files.write_text("\n".join(clips)+"\n")
        meta.write_text("\n".join(chapters)+"\n")
        output=OUT / (kind+"_reel.mp4")
        subprocess.run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",str(files),"-i",str(meta),
                        "-map","0:v","-map_metadata","1","-map_chapters","1","-c","copy","-movflags","+faststart",str(output)],check=True)
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(output),"-f","null","-"],check=True)


def plot():
    bg="#101923"
    fg="#e8f3fd"
    fig,axs=plt.subplots(len(CASES),1,figsize=(10,7.7),sharex=True,facecolor=bg)
    fig.subplots_adjust(left=.125,right=.956,top=.825,bottom=.135,hspace=.27)
    fig.text(.04,.93,"Body rotation around first contact",weight="bold",fontsize=20,color=fg)
    fig.text(.04,.882,"Angular speed (°/s)",fontsize=11,color=fg)
    fig.text(.35,.882,"●  Surface contact",color="#f0fafb",fontsize=11)
    fig.text(.65,.882,"▰  Rebound guidance active",color="#6de6c9",fontsize=11)
    for n,ax in zip(CASES,axs):
        s=np.load(SRC/f"trace_{n}.npz")
        impact=s["cutoff"][0]
        contacts=np.load(OUT/f"contact_{n:02d}.npy")
        x,speed=contacts[:,0],contacts[:,2]
        ax.set_facecolor("#182736")
        for a,b,mode in zip(s["event_time"]-impact,np.r_[s["event_time"][1:],s["run_t"][-1]]-impact,s["mode"]):
            if mode=="rebound" and b>0 and a<20:
                ax.axvspan(a,b,facecolor="#328774",alpha=.6)
                ax.text(a+.22,5.15,f"+{a:.1f} s",va="top",color="#acf5e6",fontsize=9)
        ax.plot(x,speed,color="#ffc075",lw=2)
        ax.axvline(0,color=fg,ls=":",lw=1.2)
        starts=np.flatnonzero(np.diff((contacts[:,1]>0).astype(int),prepend=0)==1)
        for j in starts:
            hit=contacts[j,0]
            ax.scatter(hit,np.interp(hit,x,speed),s=29,color=fg,zorder=5)
            if hit>0.1:
                ax.text(hit-.16,3.2 if n==35 else 4.95,f"+{hit:.1f} s",ha="right",va="top",color=fg,fontsize=9)
        ax.set(xlim=(-5,20),ylim=(-.35,5.55),yticks=[0,2,4])
        ax.grid(axis="y",color="white",alpha=.1)
        ax.tick_params(colors=fg,length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.text(-.083,.5,f"{n:02d}",transform=ax.transAxes,ha="center",va="center",fontsize=14,weight="bold",color=fg)
    axs[-1].set_xlabel("Simulated seconds relative to first contact",color=fg,labelpad=9)
    fig.text(.04,.025,"Simulator angular velocity. Dotted line marks first contact. Guidance in run 02 resumes at +65.5 s.",color="#c2d2e1",fontsize=10)
    fig.savefig(OUT/"rotation.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    plot()
    for kind in ("impact","mission"):
        combine(kind)
