"""Render a labeled, scripted RUKA + synthetic EEG presentation clip as MJPEG AVI."""

import argparse
from io import BytesIO
from pathlib import Path
import struct

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dual_bci_env import DualBCIEnv
from .eeg_replay import SignalReplay


def chunk(tag, payload):
    return tag + struct.pack('<I', len(payload)) + payload + (b'\0' if len(payload) % 2 else b'')


def avi(path, frames, fps, width, height):
    """Small dependency-free AVI/MJPEG muxer. One JPEG frame per video tick."""
    encoded = []
    for frame in frames:
        memory = BytesIO()
        frame.save(memory, format='JPEG', quality=88, subsampling=0)
        encoded.append(memory.getvalue())
    avih = struct.pack('<IIIIIIIIII4I', round(1e6/fps), 0, 0, 0x10, len(encoded), 0, 1,
                       max(map(len,encoded)), width, height, 0, 0, 0, 0)
    strh = struct.pack('<4s4sIHHIIIIIIIIhhhh', b'vids', b'MJPG', 0, 0, 0, 0, 1, fps,
                       0, len(encoded), max(map(len,encoded)), 0xffffffff, 0, 0, 0, width, height)
    strf = struct.pack('<IiiHHIIiiII', 40, width, height, 1, 24, b'MJPG'[0] | b'MJPG'[1]<<8 | b'MJPG'[2]<<16 | b'MJPG'[3]<<24,
                       0, 0, 0, 0, 0)
    hdrl = chunk(b'LIST', b'hdrl'+chunk(b'avih',avih)+chunk(b'LIST',b'strl'+chunk(b'strh',strh)+chunk(b'strf',strf)))
    movi = bytearray(b'movi')
    index = bytearray()
    for data in encoded:
        offset = len(movi)
        movi.extend(chunk(b'00dc',data))
        index.extend(struct.pack('<4sIII',b'00dc',0x10,offset,len(data)))
    payload = b'AVI '+hdrl+chunk(b'LIST',bytes(movi))+chunk(b'idx1',bytes(index))
    path.write_bytes(b'RIFF'+struct.pack('<I',len(payload))+payload)


def font(size, bold=False):
    path = Path('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf')
    return ImageFont.truetype(str(path),size)


STAGES = [
    ('REST / neutral', None, (0.,0.)),
    ('OPEN hand', 'OPEN', (0.,0.)),
    ('CLOSE hand', 'CLOSE', (0.,0.)),
    ('WRIST FLEXION', None, (.3,0.)),
    ('WRIST EXTENSION', None, (-.3,0.)),
    ('WRIST RADIAL', None, (0.,.3)),
    ('WRIST ULNAR', None, (0.,-.3)),
    ('OPEN + FLEXION', 'OPEN', (.3,0.)),
    ('CLOSE + ULNAR', 'CLOSE', (0.,-.3)),
    ('REST / neutral', None, (0.,0.)),
]


def plot_signal(draw, signal, fs, t, x0=750, y0=173, w=465):
    colors=['#3c82dc','#16a9a1','#9857cf']
    end=max(1,min(signal.shape[-1],int(t*fs)))
    start=max(0,end-int(2*fs))
    window=signal[:3,start:end]*1e6
    for row,(name,color) in enumerate(zip(['C3','Cz','C4'],colors)):
        y=y0+row*80
        draw.text((x0,y-25),name,fill='#23314d',font=font(19,True))
        draw.line((x0,y+20,x0+w,y+20),fill='#d6deec',width=2)
        if window.shape[-1]>1:
            sampled=window[:,::max(1,window.shape[-1]//w)]
            arr=sampled[row]-sampled[row].mean()
            scale=max(12,float(np.quantile(np.abs(arr),.98))*2.1)
            pts=[(x0+j*w/(len(arr)-1),y+20-float(v)*29/scale) for j,v in enumerate(arr)]
            draw.line(pts,fill=color,width=2)
    draw.text((x0,y0+244),'Recent signal (2 s)  |  channels C3, Cz, C4',fill='#43516b',font=font(17))
    if end<fs:
        return
    recent=signal[:3,max(0,end-2*int(fs)):end]*1e6
    recent=recent-recent.mean(axis=1,keepdims=True)
    n=len(recent[0]); taper=np.hanning(n)
    freq=np.fft.rfftfreq(n,1/fs)
    power=np.mean(np.abs(np.fft.rfft(recent*taper,axis=1))**2,axis=0)
    power=power/max(float(power[(freq>=.3)&(freq<=40)].max()),1e-12)
    pts=[(x0+float(f)*w/40,590-min(132,float(np.log1p(p*100)*30))) for f,p in zip(freq,power) if .3<=f<=40]
    draw.line((x0,590,x0+w,590),fill='#63708b',width=2)
    if len(pts)>1:
        draw.line(pts,fill='#197cbb',width=3)
    for f in [0,10,20,30,40]:
        x=x0+f*w/40
        draw.line((x,590,x,596),fill='#63708b',width=2)
        draw.text((x-7,598),str(f),fill='#43516b',font=font(14))
    draw.text((x0,620),'Frequency (Hz)  |  recent relative power',fill='#43516b',font=font(17))


def build(output, replay_path, seconds_per_stage=2.0, fps=10):
    replay=SignalReplay.load(replay_path)
    if replay.metadata['mode']!='synthetic':
        raise ValueError('This scripted demo requires a synthetic EEG bundle.')
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    env=DualBCIEnv()
    env.reset(seed=7)
    model,data=env.model,env.data
    camera=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:]=[.0,-.08,-.05]
    camera.distance=.55
    camera.azimuth=130
    camera.elevation=-15
    renderer=mujoco.Renderer(model,height=480,width=640)
    neutral=env.hand_neutral.copy()
    frames=[]
    total=len(STAGES)*seconds_per_stage
    model_dt=model.opt.timestep
    physics_steps_per_frame=round(1/(fps*model_dt))
    if abs(physics_steps_per_frame*model_dt-1/fps)>1e-4:
        raise ValueError('Choose an FPS compatible with the physics step.')
    # Use a 10 Hz clip to align exactly with 0.002 s physics substeps.
    try:
        for index in range(round(total*fps)):
            t=index/fps
            stage=min(len(STAGES)-1,int(t/seconds_per_stage))
            title,hand,wrist=STAGES[stage]
            goal=neutral.copy()
            if hand=='OPEN': goal[env.finger_controls]=env.base.open_pose[env.finger_controls]
            if hand=='CLOSE': goal[env.finger_controls]=env.base.closed_pose[env.finger_controls]
            goal[env.wrist_controls]=wrist
            goal[env.neutral_controls]=0
            for _ in range(physics_steps_per_frame):
                delta=env.config['max_target_rate_rad_sec']*model_dt
                data.ctrl+=np.clip(goal-data.ctrl,-delta,delta)
                data.ctrl[:]=np.clip(data.ctrl,env.base.low,env.base.high)
                mujoco.mj_step(model,data)
            renderer.update_scene(data,camera=camera)
            hand_image=Image.fromarray(renderer.render()).resize((640,600),Image.Resampling.LANCZOS)
            frame=Image.new('RGB',(1280,720),'#f7f9fd')
            draw=ImageDraw.Draw(frame)
            draw.rectangle((0,0,1280,87),fill='#0c2247')
            draw.text((35,22),'RUKA-v2  |  Hand + wrist movement demo',fill='white',font=font(33,True))
            frame.paste(hand_image,(20,101))
            draw.rounded_rectangle((36,545,657,671),radius=17,fill='#ffffff',outline='#d6deea',width=2)
            draw.text((57,558),title,fill='#0c4c84',font=font(28,True))
            draw.text((57,606),'Scripted pose targets  |  MuJoCo joint servos',fill='#43516b',font=font(18))
            draw.text((750,112),'Synthetic EEG frequency display',fill='#153c67',font=font(25,True))
            draw.text((750,145),'Ofner-derived signal; visual companion only',fill='#546277',font=font(17))
            plot_signal(draw,replay.samples[0],replay.fs,t+.01)
            draw.rectangle((0,694,1280,720),fill='#e4ebf5')
            draw.text((24,697),'DEMO: movements are scripted, not decoded from this EEG signal',fill='#34445f',font=font(16,True))
            draw.text((1120,697),f'{t:04.1f} / {total:.0f} s',fill='#34445f',font=font(16))
            frames.append(frame)
            if index%60==0: print(f'Rendered {index}/{round(total*fps)} frames',flush=True)
        avi(output,frames,fps,1280,720)
        return {'path':str(output),'seconds':total,'fps':fps,'frames':len(frames),'stages':[x[0] for x in STAGES],
                'signal_mode':replay.metadata['mode'],'motion':'scripted joint targets'}
    finally:
        renderer.close()
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='outputs/hand_eeg_demo_20261202/ruka_hand_wrist_eeg_demo.avi')
    parser.add_argument('--eeg-replay',default='outputs/eeg_hand_monitor/synthetic_loop_10min_seed97_hold1p5.npz')
    parser.add_argument('--seconds-per-stage',type=float,default=2)
    parser.add_argument('--fps',type=int,default=10)
    args=parser.parse_args()
    print(build(args.output,args.eeg_replay,args.seconds_per_stage,args.fps))


if __name__=='__main__':
    main()
