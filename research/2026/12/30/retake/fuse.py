"""Combine depth jumps and sparse interior edges. No generated pixels are edited."""
import cv2 as cv,numpy as np,sys,subprocess as sp
from pathlib import Path
cv.setNumThreads(1)
d=Path(__file__).parent
for name in ('arc30','rear30'):
    dep,edge=[cv.VideoCapture(str(d/(name+'-'+k+'.mp4'))) for k in ['depth','edge']]
    w=sp.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','gray','-s','832x480','-r','30','-i','-','-an','-threads','2','-c:v','libx264','-crf','10','-pix_fmt','yuv420p',str(d/(name+'-fuse.mp4'))],stdin=sp.PIPE)
    for _ in range(129):
        z,e=[c.read()[1][:,:,0] for c in (dep,edge)]
        grad=cv.morphologyEx(cv.medianBlur(z,3),cv.MORPH_GRADIENT,np.ones((3,3),'uint8'))
        support=cv.dilate(grad,np.ones((5,5),'uint8'))
        line=cv.Canny(z,12,32)
        strength=np.clip(support.astype('f')/15,0,1)
        value=np.maximum(line,e*(.52+.48*strength))
        w.stdin.write(value.astype('uint8').tobytes())
    w.stdin.close()
    assert w.wait()==0
