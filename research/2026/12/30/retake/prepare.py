"""Preserve physics clock. Encode a matched pair of depth and edge controls for Cosmos."""
import cv2 as cv,numpy as np,subprocess as sp,sys
from pathlib import Path
cv.setNumThreads(1)
dest=Path(__file__).parent
name=sys.argv[1]
src=Path(sys.argv[2])
videos=[cv.VideoCapture(str(src/(k+'.mp4'))) for k in ['depth','city','masks']]
def movie(kind):
    return sp.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','gray','-s','832x480','-r','30','-i','-','-an','-threads','2','-c:v','libx264','-crf','10','-pix_fmt','yuv420p','-movflags','faststart',str(dest/(name+'-'+kind+'.mp4'))],stdin=sp.PIPE)
outputs=[movie(k) for k in ['depth','edge']]
for i in range(480):
    assert all(c.grab() for c in videos)
    if i%4:continue
    depth,color,mask=[c.retrieve()[1] for c in videos]
    label=mask.argmax(2).astype('uint8')
    label[mask.max(2)<112]=3
    boundary=cv.morphologyEx(label,cv.MORPH_GRADIENT,np.ones((3,3),'uint8'))
    edge=cv.Canny(cv.cvtColor(color,cv.COLOR_BGR2GRAY),48,112,L2gradient=True)
    edge[boundary>0]=255
    frames=[cv.copyMakeBorder(x,6,6,0,0,cv.BORDER_REPLICATE) for x in (depth[:,:,0],edge)]
    for stream,frame in zip(outputs,frames):stream.stdin.write(frame.tobytes())
for stream,frame in zip(outputs,frames):
    stream.stdin.write(frame.tobytes()*9)
    stream.stdin.close()
    assert stream.wait()==0
