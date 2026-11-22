"""Regenerate the controlled moving-puck clip, including distractor and full cover."""
from pathlib import Path
import math
import subprocess
import cv2
import numpy as np

FPS, FRAMES = 24, 252
WIDTH, HEIGHT = 768, 432


def puck_center(index):
    t = index / FPS
    return round(212 + 46*t), round(222 + 38*math.sin(t*0.85))


def draw_puck(im, x, y, color, reverse=False):
    cv2.ellipse(im, (x+4,y+9), (25,18), 0, 0, 360, (49,62,62), -1, cv2.LINE_AA)
    cv2.circle(im,(x,y),23,(43,52,52),-1,cv2.LINE_AA)
    cv2.circle(im,(x,y-2),22,color,-1,cv2.LINE_AA)
    cv2.circle(im,(x,y-2),17,(222,231,222),2,cv2.LINE_AA)
    direction = -1 if reverse else 1
    pts=np.array([(x-9*direction,y-9),(x+11*direction,y-2),(x-9*direction,y+6)])
    cv2.fillConvexPoly(im,pts,(228,237,227),cv2.LINE_AA)


def main():
    rng = np.random.default_rng(142)
    y,x = np.mgrid[:HEIGHT,:WIDTH]
    grain = rng.normal(0,2.2,(HEIGHT,WIDTH)) + 3*np.sin(0.10*y + 1.2*np.sin(x/83))
    base = np.clip(np.array([104,135,141])+grain[:,:,None],0,255).astype(np.uint8)
    for row in (74,158,260,359):
        cv2.line(base,(0,row),(WIDTH,row+2),(92,116,123),2)
    path = Path(__file__).parent/'media'/'puck.mp4'
    args = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
            '-s',f'{WIDTH}x{HEIGHT}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264',
            '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
        for i in range(FRAMES):
            img = base.copy()
            draw_puck(img,round(664-32*i/FPS),round(265+15*math.cos(i/23)),(122,88,47),True)
            draw_puck(img,*puck_center(i),(36,97,213))
            cv2.rectangle(img,(505,135),(582,310),(64,79,83),-1)
            cv2.rectangle(img,(503,130),(579,302),(82,103,109),-1)
            for corner in [(512,139),(570,139),(512,293),(570,293)]:
                cv2.circle(img,corner,3,(149,160,159),-1,cv2.LINE_AA)
            encoder.stdin.write(img.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoder failed')


if __name__ == '__main__':
    main()
