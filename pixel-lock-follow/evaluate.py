"""Replay the interactive engine with repeatable operator selections and independent labels."""
import csv
from time import perf_counter
import cv2
import numpy as np
from make_puck import puck_center
from trial import CLIPS, MEDIA, Trial


def replay(name):
    # These are the only operator inputs. Ground truth below is used only for scoring.
    selections = {0:(300,179),240:(460,270)} if name == "duck" else {0:puck_center(0)}
    with (MEDIA/'duck-labels.csv').open() as f:
        labels = {int(row['frame']):row for row in csv.DictReader(f)}
    timings, errors, framing_errors, transitions = [], [], [], []
    marked = hits = 0
    lost_aim = None
    hold_drift = 0.
    trial = Trial(CLIPS[name])
    try:
        while not trial.ended:
            i = trial.index
            if i in selections:
                trial.place(selections[i])
                assert trial.lock(i,40), "Could not seed selected patch"
                lost_aim = None
            tracker = trial.tracker
            if not transitions or tracker.state != transitions[-1][1]:
                transitions.append((i,tracker.state))
            if tracker.state == "Lost":
                if lost_aim is None:
                    lost_aim = trial.aim.copy()
                hold_drift = max(hold_drift,float(np.linalg.norm(trial.aim-lost_aim)))
            if name == "duck":
                row = labels.get(i)
                # Skip the two seed frames and the marked partially/fully hidden views.
                if row and row['visibility']=='visible' and i not in selections:
                    marked += 1
                    if tracker.state == "Following":
                        x,y = tracker.point
                        hits += (int(row['left'])<=x<=int(row['right']) and int(row['top'])<=y<=int(row['bottom']))
            elif 10 <= i and puck_center(i)[0]+23 < 503:
                # Score every fully unobscured frame after the handoff.
                marked += 1
                if tracker.state == "Following":
                    truth = np.asarray(puck_center(i))
                    err = np.linalg.norm(tracker.point-truth)
                    errors.append(err)
                    framing_errors.append(np.linalg.norm(trial.aim-truth))
                    hits += err <= 23
            timed = tracker.state in ("Following","Holding","Acquiring")
            t = perf_counter()
            trial.advance()
            trial.jpeg()
            if timed:
                timings.append(1000*(perf_counter()-t))
    finally:
        trial.close()
    return dict(marked=marked,hits=int(hits),transitions=transitions,hold_drift=hold_drift,
                timing=np.percentile(timings,[50,95]),errors=errors,framing_errors=framing_errors)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for name in CLIPS:
        result = replay(name)
        print(f"{name}: tracked centre inside object {result['hits']}/{result['marked']}")
        print("  frame and mode:",result['transitions'])
        print("  decode + track + preview encode, median/p95 ms:",np.round(result['timing'],2))
        print("  maximum pan after declared loss, px:",result['hold_drift'])
        if result['errors']:
            print("  median patch error / framing error, px:",
                  np.round([np.median(result['errors']),np.median(result['framing_errors'])],2))
