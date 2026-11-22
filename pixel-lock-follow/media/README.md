# Video sources

**Walking duck** (`duck.mp4`) is an adaptation of *Duck walking in Yvoire* by Clément Bucco-Lechat, filmed on 21 September 2012. This copy was resized to 768 × 432, converted to 24 fps H.264 and stripped of audio. The adapted clip is distributed under the same Creative Commons Attribution-ShareAlike 3.0 Unported license. [Original recording](https://commons.wikimedia.org/wiki/File:Duck_walking_in_Yvoire.webm) · [License](https://creativecommons.org/licenses/by-sa/3.0/)

`duck-labels.csv` records manually marked bounding rectangles in that 768 × 432 copy. Frame numbers start at zero. The fully hidden checkpoint has empty coordinates. Labels are used by the evaluation script only.

**Crossing puck** (`puck.mp4`) is a generated 768 × 432 clip. Run `/usr/bin/python3 make_puck.py` from the project directory to regenerate it with FFmpeg. The generator defines the puck's path independently of the tracker.
