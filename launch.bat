@echo off
title Gait Analysis Pipeline
wsl -d Ubuntu -- bash -ic "conda activate wham && cd /mnt/d/2D_2_3D && python batch_process.py"
pause
