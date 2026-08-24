import numpy as np

DT = 0.01          # 时间步长，每0.01秒计算一次小车的新位置
SIM_TIME = 30.0    # 一共跑30s
WHEEL_BASE = 0.15  # 左右轮子间隔m
MAX_SPEED = 0.5    # m/s

KP = 1.5
KI = 0.05
KD = 0.3

# 路径参数
PATH_TYPE = "circle"
CIRCLE_RADIUS = 0.5   # 半径m
