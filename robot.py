import numpy as np
from config import WHEEL_BASE, DT, MAX_SPEED

class Robot:
    def __init__(self, x=0.0, y=0.0, theta=0.0):
        self.x = x
        self.y = y
        self.theta = theta  #朝向角rad
        self.wheel_base = WHEEL_BASE

    def update(self, v, omega):
        #差速驱动
        v_left = v - (omega * self.wheel_base) / 2.0        #左轮速度 = 中心速度 - (角速度 * 轮距 / 2)
        v_right = v + (omega * self.wheel_base) / 2.0       #右轮速度 = 中心速度 + (角速度 * 轮距 / 2) 
        
        #物理限速防止轮子超速
        max_abs_speed = max(abs(v_left), abs(v_right))
        
        #如果有任何一个轮子超过了 MAX_SPEED，就按比例同时缩小两个轮子的速度
        if max_abs_speed > MAX_SPEED:
            scale = MAX_SPEED / max_abs_speed
            v_left *= scale
            v_right *= scale
        
        #根据实际轮速，反推真实的车速和角速度
        actual_v = (v_left + v_right) / 2.0
        actual_omega = (v_right - v_left) / self.wheel_base
        
        #用真实物理速度更新小车位置
        self.x += actual_v * np.cos(self.theta) * DT
        self.y += actual_v * np.sin(self.theta) * DT
        self.theta += actual_omega * DT
        
        #防止精度溢出防死机保护
        self.theta = np.arctan2(np.sin(self.theta), np.cos(self.theta))
