import numpy as np

class PIDController:
    def __init__(self, kp, ki, kd, output_limit=3.0, integral_limit=0.5):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0       # 过去的累积偏差
        self.prev_error = 0.0     # 上一次的偏差
        self.output_limit = output_limit    # 输出限幅 (rad/s)
        self.integral_limit = integral_limit  # 积分抗饱和上限

    def compute(self, error, dt):
        # 积分累加（带抗饱和限幅）
        self.integral += error * dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)

        # 微分（避免除零）
        derivative = (error - self.prev_error) / dt if dt > 0 else 0

        # PID 输出
        output = self.kp * error + self.ki * self.integral + self.kd * derivative

        # 输出限幅
        output = np.clip(output, -self.output_limit, self.output_limit)

        self.prev_error = error
        return output
