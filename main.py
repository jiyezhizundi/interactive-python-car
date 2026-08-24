import pygame
import numpy as np
import matplotlib.pyplot as plt
from config import *
from path_generator import (resample_path, smooth_path, get_lookahead_point,
                            compute_curvature, compute_path_length)
from robot import Robot
from pid_controller import PIDController
import matplotlib.font_manager as fm

# 中文字体设置不然是方块
font_list = fm.findSystemFonts(fontpaths=None, fontext='ttf')
chinese_fonts = [f for f in font_list if any(
    keyword in f.lower() for keyword in
    ['hei', 'song', 'kai', 'wenquanyi', 'noto', 'cjk', 'yahei', 'microsoft'])]
if chinese_fonts:
    plt.rcParams['font.sans-serif'] = [fm.FontProperties(fname=chinese_fonts[0]).get_name()]
plt.rcParams['axes.unicode_minus'] = False

SCREEN_SIZE = 800
SCALE = 200        # 像素m
CX, CY = 400, 400  # 屏幕中心（世界坐标原点）
LOOKAHEAD = 0.08   # 前视距离m
KP_STEER = 3.0     # 转向 PID 参数
KI_STEER = 0.0
KD_STEER = 0.8
CURVATURE_GAIN = 2.0  # 曲率减速系数
MIN_SPEED = 0.03   # 最低速度防止卡死

# 坐标转换
def world_to_screen(wx, wy):
    return int(CX + wx * SCALE), int(CY - wy * SCALE)

def screen_to_world(sx, sy):
    return (sx - CX) / SCALE, (CY - sy) / SCALE

# Pygame 初始化
pygame.init()
screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE))
pygame.display.set_caption("循迹小车 — 手动画路径 + Pure Pursuit 追踪")
clock = pygame.time.Clock()
font_small = pygame.font.SysFont('Arial', 16)
font_big = pygame.font.SysFont('Arial', 24)

# 手动画路径
raw_path = []       # 世界坐标
drawing = True
mouse_held = False

# 网格颜色
GRID_COLOR = (230, 230, 230)

while drawing:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            drawing = False
            raw_path = []
            pygame.quit()
            exit()

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # 左键开始画
                mouse_held = True
                wx, wy = screen_to_world(*event.pos)
                raw_path.append((wx, wy))

        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                mouse_held = False

        elif event.type == pygame.MOUSEMOTION and mouse_held:
            wx, wy = screen_to_world(*event.pos)
            # 只在移动足够距离后才加新点，减少冗余
            if not raw_path or np.hypot(wx - raw_path[-1][0], wy - raw_path[-1][1]) > 0.005:
                raw_path.append((wx, wy))

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_RETURN or event.key == pygame.K_SPACE:
                if len(raw_path) >= 3:
                    drawing = False  # 进入循迹阶段
            elif event.key == pygame.K_c:
                raw_path = []  # 清除重画
            elif event.key == pygame.K_ESCAPE:
                pygame.quit()
                exit()

    # 画布
    screen.fill((255, 255, 255))

    # 网格
    for i in range(-6, 7):
        px = CX + i * 50  # 每 0.25m 一格
        pygame.draw.line(screen, GRID_COLOR, (px, 0), (px, SCREEN_SIZE), 1)
        pygame.draw.line(screen, GRID_COLOR, (0, px), (SCREEN_SIZE, px), 1)

    # 坐标轴
    pygame.draw.line(screen, (200, 200, 200), (CX, 0), (CX, SCREEN_SIZE), 1)
    pygame.draw.line(screen, (200, 200, 200), (0, CY), (SCREEN_SIZE, CY), 1)

    # 已画的路径
    if len(raw_path) >= 2:
        screen_pts = [world_to_screen(p[0], p[1]) for p in raw_path]
        pygame.draw.lines(screen, (50, 50, 200), False, screen_pts, 3)

    # 起点标记
    if raw_path:
        sp = world_to_screen(*raw_path[0])
        pygame.draw.circle(screen, (0, 200, 0), sp, 5)

    # 提示文字
    lines = [
        "Draw a path: hold LEFT mouse button and drag",
        "Press ENTER to start tracking  |  C to clear  |  ESC to quit",
        f"Points: {len(raw_path)}",
        "Tip: draw a closed loop, figure-8, or any shape!",
    ]
    y_offset = 10
    for line in lines:
        text = font_small.render(line, True, (100, 100, 100))
        screen.blit(text, (10, y_offset))
        y_offset += 22

    pygame.display.flip()
    clock.tick(120)

# 退出或没有路径
if len(raw_path) < 3:
    pygame.quit()
    print("No valid path drawn. Exiting.")
    exit()

# 路径后处理：重采样 + 平滑
processed_path = resample_path(raw_path, spacing=0.008)
processed_path = smooth_path(processed_path, window=11)
total_length = compute_path_length(processed_path)
print(f"Path processed: {len(raw_path)} raw pts -> {len(processed_path)} pts, "
      f"total length = {total_length:.2f} m")

# 循迹
# 小车初始位置和朝向
start_pt = processed_path[0]
start_theta = np.arctan2(processed_path[1][1] - processed_path[0][1],
                         processed_path[1][0] - processed_path[0][0])
robot = Robot(x=start_pt[0], y=start_pt[1], theta=start_theta)
pid_steer = PIDController(KP_STEER, KI_STEER, KD_STEER)

# 数据记录
time_history = []
heading_error_history = []
x_history = []
y_history = []
speed_history = []
closest_idx_history = []

current_time = 0.0
last_idx = 0  # 上一次最近点索引，保证沿路径前进

# 循迹主循环
running = True
finished = False
finish_time = 0.0

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    if not finished:
        # 找路径上离小车最近的点（从前一个最近点开始向后搜索，保证前进方向）
        search_start = max(0, last_idx - 5)
        search_end = min(len(processed_path), last_idx + 200)
        # 在搜索窗口内找最近点
        min_dist = float('inf')
        best_idx = last_idx
        for i in range(search_start, search_end):
            d = (processed_path[i][0] - robot.x)**2 + (processed_path[i][1] - robot.y)**2
            if d < min_dist:
                min_dist = d
                best_idx = i
        last_idx = best_idx

        # 前视点
        lookahead_pt = get_lookahead_point(processed_path, last_idx, LOOKAHEAD)

        # 转向对准前视点
        target_angle = np.arctan2(lookahead_pt[1] - robot.y,
                                  lookahead_pt[0] - robot.x)
        heading_error = target_angle - robot.theta
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

        # PID 计算角速度
        omega = pid_steer.compute(heading_error, DT)

        # 速度控制：弯道减速
        curvature = compute_curvature(processed_path, last_idx)
        v = MAX_SPEED / (1.0 + abs(curvature) * CURVATURE_GAIN)
        v = max(v, MIN_SPEED)  # 不能完全停下

        # 接近终点时减速
        dist_to_end = 0.0
        for i in range(last_idx, len(processed_path) - 1):
            dist_to_end += np.hypot(processed_path[i + 1][0] - processed_path[i][0],
                                   processed_path[i + 1][1] - processed_path[i][1])
        if dist_to_end < 0.1:
            v *= max(0.15, dist_to_end / 0.1)

        # 到达终点
        if last_idx >= len(processed_path) - 2:
            finished = True
            finish_time = current_time
            v = 0.0
            omega = 0.0

        # 更新小车
        robot.update(v, omega)

        # 记录数据
        time_history.append(current_time)
        heading_error_history.append(heading_error)
        x_history.append(robot.x)
        y_history.append(robot.y)
        speed_history.append(v)
        closest_idx_history.append(last_idx)

    # 绘图
    screen.fill((255, 255, 255))

    # 网格
    for i in range(-6, 7):
        px = CX + i * 50
        pygame.draw.line(screen, GRID_COLOR, (px, 0), (px, SCREEN_SIZE), 1)
        pygame.draw.line(screen, GRID_COLOR, (0, px), (SCREEN_SIZE, px), 1)

    # 参考路径（灰色背景线）
    if len(processed_path) >= 2:
        screen_pts = [world_to_screen(p[0], p[1]) for p in processed_path]
        pygame.draw.lines(screen, (220, 220, 220), False, screen_pts, 1)

    # 原始手画路径（淡红虚线）
    if len(raw_path) >= 2:
        for i in range(0, len(raw_path) - 1, 2):
            p1 = world_to_screen(*raw_path[i])
            p2 = world_to_screen(*raw_path[min(i + 1, len(raw_path) - 1)])
            pygame.draw.line(screen, (255, 200, 200), p1, p2, 1)

    # 实际轨迹（蓝线）
    if len(x_history) >= 2:
        traj_pts = [(int(CX + x * SCALE), int(CY - y * SCALE)) for x, y in zip(x_history, y_history)]
        for i in range(0, len(traj_pts) - 1, 2):
            pygame.draw.line(screen, (0, 0, 255), traj_pts[i], traj_pts[i + 1], 2)

    # 前视点（小绿圈）
    if not finished and last_idx < len(processed_path):
        lx, ly = lookahead_pt
        pygame.draw.circle(screen, (0, 180, 0), world_to_screen(lx, ly), 4)
        # 从前视点画条线到小车
        pygame.draw.line(screen, (0, 180, 0, 100), world_to_screen(lx, ly),
                        world_to_screen(robot.x, robot.y), 1)

    # 小车（绿色三角形）
    car_len, car_wid = 0.06, 0.04
    p1_x = robot.x + car_len * np.cos(robot.theta)
    p1_y = robot.y + car_len * np.sin(robot.theta)
    p2_x = robot.x - car_len * np.cos(robot.theta) - car_wid * np.sin(robot.theta)
    p2_y = robot.y - car_len * np.sin(robot.theta) + car_wid * np.cos(robot.theta)
    p3_x = robot.x - car_len * np.cos(robot.theta) + car_wid * np.sin(robot.theta)
    p3_y = robot.y - car_len * np.sin(robot.theta) - car_wid * np.cos(robot.theta)
    pygame.draw.polygon(screen, (0, 200, 0),
                        [world_to_screen(p1_x, p1_y),
                         world_to_screen(p2_x, p2_y),
                         world_to_screen(p3_x, p3_y)])

    # 路径起点标记
    sp = world_to_screen(*processed_path[0])
    pygame.draw.circle(screen, (0, 180, 0), sp, 4)
    ep = world_to_screen(*processed_path[-1])
    pygame.draw.circle(screen, (200, 0, 0), ep, 4)

    # 状态文字
    lines = [
        f"Heading err: {heading_error:.3f} rad",
        f"Speed: {v:.3f} m/s  |  Time: {current_time:.1f}s",
        f"Progress: {last_idx}/{len(processed_path)} ({100*last_idx/len(processed_path):.0f}%)",
    ]
    if finished:
        lines.append(f"FINISHED! Total time: {finish_time:.1f}s")
        lines.append("Press ESC to quit")
    else:
        lines.append("ESC to quit")
    y_offset = 10
    for line in lines:
        text = font_small.render(line, True, (50, 50, 50))
        screen.blit(text, (10, y_offset))
        y_offset += 20

    pygame.display.flip()
    clock.tick(60)

    if not finished:
        current_time += DT

pygame.quit()

# 结果图表
if len(heading_error_history) > 0:
    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.plot(time_history, heading_error_history, 'b-', linewidth=1)
    plt.axhline(y=0, color='r', linestyle='--', linewidth=1)
    plt.xlabel('Time (s)')
    plt.ylabel('Heading Error (rad)')
    plt.title('Pure Pursuit Heading Error')
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(time_history, speed_history, 'g-', linewidth=1)
    plt.xlabel('Time (s)')
    plt.ylabel('Speed (m/s)')
    plt.title('Speed Profile (curvature-adaptive)')
    plt.grid(True)

    plt.subplot(2, 2, 3)
    path_pts = np.array(processed_path)
    plt.plot(path_pts[:, 0], path_pts[:, 1], 'gray', linewidth=1, alpha=0.5, label='Reference')
    plt.plot(x_history, y_history, 'b-', linewidth=1, label='Actual')
    plt.plot(x_history[0], y_history[0], 'go', markersize=6, label='Start')
    plt.plot(x_history[-1], y_history[-1], 'ro', markersize=6, label='End')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Trajectory Comparison')
    plt.legend()
    plt.axis('equal')
    plt.grid(True)

    plt.subplot(2, 2, 4)
    errors = [np.hypot(x_history[i] - processed_path[min(closest_idx_history[i], len(processed_path)-1)][0],
                       y_history[i] - processed_path[min(closest_idx_history[i], len(processed_path)-1)][1])
              for i in range(len(x_history))]
    plt.plot(time_history, errors, 'm-', linewidth=1)
    plt.xlabel('Time (s)')
    plt.ylabel('Tracking Error (m)')
    plt.title('Distance to Closest Path Point')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('trace_and_error.png', dpi=300)
    plt.show()

    print(f"\n=== Simulation Complete ===")
    print(f"Total time: {current_time:.1f}s")
    print(f"Path length: {total_length:.2f}m")
    print(f"Avg tracking error: {np.mean(errors):.4f}m")
    print(f"Max tracking error: {np.max(errors):.4f}m")
    print(f"Avg speed: {np.mean(speed_history):.3f}m/s")
