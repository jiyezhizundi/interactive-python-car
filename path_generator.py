import numpy as np


def resample_path(path, spacing=0.01):
    #对路径点重采样，使相邻点间距均匀。不然手画时鼠标移动速度不一，原始点间距不均匀会影响后续计算。
    if len(path) < 2:
        return path

    result = [path[0]]
    dist_since_last = 0.0

    for i in range(1, len(path)):
        x0, y0 = path[i - 1]
        x1, y1 = path[i]
        seg_len = np.hypot(x1 - x0, y1 - y0)

        if seg_len < 1e-9:
            continue

        # 沿线段方向前进
        dx = (x1 - x0) / seg_len
        dy = (y1 - y0) / seg_len

        remaining = seg_len
        while dist_since_last + remaining >= spacing:
            # 在线段上找到下一个采样点
            t = spacing - dist_since_last
            result.append((x0 + dx * t, y0 + dy * t))
            x0 += dx * t
            y0 += dy * t
            remaining -= t
            dist_since_last = 0.0

        dist_since_last += remaining

    # 确保最后一个点被加入
    if len(result) == 0 or np.hypot(result[-1][0] - path[-1][0], result[-1][1] - path[-1][1]) > spacing * 0.5:
        result.append(path[-1])

    return result


def smooth_path(path, window=7):
    #滑动窗口平滑路径，消除手绘抖动。window: 窗口大小（点数），越大越平滑但细节丢失越多
    if len(path) < window:
        return path

    points = np.array(path)
    kernel = np.ones(window) / window
    smoothed_x = np.convolve(points[:, 0], kernel, mode='same')
    smoothed_y = np.convolve(points[:, 1], kernel, mode='same')

    #首尾几帧不做平滑，避免卷积边缘效应
    half = window // 2
    smoothed_x[:half] = points[:half, 0]
    smoothed_x[-half:] = points[-half:, 0]
    smoothed_y[:half] = points[:half, 1]
    smoothed_y[-half:] = points[-half:, 1]

    return list(zip(smoothed_x, smoothed_y))


def get_closest_index(path, x, y):
    #返回路径上离 (x, y) 最近的点的索引
    if len(path) == 0:
        return 0
    points = np.array(path)
    dists = np.hypot(points[:, 0] - x, points[:, 1] - y)
    return int(np.argmin(dists))


def get_lookahead_point(path, start_index, lookahead_dist):
    #从 start_index 出发，沿路径向前累积距离，直到达到 lookahead_dist，返回该点的坐标。
    #如果越过终点则返回终点。
    if len(path) < 2:
        return path[-1] if path else (0.0, 0.0)

    accumulated = 0.0
    i = start_index
    n = len(path)

    while i < n - 1:
        seg_len = np.hypot(path[i + 1][0] - path[i][0],
                           path[i + 1][1] - path[i][1])
        if accumulated + seg_len >= lookahead_dist:
            # 目标点在这条线段上
            remaining = lookahead_dist - accumulated
            t = remaining / seg_len if seg_len > 1e-9 else 0.0
            lx = path[i][0] + t * (path[i + 1][0] - path[i][0])
            ly = path[i][1] + t * (path[i + 1][1] - path[i][1])
            return lx, ly
        accumulated += seg_len
        i += 1

    # 超出路径终点，返回最后一个点
    return path[-1]


def compute_curvature(path, index, ds=0.02):
    #三点法估算路径在 index 处的曲率 κ = 1/R。曲率越大弯越急，用于减速。
    n = len(path)
    if n < 3:
        return 0.0

    # 前后各取 ds 弧长对应的点
    i_prev = max(0, index - max(1, int(ds / 0.01)))
    i_next = min(n - 1, index + max(1, int(ds / 0.01)))

    x0, y0 = path[i_prev]
    x1, y1 = path[index]
    x2, y2 = path[i_next]

    # 三点确定圆的曲率
    a = np.hypot(x1 - x0, y1 - y0)
    b = np.hypot(x2 - x1, y2 - y1)
    c = np.hypot(x2 - x0, y2 - y0)

    if a * b * c < 1e-9:
        return 0.0

    # 用叉积判断弯曲方向（正=左转，负=右转）
    cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)

    # Heron公式求曲率半径，取倒数
    s = (a + b + c) / 2.0
    area_sq = s * (s - a) * (s - b) * (s - c)
    if area_sq <= 0:
        return 0.0

    curvature = 4.0 * np.sqrt(area_sq) / (a * b * c)
    # 带上符号
    return curvature if cross > 0 else -curvature


def compute_path_length(path):
    #计算路径总长度m
    if len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(path)):
        total += np.hypot(path[i][0] - path[i-1][0],
                         path[i][1] - path[i-1][1])
    return total


def compute_path_tangent(path, index):
    #计算路径在 index 处的切线方向角
    n = len(path)
    if n < 2:
        return 0.0

    if index <= 0:
        i0, i1 = 0, min(1, n - 1)
    elif index >= n - 1:
        i0, i1 = n - 2, n - 1
    else:
        i0, i1 = index - 1, index + 1

    dx = path[i1][0] - path[i0][0]
    dy = path[i1][1] - path[i0][1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return 0.0
    return np.arctan2(dy, dx)


# 保留旧的 get_reference_path 供可能的兼容使用
def get_reference_path(t):
    #旧的基于时间的路径生成（保留兼容）
    from config import PATH_TYPE, CIRCLE_RADIUS
    if PATH_TYPE == "circle":
        omega = 0.3
        x_ref = CIRCLE_RADIUS * np.cos(omega * t)
        y_ref = CIRCLE_RADIUS * np.sin(omega * t)
        theta_ref = omega * t + np.pi / 2
    else:
        x_ref = 0.3 * t
        y_ref = 0.2 * np.sin(0.8 * t)
        theta_ref = np.arctan2(0.2 * 0.8 * np.cos(0.8 * t), 0.3)
    return x_ref, y_ref, theta_ref
