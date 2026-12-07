"""인술 그래픽 이펙트 (OpenCV + numpy, 실시간)

각 이펙트는 update(frame, ctx) 를 매 프레임 호출받아 frame 위에 그리고,
끝나면 False 를 반환합니다.
ctx = {"t": 현재시각, "lms": (2,21,3), "present": (2,), "seg": 함수() -> 사람 마스크(H,W) float}
"""
import math
import random

import cv2
import numpy as np

import common as C


# ---------------------------------------------------------------------------
# 공용 도우미
# ---------------------------------------------------------------------------
def add_glow(frame, layer, gain=1.6, sigma=9, down=4):
    """layer(uint8 BGR)를 frame에 더하고, 흐린 사본을 한 번 더 더해 빛 번짐 효과."""
    H, W = frame.shape[:2]
    small = cv2.resize(layer, (W // down, H // down), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    glow = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    cv2.add(frame, layer, dst=frame)
    cv2.add(frame, cv2.convertScaleAbs(glow, alpha=gain), dst=frame)


def shake(frame, amount):
    if amount < 1:
        return frame
    dx, dy = random.randint(-int(amount), int(amount)), random.randint(-int(amount), int(amount))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT)


def tint(frame, color, a):
    if a <= 0:
        return
    over = np.empty_like(frame); over[:] = color
    cv2.addWeighted(frame, 1 - a, over, a, 0, dst=frame)


def _fire_lut():
    stops = [(0.0, (0, 0, 0)), (0.25, (0, 0, 160)), (0.5, (0, 90, 255)),
             (0.75, (40, 200, 255)), (0.9, (170, 245, 255)), (1.0, (255, 255, 255))]
    lut = np.zeros((256, 3), np.uint8)
    for i in range(256):
        v = i / 255.0
        for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
            if a <= v <= b:
                k = (v - a) / (b - a)
                lut[i] = [int(ca[j] + (cb[j] - ca[j]) * k) for j in range(3)]
                break
    return lut


FIRE_LUT = _fire_lut()


def fire_blobs(shape, blobs, t, down=4, turbulence=1.0):
    """여러 불덩이 [(cx, cy, R), ...](픽셀)를 하나의 일렁이는 불 레이어(uint8 BGR, 전체 해상도)로."""
    H, W = shape[:2]
    h, w = H // down, W // down
    inten = np.zeros((h, w), np.float32)
    tb = turbulence
    for k, (bx, by, br) in enumerate(blobs):
        cx, cy, R = bx / down, by / down, max(br / down, 1.0)
        x0, x1 = int(max(0, cx - R * 1.6)), int(min(w, cx + R * 1.6 + 1))
        y0, y1 = int(max(0, cy - R * 2.0)), int(min(h, cy + R * 1.4 + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        d = np.sqrt(dx * dx + dy * dy) + 1e-3
        th = np.arctan2(dy, dx)
        ph = k * 1.7
        r_eff = R * (1 + tb * (0.13 * np.sin(5 * th + 7 * t + ph) + 0.08 * np.sin(11 * th - 9 * t + ph)
                               + 0.06 * np.sin(17 * th + 13 * t)))
        r_eff = r_eff * (1 + 0.25 * tb * np.clip(-dy / d, 0, 1))  # 위쪽으로 불길이 더 솟도록
        ripple = 0.08 * np.sin(d / R * 14 - t * 12 + ph)
        v = np.clip((1 - d / r_eff + ripple) * 1.7, 0, 1) ** 0.9
        np.maximum(inten[y0:y1, x0:x1], v, out=inten[y0:y1, x0:x1])
    out = FIRE_LUT[(inten * 255).astype(np.uint8)]
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)


def fire_blob(shape, center, radius, t, down=4, turbulence=1.0):
    return fire_blobs(shape, [(center[0], center[1], radius)], t, down, turbulence)


def mouth_anchor(ctx):
    """입 위치(px), 얼굴 폭(px), 얼굴이 향하는 화면 방향(dx,dy). 얼굴이 없으면 None."""
    f = ctx.get("face")
    return f() if f else None


class Particles:
    """간단한 파티클 시스템 (불씨, 스파크 등 발광형)"""

    def __init__(self):
        self.p = []  # [x, y, vx, vy, life, max_life, size, color, drag, gravity]

    def emit(self, x, y, vx, vy, life, size, color, drag=0.98, gravity=0.0):
        self.p.append([x, y, vx, vy, life, life, size, color, drag, gravity])

    def step(self, dt):
        alive = []
        for q in self.p:
            q[4] -= dt
            if q[4] <= 0:
                continue
            q[2] *= q[8]; q[3] = q[3] * q[8] + q[9] * dt
            q[0] += q[2] * dt; q[1] += q[3] * dt
            alive.append(q)
        self.p = alive

    def draw(self, layer):
        for x, y, vx, vy, life, ml, size, col, *_ in self.p:
            k = life / ml
            c = tuple(int(v * k) for v in col)
            cv2.circle(layer, (int(x), int(y)), max(1, int(size * (0.4 + 0.6 * k))), c, -1, cv2.LINE_AA)


class Smoke:
    """회색 연기 (알파 블렌딩)"""

    def __init__(self):
        self.p = []  # [x, y, vx, vy, r, dr, life, max_life, gray]

    def burst(self, x, y, n, spread, speed, r=30, life=1.4, up=0.0):
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            s = random.uniform(0.3, 1.0) * speed
            self.p.append([x + random.uniform(-spread, spread), y + random.uniform(-spread, spread) * 0.5,
                           math.cos(a) * s, math.sin(a) * s * 0.6 - up,
                           r * random.uniform(0.6, 1.3), r * random.uniform(0.8, 1.6),
                           life * random.uniform(0.7, 1.2), life, random.randint(170, 235)])

    def step(self, dt):
        alive = []
        for q in self.p:
            q[6] -= dt
            if q[6] <= 0:
                continue
            q[2] *= 0.94; q[3] *= 0.94
            q[0] += q[2] * dt; q[1] += q[3] * dt
            q[4] += q[5] * dt
            alive.append(q)
        self.p = alive

    def draw(self, frame, down=2):
        if not self.p:
            return
        H, W = frame.shape[:2]
        h, w = H // down, W // down
        mask = np.zeros((h, w), np.uint8)
        col = np.zeros((h, w), np.uint8)
        for x, y, vx, vy, r, dr, life, ml, g in sorted(self.p, key=lambda q: -q[6]):
            k = min(1.0, life / ml * 1.6)
            c = (int(x / down), int(y / down))
            rr = max(1, int(r / down))
            cv2.circle(mask, c, rr, int(255 * k), -1, cv2.LINE_AA)
            cv2.circle(col, c, rr, g, -1, cv2.LINE_AA)
            cv2.circle(col, (c[0] - rr // 4, c[1] - rr // 4), max(1, rr // 2), min(255, g + 20), -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), 6)
        col = cv2.GaussianBlur(col, (0, 0), 4)
        mask = cv2.resize(mask, (W, H)).astype(np.float32)[:, :, None] / 255.0
        col = cv2.resize(col, (W, H)).astype(np.float32)[:, :, None]
        f = frame.astype(np.float32)
        frame[:] = (f * (1 - mask) + col * mask).astype(np.uint8)


def lightning(p0, p1, disp, depth=5):
    pts = [np.array(p0, np.float32), np.array(p1, np.float32)]
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            m = (a + b) / 2
            d = b - a
            n = np.array([-d[1], d[0]], np.float32)
            n /= (np.linalg.norm(n) + 1e-6)
            m = m + n * random.uniform(-disp, disp)
            new += [m, b]
        pts = new
        disp *= 0.55
    return np.array(pts, np.int32)


class Anchor:
    """이펙트가 따라다닐 기준점. 매 프레임 갱신되며 이펙트는 이 위치를 기준으로 그려집니다.

    kind:
      "mouth" : 입 (Face Mesh)          → 화둔 계열
      "hand"  : 한 손의 손바닥 중심     → 치도리, 나선환 (처음 고른 손을 계속 따라감)
      "hands" : 두 손의 중심            → 통령술
      None    : 따라가지 않음
    pos  : 화면 좌표(px)
    unit : 크기 기준(px). 손 = 손목~중지 뿌리 길이, 입 = 얼굴 폭의 절반 → 둘이 비슷한 크기
    dir  : 입일 때 얼굴이 향하는 방향(정면이면 0)
    따라가던 대상을 놓치면 마지막 위치에 머물고, 처음부터 없으면 다른 대상(입↔손)으로 대체합니다.
    """
    FOLLOW = 0.65  # 클수록 빠르게 따라감(지연↓, 떨림↑)

    def __init__(self, kind, ctx, W, H):
        self.kind, self.W, self.H = kind, W, H
        self.pos, self.unit = None, H * 0.1
        self.dir = np.zeros(2, np.float32)
        self.found = False
        self.update(ctx)

    def _hand(self, ctx):
        pres = ctx["present"]
        idx = [i for i in range(2) if pres[i] > 0.5]
        if not idx:
            return None
        cands = [(C.palm_center_px(ctx["lms"][i], ctx["shape"]).astype(np.float32),
                  C.palm_size_px(ctx["lms"][i], ctx["shape"])) for i in idx]
        if self.pos is not None and self.found:      # 따라가던 손에 가장 가까운 손
            return min(cands, key=lambda c: float(np.linalg.norm(c[0] - self.pos)))
        return cands[-1]                             # 처음엔 화면 오른쪽 손(거울 모드 = 오른손)

    def _hands(self, ctx):
        pres = ctx["present"]
        idx = [i for i in range(2) if pres[i] > 0.5]
        if not idx:
            return None
        pts = [C.palm_center_px(ctx["lms"][i], ctx["shape"]).astype(np.float32) for i in idx]
        sz = [C.palm_size_px(ctx["lms"][i], ctx["shape"]) for i in idx]
        return np.mean(pts, axis=0), float(np.mean(sz))

    def _mouth(self, ctx):
        f = ctx.get("face")
        f = f() if f else None
        if f is None:
            return None
        return np.array(f["mouth"], np.float32), f["size"] * 0.5, f["dir"]

    def update(self, ctx):
        if self.kind is None:
            return self.pos
        d = None
        if self.kind == "mouth":
            r = self._mouth(ctx)
            if r is not None:
                p, u, d = r
        else:
            r = self._hand(ctx) if self.kind == "hand" else self._hands(ctx)
            if r is not None:
                p, u = r
        if r is not None:
            k = self.FOLLOW if self.found else 1.0
            self.pos = p if self.pos is None or not self.found else (1 - k) * self.pos + k * p
            self.unit = (1 - k) * self.unit + k * u
            if d is not None:
                self.dir = (1 - k) * self.dir + k * d
            self.found = True
        elif self.pos is None:                       # 대상이 처음부터 없음 → 대체
            if self.kind == "mouth":
                r2 = self._hands(ctx)
                self.pos = (r2[0] - np.array([0, self.H * 0.12], np.float32)) if r2 else \
                    np.array([self.W / 2, self.H * 0.4], np.float32)
            else:
                r2 = self._mouth(ctx)
                self.pos = r2[0] if r2 else np.array([self.W * 0.6, self.H * 0.6], np.float32)
        return self.pos

    def travel(self):
        """얼굴이 향한 쪽 화면 방향 벡터(길이 0~1). 입이 아니면 0."""
        d = self.dir * 2.5
        n = float(np.linalg.norm(d))
        return d / n if n > 1 else d


def hands_center(ctx):
    pres = ctx["present"]
    pts = [C.palm_center_px(ctx["lms"][i], ctx["shape"]) for i in range(2) if pres[i] > 0.5]
    if not pts:
        return None
    return np.mean(pts, axis=0).astype(int)


# ---------------------------------------------------------------------------
# 이펙트 베이스
# ---------------------------------------------------------------------------
class Effect:
    duration = 4.0
    ANCHOR = None   # "mouth" | "hand" | "hands" | None  ← 바꾸면 이펙트가 따라가는 대상이 바뀜

    def __init__(self, name, color, ctx):
        self.name, self.color = name, color
        self.t0 = ctx["t"]
        self.last = ctx["t"]
        H, W = ctx["shape"][:2]
        self.W, self.H = W, H
        self.anc = Anchor(self.ANCHOR, ctx, W, H)

    def age(self, ctx):
        return ctx["t"] - self.t0

    def update(self, frame, ctx):
        dt = min(0.1, ctx["t"] - self.last)
        self.last = ctx["t"]
        a = self.age(ctx)
        self.anc.update(ctx)
        out = self.render(frame, ctx, a, dt)
        if out is not None:
            frame[:] = out
        self.banner(frame, a)
        return a < self.duration

    def banner(self, frame, a):
        if a > self.duration - 0.3:
            alpha = max(0.0, (self.duration - a) / 0.3)
        else:
            alpha = min(1.0, a / 0.25)
        size = int(64 * (1.0 + 0.6 * max(0.0, 0.25 - a) / 0.25))
        C.put_text(frame, self.name, (self.W // 2, int(self.H * 0.06)), size, self.color, stroke=4,
                   anchor="ct", bold=True, alpha_mul=alpha)

    def render(self, frame, ctx, a, dt):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. 화둔 · 호화구의 술 : 입에서 거대한 불덩어리를 뿜음
# ---------------------------------------------------------------------------
class FireBall(Effect):
    duration = 4.8
    ANCHOR = "mouth"
    CHARGE, BREATH_END = 0.6, 3.7

    def __init__(self, *a):
        super().__init__(*a)
        self.parts = Particles()

    def render(self, frame, ctx, a, dt):
        m = self.anc.pos
        F = self.anc.unit * 2
        layer_blobs = []
        if a < self.CHARGE:                       # 입 앞에 불씨를 모음
            k = a / self.CHARGE
            ball_c, R = m, F * (0.06 + 0.14 * k)
            layer_blobs.append((m[0], m[1], R))
            for _ in range(5):                    # 빨려 들어오는 불씨
                ang = random.uniform(0, 2 * math.pi); r0 = F * random.uniform(0.6, 1.1)
                self.parts.emit(m[0] + math.cos(ang) * r0, m[1] + math.sin(ang) * r0,
                                -math.cos(ang) * r0 * 3, -math.sin(ang) * r0 * 3, 0.3, random.uniform(2, 4),
                                (60, 200, 255), drag=0.97)
            fade = 1.0
        else:
            k = min(1.0, (a - self.CHARGE) / 0.7)
            ease = 1 - (1 - k) ** 3
            out = 0.0 if a < self.BREATH_END else min(1.0, (a - self.BREATH_END) / (self.duration - self.BREATH_END))
            fade = 1 - out
            R = F * 0.2 + self.H * 0.42 * ease
            tv = self.anc.travel()
            ball_c = m + tv * self.H * 0.45 * ease + np.array([0, F * 0.4 * ease], np.float32) \
                + tv * self.H * 0.3 * out - np.array([0, self.H * 0.1 * out], np.float32)
            R *= (1 - 0.5 * out)
            # 입 → 불덩이를 잇는 불줄기 (끝날 땐 입 쪽부터 끊김)
            n = 6
            for i in range(n):
                u = i / (n - 1)
                if u < out * 1.5:
                    continue
                p = m * (1 - u) + ball_c * u
                r = F * 0.18 * (1 - u) + R * (u ** 1.5)
                layer_blobs.append((p[0], p[1], r * (0.9 + 0.2 * random.random())))
        layer = fire_blobs(frame.shape, layer_blobs, a)
        if fade < 1:
            layer = cv2.convertScaleAbs(layer, alpha=fade)
        if a >= self.CHARGE:                      # 튀는 불씨
            for _ in range(14 if a < self.BREATH_END else 3):
                ang = random.uniform(0, 2 * math.pi); sp = random.uniform(150, 650)
                self.parts.emit(ball_c[0] + math.cos(ang) * R * 0.6, ball_c[1] + math.sin(ang) * R * 0.6,
                                math.cos(ang) * sp, math.sin(ang) * sp - 150, random.uniform(0.4, 1.0),
                                random.uniform(2, 6), (60, random.randint(150, 230), 255), drag=0.96, gravity=-200)
        self.parts.step(dt)
        self.parts.draw(layer)
        tint(frame, (0, 60, 160), 0.25 * fade * min(1, a / self.CHARGE))
        add_glow(frame, layer, gain=1.2 * fade, sigma=10)
        breathing = self.CHARGE < a < self.BREATH_END
        return shake(frame, 10 if breathing else 0)


# ---------------------------------------------------------------------------
# 2. 화둔 · 봉선화의 술 : 입에서 작은 불덩어리를 연달아 뿜음
# ---------------------------------------------------------------------------
class Phoenix(Effect):
    duration = 4.2
    ANCHOR = "mouth"

    def __init__(self, *a):
        super().__init__(*a)
        self.balls = []
        n = 8
        base = random.uniform(0, 2 * math.pi)
        for i in range(n):
            self.balls.append({"p": None, "v": None, "ang": base + i * 2 * math.pi / n + random.uniform(-0.25, 0.25),
                               "sp": random.uniform(260, 460), "delay": 0.2 + i * 0.16 + random.uniform(0, 0.06),
                               "ph": random.uniform(0, 10)})
        self.parts = Particles()

    def render(self, frame, ctx, a, dt):
        m = self.anc.pos
        F = self.anc.unit * 2
        tv = self.anc.travel()
        layer = np.zeros_like(frame)
        flash = 0.0
        for b in self.balls:
            if a < b["delay"]:
                continue
            life = a - b["delay"]
            if b["p"] is None:                    # 입에서 발사
                b["p"] = m.copy()
                v = np.array([math.cos(b["ang"]), math.sin(b["ang"]) * 0.75], np.float32) * b["sp"]
                b["v"] = v + tv * 500
            if life < 0.12:
                flash = max(flash, 1 - life / 0.12)
            b["v"] *= 0.995
            b["v"][1] += 50 * dt
            b["p"] += b["v"] * dt
            fade = max(0.0, 1 - max(0.0, life - 2.4) / 0.6)
            if fade <= 0:
                continue
            x, y = b["p"]
            grow = min(1.0, life / 1.2)           # 다가오는 느낌으로 점점 커짐
            for _ in range(4):
                self.parts.emit(x + random.uniform(-8, 8), y + random.uniform(-8, 8),
                                -b["v"][0] * 0.15 + random.uniform(-40, 40), -b["v"][1] * 0.15 + random.uniform(-40, 40),
                                random.uniform(0.2, 0.5), random.uniform(3, 6) + 5 * grow,
                                (20, random.randint(110, 200), 255), drag=0.9)
            R = F * (0.08 + 0.22 * grow) * (1 + 0.15 * math.sin(life * 20 + b["ph"]))
            c = (int(x), int(y))
            cv2.circle(layer, c, max(1, int(R)), (0, int(110 * fade), int(255 * fade)), -1, cv2.LINE_AA)
            cv2.circle(layer, c, max(1, int(R * 0.65)), (int(60 * fade), int(210 * fade), int(255 * fade)), -1,
                       cv2.LINE_AA)
            cv2.circle(layer, c, max(1, int(R * 0.3)), (int(230 * fade), int(250 * fade), int(255 * fade)), -1,
                       cv2.LINE_AA)
        # 입가의 불꽃 (발사할 때마다 번쩍)
        if a < self.balls[-1]["delay"] + 0.2:
            r = F * (0.1 + 0.12 * flash + 0.03 * math.sin(a * 40))
            cv2.circle(layer, (int(m[0]), int(m[1])), max(1, int(r)), (40, 170, 255), -1, cv2.LINE_AA)
            cv2.circle(layer, (int(m[0]), int(m[1])), max(1, int(r * 0.5)), (200, 245, 255), -1, cv2.LINE_AA)
        self.parts.step(dt)
        self.parts.draw(layer)
        tint(frame, (0, 40, 120), 0.18 * max(0.0, 1 - a / self.duration))
        add_glow(frame, layer, gain=1.5, sigma=8)
        return None


# ---------------------------------------------------------------------------
# 3. 치도리 : 손을 따라다니는 번개
# ---------------------------------------------------------------------------
class Chidori(Effect):
    duration = 7.0
    ANCHOR = "hand"

    def __init__(self, *a):
        super().__init__(*a)
        self.parts = Particles()

    def render(self, frame, ctx, a, dt):
        grow = min(1.0, a / 0.6)
        fade = 1.0 if a < self.duration - 0.6 else max(0.0, (self.duration - a) / 0.6)
        S = self.anc.unit * (0.6 + 0.9 * grow)
        cx, cy = self.anc.pos
        layer = np.zeros_like(frame)
        # 손 주변 번개 다발
        nb = int(10 * grow) + 3
        for _ in range(nb):
            ang = random.uniform(0, 2 * math.pi)
            L = S * random.uniform(0.8, 2.6)
            p0 = (cx + math.cos(ang) * S * 0.2, cy + math.sin(ang) * S * 0.2)
            p1 = (cx + math.cos(ang) * L, cy + math.sin(ang) * L)
            pts = lightning(p0, p1, L * 0.25, depth=4)
            cv2.polylines(layer, [pts], False, (int(255 * fade), int(140 * fade), int(40 * fade)), 5, cv2.LINE_AA)
            cv2.polylines(layer, [pts], False, (int(255 * fade), int(240 * fade), int(220 * fade)), 2, cv2.LINE_AA)
        # 가끔 멀리 뻗는 큰 번개
        if random.random() < 0.35 * grow:
            ang = random.uniform(0, 2 * math.pi)
            L = random.uniform(2.5, 6) * S
            pts = lightning((cx, cy), (cx + math.cos(ang) * L, cy + math.sin(ang) * L), L * 0.2, depth=6)
            cv2.polylines(layer, [pts], False, (int(255 * fade), int(160 * fade), int(60 * fade)), 6, cv2.LINE_AA)
            cv2.polylines(layer, [pts], False, (int(255 * fade), int(255 * fade), int(255 * fade)), 2, cv2.LINE_AA)
        # 중심 빛
        cv2.circle(layer, (int(cx), int(cy)), int(S * 0.55), (int(255 * fade), int(150 * fade), int(50 * fade)), -1,
                   cv2.LINE_AA)
        cv2.circle(layer, (int(cx), int(cy)), int(S * 0.3), (int(255 * fade), int(250 * fade), int(240 * fade)), -1,
                   cv2.LINE_AA)
        for _ in range(6):
            ang = random.uniform(0, 2 * math.pi); sp = random.uniform(200, 700)
            self.parts.emit(cx, cy, math.cos(ang) * sp, math.sin(ang) * sp, random.uniform(0.1, 0.3), 2,
                            (255, 230, 200), drag=0.9)
        self.parts.step(dt)
        self.parts.draw(layer)
        flicker = random.uniform(0.15, 0.35) * fade * grow
        tint(frame, (90, 30, 10), flicker)
        add_glow(frame, layer, gain=1.8, sigma=10)
        return None


# ---------------------------------------------------------------------------
# 4. 나선환 : 손바닥 위에서 회전하는 차크라 구체
# ---------------------------------------------------------------------------
class Rasengan(Effect):
    duration = 7.0

    ANCHOR = "hand"

    def __init__(self, *a):
        super().__init__(*a)
        self.parts = Particles()
        self.rings = [(random.uniform(0, 180), random.uniform(0.25, 0.95), random.choice([-1, 1]) * random.uniform(500, 1100),
                       random.uniform(0.75, 1.0)) for _ in range(9)]

    def render(self, frame, ctx, a, dt):
        grow = min(1.0, a / 0.9)
        fade = 1.0 if a < self.duration - 0.6 else max(0.0, (self.duration - a) / 0.6)
        U = self.anc.unit
        R = U * (0.3 + 1.0 * grow) * (1 + 0.04 * math.sin(a * 30))
        lift = U * 1.1 if self.ANCHOR == "hand" else 0.0  # 손바닥 위로 살짝 띄움
        cx, cy = self.anc.pos[0], self.anc.pos[1] - lift
        c = (int(cx), int(cy))
        layer = np.zeros_like(frame)
        # 구체 몸통 (안쪽일수록 밝게)
        for k, col in ((1.0, (110, 35, 0)), (0.8, (170, 70, 10)), (0.55, (220, 130, 40)), (0.28, (255, 225, 180))):
            cv2.circle(layer, c, max(1, int(R * k)), tuple(int(v * fade) for v in col), -1, cv2.LINE_AA)
        # 회전하는 고리들 (기울어진 타원 → 입체감)
        for base, flat, speed, rk in self.rings:
            rot = (base + a * speed * 0.15) % 360
            start = (a * speed) % 360
            axes = (max(1, int(R * rk)), max(1, int(R * rk * flat)))
            cv2.ellipse(layer, c, axes, rot, start, start + 220, tuple(int(v * fade) for v in (255, 230, 170)), 2,
                        cv2.LINE_AA)
            cv2.ellipse(layer, c, axes, rot, start + 240, start + 300, tuple(int(v * fade) for v in (255, 255, 255)), 3,
                        cv2.LINE_AA)
        # 바깥으로 휘몰아치는 바람 줄기
        for i in range(6):
            ang0 = a * 9 + i * math.pi / 3
            pts = []
            for j in range(12):
                ang = ang0 + j * 0.18
                rr = R * (1.05 + 0.04 * j)
                pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr * 0.9))
            cv2.polylines(layer, [np.array(pts, np.int32)], False, tuple(int(v * fade * 0.7) for v in (255, 200, 120)),
                          2, cv2.LINE_AA)
        for _ in range(5):
            ang = random.uniform(0, 2 * math.pi)
            self.parts.emit(cx + math.cos(ang) * R, cy + math.sin(ang) * R,
                            -math.sin(ang) * 500, math.cos(ang) * 500, random.uniform(0.15, 0.35), 2,
                            (255, 220, 150), drag=0.85)
        self.parts.step(dt)
        self.parts.draw(layer)
        add_glow(frame, layer, gain=0.9, sigma=9)
        return None


# ---------------------------------------------------------------------------
# 5. 그림자 분신술 : 연기와 함께 분신 등장 (사람 분할 마스크 이용)
# ---------------------------------------------------------------------------
class ShadowClone(Effect):
    duration = 7.0
    CLONES = [(-0.42, 0.72, 0.7), (0.42, 0.72, 0.7), (-0.24, 0.88, 0.85), (0.24, 0.88, 0.85)]  # (x오프셋, 스케일, 밝기)

    def __init__(self, *a):
        super().__init__(*a)
        self.smoke = Smoke()
        self.poofed_in = False
        self.poofed_out = False

    def _clone_centers(self, cx):
        return [(cx + dx * self.W, s) for dx, s, _ in self.CLONES]

    def render(self, frame, ctx, a, dt):
        mask = ctx["seg"]()
        if mask is None:
            mask = np.zeros(frame.shape[:2], np.float32)
        m = np.clip((mask - 0.35) / 0.3, 0, 1).astype(np.float32)
        cols = np.where(m.sum(axis=0) > 5)[0]
        cx = float(cols.mean()) if len(cols) else self.W / 2
        if not self.poofed_in:
            for x, s in self._clone_centers(cx):
                self.smoke.burst(x, self.H * 0.55, 18, 60 * s, 260, r=55 * s, life=1.2, up=40)
            self.poofed_in = True
        if a > self.duration - 1.0 and not self.poofed_out:
            for x, s in self._clone_centers(cx):
                self.smoke.burst(x, self.H * 0.55, 18, 60 * s, 260, r=55 * s, life=1.0, up=40)
            self.poofed_out = True
        appear = 0.35 < a < self.duration - 0.75
        out = frame.copy()
        if appear:
            for dx, s, bright in self.CLONES:  # 먼 분신부터
                tx = cx + dx * self.W
                M = np.float32([[s, 0, tx - s * cx], [0, s, self.H - s * self.H]])
                wf = cv2.warpAffine(frame, M, (self.W, self.H))
                if bright < 1:
                    wf = cv2.convertScaleAbs(wf, alpha=bright)
                wm = cv2.warpAffine(m, M, (self.W, self.H))
                out = cv2.blendLinear(wf, out, wm, 1.0 - wm)
            out = cv2.blendLinear(frame, out, m, 1.0 - m)
        self.smoke.step(dt)
        self.smoke.draw(out)
        return out


# ---------------------------------------------------------------------------
# 6. 통령술 : 바닥에 술식 → 거대한 연기 폭발
# ---------------------------------------------------------------------------
class Summon(Effect):
    duration = 4.5

    def __init__(self, *a):
        super().__init__(*a)
        self.smoke = Smoke()
        self.boom = False
        self.cy = int(self.H * 0.86)

    ANCHOR = "hands"

    def render(self, frame, ctx, a, dt):
        if not self.boom:  # 펑 하기 전까지 진형이 손 아래(바닥)를 따라감
            self.cx = int(self.anc.pos[0])
        cx, cy = self.cx, self.cy
        out = frame
        # 술식 진형
        if a < 2.2:
            grow = min(1.0, a / 0.9)
            rx = int(self.W * 0.33 * grow) + 1
            ry = max(1, int(rx * 0.22))
            layer = np.zeros_like(frame)
            ink = np.zeros(frame.shape[:2], np.uint8)
            for k in (1.0, 0.8, 0.45):
                cv2.ellipse(ink, (cx, cy), (int(rx * k), int(ry * k)), 0, 0, 360, 255, 3, cv2.LINE_AA)
            for i in range(16):  # 방사형 글자 획
                ang = i * math.pi / 8 + a * 0.5
                x1, y1 = cx + math.cos(ang) * rx * 0.5, cy + math.sin(ang) * ry * 0.5
                x2, y2 = cx + math.cos(ang) * rx * 1.6, cy + math.sin(ang) * ry * 1.6
                cv2.line(ink, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2, cv2.LINE_AA)
                for j in range(3):
                    tx = x1 + (x2 - x1) * (0.3 + j * 0.22); ty = y1 + (y2 - y1) * (0.3 + j * 0.22)
                    cv2.line(ink, (int(tx - 6), int(ty)), (int(tx + 6), int(ty)), 255, 2, cv2.LINE_AA)
            a_ink = (ink.astype(np.float32) / 255.0 * 0.85)[:, :, None]
            out = (frame.astype(np.float32) * (1 - a_ink) + np.array([20, 10, 30], np.float32) * a_ink).astype(np.uint8)
            cv2.ellipse(layer, (cx, cy), (rx, ry), 0, 0, 360, (200, 60, 120), 4, cv2.LINE_AA)
            add_glow(out, layer, gain=1.5, sigma=8)
        if a > 1.1 and not self.boom:
            self.smoke.burst(cx, cy - 40, 70, self.W * 0.18, 700, r=90, life=2.2, up=420)
            self.smoke.burst(cx, cy - self.H * 0.3, 40, self.W * 0.15, 400, r=120, life=2.4, up=200)
            self.boom = True
        self.smoke.step(dt)
        self.smoke.draw(out)
        if 1.1 < a < 2.0:
            out = shake(out, 18 * (2.0 - a))
            C.put_text(out, "펑!", (cx, int(self.H * 0.42)), int(150 + 80 * (a - 1.1)), (255, 255, 255), stroke=8,
                       anchor="cc", bold=True, alpha_mul=max(0.0, 1 - (a - 1.1) / 0.9))
        return out


EFFECTS = {
    "fireball": FireBall,
    "phoenix": Phoenix,
    "chidori": Chidori,
    "rasengan": Rasengan,
    "clone": ShadowClone,
    "summon": Summon,
}
