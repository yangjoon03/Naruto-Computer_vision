"""공통 모듈: 인(印) / 인술 정의, 손 랜드마크 추출, 특징 벡터, 넘파이 MLP, 한글 텍스트 렌더링."""
import os
import time
from functools import lru_cache

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_PATH = os.path.join(ROOT, "models", "seal_mlp.npz")

ASSET_DIR = os.path.join(ROOT, "assets", "seals")

# ---------------------------------------------------------------------------
# 인(印) 정의 : 십이지 12인 + 십자인(그림자 분신술) + 나선환 자세(한 손)
# hands = 이 인을 할 때 화면에 보여야 하는 손 개수 (수집 화면 경고용)
# '인이 아닌 손'은 따로 학습하지 않고, 실행 시 확신도·거리 기준으로 걸러냅니다.
# 그림: assets/seals/<id>.png (없으면 한자 카드로 대신 그림)
# ---------------------------------------------------------------------------
SEALS = [
    # id,       한글,        한자, hands, 만드는 법(그림과 함께 표시)
    ("rat",    "쥐",         "子", 2, "한 손 검지·중지를 세우고 다른 손이 그 두 손가락을 감싸 쥠"),
    ("ox",     "소",         "丑", 2, "한 손은 검지·중지를 세우고, 다른 손 검지·중지를 가로로 대어 ㅗ자"),
    ("tiger",  "호랑이",     "寅", 2, "깍지 끼고 양손 검지·중지만 모아 위로 세움"),
    ("hare",   "토끼",       "卯", 2, "두 손을 가로로 포갬. 위 손은 검지를 옆으로 뻗음"),
    ("dragon", "용",         "辰", 2, "깍지 낀 손을 둥글게 오므려 손끝을 맞댐"),
    ("snake",  "뱀",         "巳", 2, "손가락을 깍지 끼워 손바닥을 맞잡음"),
    ("horse",  "말",         "午", 2, "양손 검지끼리, 엄지끼리 맞대 위로 향한 삼각형"),
    ("ram",    "염소",       "未", 2, "한 손 검지·중지를 세우고 다른 손 검지·중지를 앞에 겹쳐 감쌈"),
    ("monkey", "원숭이",     "申", 2, "두 손을 가로로 엇갈려 포갬 (손바닥이 서로 반대 방향)"),
    ("bird",   "닭",         "酉", 2, "두 손바닥을 맞대고 손끝을 위로 (합장)"),
    ("dog",    "개",         "戌", 2, "주먹 쥔 손 위에 다른 손바닥을 평평하게 덮음"),
    ("boar",   "돼지",       "亥", 2, "손등을 위로, 양손 손끝을 아래로 맞댐"),
    ("cross",  "십자인",     "十", 2, "양손 검지·중지를 세워 십자(+)로 교차 (그림자 분신술)"),
    ("rasen",  "나선환 자세", "螺", 1, "한 손만 보이게, 손바닥을 위로 펴고 공을 감싸 쥐듯 손가락을 살짝 오므림 (나선환)"),
]
SEAL_IDS = [s[0] for s in SEALS]
SEAL_NAME = {s[0]: s[1] for s in SEALS}
SEAL_HANJA = {s[0]: s[2] for s in SEALS}
SEAL_HANDS = {s[0]: s[3] for s in SEALS}
SEAL_HELP = {s[0]: s[4] for s in SEALS}

# ---------------------------------------------------------------------------
# 인술 정의
#   full  : 원작 순서
#   short : 줄인 순서 (MediaPipe가 구분하기 어려운 쥐/돼지/말/닭 없이)
# 학습한 인에 full 순서의 인이 모두 있으면 full, 아니면 short를 씁니다.
# (naruto.py --short 로 항상 short 사용)
# ---------------------------------------------------------------------------
JUTSU_DEFS = [
    # id,         이름,                 full,                                                  short,                                색(BGR)
    ("fireball", "화둔 · 호화구의 술", ["snake", "ram", "monkey", "boar", "horse", "tiger"], ["snake", "ram", "monkey", "tiger"], (0, 120, 255)),
    ("phoenix",  "화둔 · 봉선화의 술", ["rat", "tiger", "dog", "ox", "hare", "tiger"],      ["dog", "ox", "hare", "tiger"],      (0, 60, 255)),
    ("chidori",  "치도리",             ["ox", "hare", "monkey"],                             ["ox", "hare", "monkey"],            (255, 220, 120)),
    ("rasengan", "나선환",             ["rasen"],                                            ["rasen"],                           (255, 170, 40)),
    ("clone",    "그림자 분신술",      ["cross"],                                            ["cross"],                           (230, 230, 230)),
    ("summon",   "통령술 (소환술)",    ["boar", "dog", "bird", "monkey", "ram"],             ["dog", "monkey", "ram"],            (60, 60, 200)),
]


# 연계 발동: 위 순서 말고도, after 인술이 재생되는 동안 seq를 맺으면 그 인술로 바뀝니다.
# 나선환 = 나선환 자세, 또는 그림자 분신술 중에 십자인 (원작처럼 분신의 도움으로)
JUTSU_COMBO = {"rasengan": {"after": "clone", "seq": ["cross"]}}


def resolve_jutsu(available=None, short=False):
    """[(id, 이름, 인 순서, 색)] — 학습된 인(available)에 맞춰 full/short 순서를 고름."""
    out = []
    for jid, name, full, sh, col in JUTSU_DEFS:
        use_full = (not short) and (available is None or all(s in available for s in full))
        out.append((jid, name, list(full if use_full else sh), col))
    return out


JUTSU = resolve_jutsu()  # 기본값(원작 순서). 실제 실행 시엔 naruto.py가 다시 고름


# ---------------------------------------------------------------------------
# 손 랜드마크
# ---------------------------------------------------------------------------
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17
TIPS = [4, 8, 12, 16, 20]


def make_hands(static=False):
    import mediapipe as mp
    return mp.solutions.hands.Hands(
        static_image_mode=static,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )


def extract_landmarks(results, frame_shape):
    """MediaPipe 결과 → (2,21,3) 좌표, (2,) 존재 플래그.

    x는 화면 비율만큼 보정(x*W/H)해서 x/y 단위를 같게 만듭니다.
    손 순서는 handedness 대신 손목의 화면 x좌표(왼쪽 → 오른쪽)로 정렬합니다.
    (인을 맺으면 손이 겹쳐 handedness가 자주 뒤집히기 때문)
    """
    h, w = frame_shape[:2]
    aspect = w / float(h)
    lms = np.zeros((2, 21, 3), np.float32)
    present = np.zeros(2, np.float32)
    if not results.multi_hand_landmarks:
        return lms, present
    hands = []
    for hl in results.multi_hand_landmarks[:2]:
        p = np.array([[l.x * aspect, l.y, l.z * aspect] for l in hl.landmark], np.float32)
        hands.append(p)
    hands.sort(key=lambda p: p[WRIST, 0])
    for i, p in enumerate(hands):
        lms[i] = p
        present[i] = 1.0
    return lms, present


def to_pixels(hand_pts, frame_shape):
    """보정된 좌표 (21,3) → 화면 픽셀 (21,2) int"""
    h, w = frame_shape[:2]
    aspect = w / float(h)
    xy = np.stack([hand_pts[:, 0] / aspect * w, hand_pts[:, 1] * h], axis=1)
    return xy.astype(np.int32)


def palm_center_px(hand_pts, frame_shape):
    px = to_pixels(hand_pts, frame_shape)
    return px[[0, 5, 9, 13, 17]].mean(axis=0).astype(int)


def palm_size_px(hand_pts, frame_shape):
    px = to_pixels(hand_pts, frame_shape).astype(np.float32)
    return float(np.linalg.norm(px[0] - px[9]) + 1e-3)


def face_info(results, frame_shape):
    """FaceMesh 결과 → {"mouth": (x,y) px, "size": 얼굴 폭 px, "dir": 얼굴이 향하는 방향(정규화)} / None

    dir: 콧등(168) → 코끝(1) 벡터를 얼굴 폭으로 나눈 값. 정면이면 거의 (0,0),
    고개를 돌리면 그쪽으로 커집니다. 불을 뿜는 방향으로 사용.
    """
    if not results.multi_face_landmarks:
        return None
    h, w = frame_shape[:2]
    lm = results.multi_face_landmarks[0].landmark
    P = lambda i: np.array([lm[i].x * w, lm[i].y * h], np.float32)
    mouth = (P(13) + P(14)) / 2
    size = float(np.linalg.norm(P(234) - P(454))) + 1e-3
    d = (P(1) - P(168)) / size
    return {"mouth": mouth, "size": size, "dir": d,
            "open": float(np.linalg.norm(P(13) - P(14)) / size)}


# ---------------------------------------------------------------------------
# 특징 벡터 (위치·크기 불변 = 상대좌표)
# ---------------------------------------------------------------------------
def _palm_scale(p):
    a = np.linalg.norm(p[INDEX_MCP] - p[WRIST])
    b = np.linalg.norm(p[PINKY_MCP] - p[WRIST])
    c = np.linalg.norm(p[INDEX_MCP] - p[PINKY_MCP])
    return (a + b + c) / 3.0 + 1e-6


FEATURE_DIM = 2 + 63 * 4 + 25


def featurize(lms, present):
    """(2,21,3), (2,) → (FEATURE_DIM,)

    - present           : 손 존재 여부 2
    - local  (손마다)   : 손목 기준, 손바닥 크기로 나눈 좌표 63 x2  → 손 모양
    - global (손마다)   : 두 손 전체 중심 기준, 평균 손 크기로 나눈 좌표 63 x2 → 두 손의 상대 위치
    - cross             : 두 손 손끝끼리 거리 5x5 → 깍지/맞댐 구분
    화면 어디에 있든, 카메라와 거리가 얼마든 같은 값이 나오도록 정규화합니다.
    """
    f = np.zeros(FEATURE_DIM, np.float32)
    f[:2] = present
    idx = [i for i in range(2) if present[i] > 0.5]
    if not idx:
        return f
    scales = {i: _palm_scale(lms[i]) for i in idx}
    mean_scale = float(np.mean(list(scales.values())))
    center = np.concatenate([lms[i] for i in idx]).mean(axis=0)
    for i in idx:
        local = (lms[i] - lms[i][WRIST]) / scales[i]
        glob = (lms[i] - center) / mean_scale
        f[2 + 63 * i: 2 + 63 * (i + 1)] = local.ravel()
        f[2 + 126 + 63 * i: 2 + 126 + 63 * (i + 1)] = glob.ravel()
    if len(idx) == 2:
        t0 = lms[0][TIPS]
        t1 = lms[1][TIPS]
        d = np.linalg.norm(t0[:, None, :] - t1[None, :, :], axis=2) / mean_scale
        f[2 + 252:] = d.ravel()
    return f


def augment(lms, present, rng):
    """학습용 증강: 화면 평면 회전 ±15°, 미세 떨림."""
    out = lms.copy()
    idx = [i for i in range(2) if present[i] > 0.5]
    if not idx:
        return out
    pts = np.concatenate([out[i] for i in idx])
    c = pts.mean(axis=0)
    th = np.deg2rad(rng.uniform(-15, 15))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    scale = np.mean([_palm_scale(out[i]) for i in idx])
    for i in idx:
        xy = out[i][:, :2] - c[:2]
        out[i][:, :2] = xy @ R.T + c[:2]
        out[i] += rng.normal(0, 0.03 * scale, out[i].shape).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 넘파이 MLP (sklearn/torch 없이 동작)
# ---------------------------------------------------------------------------
class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.mean = None
        self.std = None
        self.labels = None

    def forward(self, X, train=False, drop=0.0, rng=None):
        acts = [X]
        masks = []
        h = X
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            if li < len(self.W) - 1:
                h = np.maximum(z, 0)
                if train and drop > 0:
                    m = (rng.random(h.shape) > drop).astype(np.float32) / (1 - drop)
                    h = h * m
                    masks.append(m)
                else:
                    masks.append(None)
            else:
                h = z
            acts.append(h)
        return acts, masks

    def predict_proba(self, X):
        X = (np.atleast_2d(X) - self.mean) / self.std
        logits = self.forward(X)[0][-1]
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y, epochs=80, lr=1e-3, batch=128, wd=1e-4, drop=0.2, seed=0, class_weight=None, log=True):
        rng = np.random.default_rng(seed)
        mW = [np.zeros_like(w) for w in self.W]; vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(b) for b in self.b]; vb = [np.zeros_like(b) for b in self.b]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        n = len(X)
        C = self.W[-1].shape[1]
        cw = np.ones(C, np.float32) if class_weight is None else class_weight.astype(np.float32)
        for ep in range(epochs):
            perm = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, batch):
                bi = perm[s:s + batch]
                xb, yb = X[bi], y[bi]
                acts, masks = self.forward(xb, train=True, drop=drop, rng=rng)
                logits = acts[-1]
                logits = logits - logits.max(axis=1, keepdims=True)
                p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
                w = cw[yb]
                tot += float(-(np.log(p[np.arange(len(yb)), yb] + 1e-9) * w).sum())
                g = p.copy(); g[np.arange(len(yb)), yb] -= 1; g *= (w / w.sum())[:, None]
                t += 1
                for li in range(len(self.W) - 1, -1, -1):
                    gW = acts[li].T @ g + wd * self.W[li]
                    gb = g.sum(axis=0)
                    if li > 0:
                        g = g @ self.W[li].T
                        g = g * (acts[li] > 0)
                        if masks[li - 1] is not None:
                            g = g * (masks[li - 1] > 0) / (1 - drop)
                    for P, G, M, V in ((self.W, gW, mW, vW), (self.b, gb, mb, vb)):
                        M[li] = b1 * M[li] + (1 - b1) * G
                        V[li] = b2 * V[li] + (1 - b2) * G * G
                        mh = M[li] / (1 - b1 ** t); vh = V[li] / (1 - b2 ** t)
                        P[li] -= lr * mh / (np.sqrt(vh) + eps)
            if log and (ep % 10 == 0 or ep == epochs - 1):
                print(f"  epoch {ep:3d}  loss {tot / n:.4f}")

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = {"mean": self.mean, "std": self.std, "labels": np.array(self.labels), "n": len(self.W)}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            d[f"W{i}"] = W; d[f"b{i}"] = b
        # 거리 기준 거르기용: 인마다 대표 샘플(정규화된 특징)과 허용 거리
        for lab, P in getattr(self, "protos", {}).items():
            d[f"proto_{lab}"] = P.astype(np.float16)
        if getattr(self, "dist_thr", None):
            d["dist_thr"] = np.array([self.dist_thr[l] for l in self.labels], np.float32)
        np.savez(path, **d)

    def proto_ratio(self, X, label):
        """특징 X가 label의 학습 샘플에서 얼마나 떨어져 있는지 (허용 거리 대비 비율, 1 초과 = 낯선 자세).
        대표 샘플이 없는 옛 모델이면 None."""
        P = self.protos.get(label) if getattr(self, "protos", None) else None
        if P is None:
            return None
        x = (np.atleast_2d(X) - self.mean) / self.std
        d = float(np.sqrt(((P.astype(np.float32) - x) ** 2).sum(axis=1).min()))
        return d / self.dist_thr[label]

    @staticmethod
    def load(path):
        d = np.load(path, allow_pickle=False)
        n = int(d["n"])
        m = MLP.__new__(MLP)
        m.W = [d[f"W{i}"] for i in range(n)]
        m.b = [d[f"b{i}"] for i in range(n)]
        m.mean, m.std = d["mean"], d["std"]
        m.labels = [str(x) for x in d["labels"]]
        m.protos, m.dist_thr = {}, {}
        if "dist_thr" in d.files:
            m.dist_thr = {l: float(t) for l, t in zip(m.labels, d["dist_thr"])}
            m.protos = {l: d[f"proto_{l}"] for l in m.labels if f"proto_{l}" in d.files}
        return m


# ---------------------------------------------------------------------------
# 한글 텍스트 (cv2.putText는 한글 불가 → PIL로 렌더 후 캐시)
# ---------------------------------------------------------------------------
_WIN_FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
_FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    os.path.join(_WIN_FONTS, "malgun.ttf"),          # Windows: 맑은 고딕
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
_BOLD_FILES = {os.path.join(_WIN_FONTS, "malgun.ttf"): os.path.join(_WIN_FONTS, "malgunbd.ttf")}


@lru_cache(maxsize=16)
def _font(size, bold):
    from PIL import ImageFont
    for path in _FONT_CANDIDATES:
        if bold and os.path.exists(_BOLD_FILES.get(path, "")):
            path = _BOLD_FILES[path]
        if os.path.exists(path):
            try:
                idx = 6 if (bold and path.endswith("AppleSDGothicNeo.ttc")) else 0
                return ImageFont.truetype(path, size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    continue
    return ImageFont.load_default()


@lru_cache(maxsize=512)
def _render(text, size, color, stroke, bold):
    from PIL import Image, ImageDraw
    font = _font(size, bold)
    l, t, r, b = font.getbbox(text, stroke_width=stroke)
    w, h = max(1, r - l + 4), max(1, b - t + 4)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((2 - l, 2 - t), text, font=font, fill=(color[2], color[1], color[0], 255),
           stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    a = np.asarray(img).astype(np.float32)
    bgr = a[:, :, [2, 1, 0]]
    alpha = a[:, :, 3:4] / 255.0
    return bgr, alpha


def put_text(frame, text, org, size=24, color=(255, 255, 255), stroke=2, bold=False, anchor="lt", alpha_mul=1.0):
    """frame에 한글 텍스트. anchor: lt(좌상), ct(중앙상), cc(중앙), rt(우상). 반환: (w,h)"""
    if not text:
        return 0, 0
    bgr, alpha = _render(text, int(size), tuple(int(c) for c in color), int(stroke), bool(bold))
    h, w = bgr.shape[:2]
    x, y = int(org[0]), int(org[1])
    if anchor[0] == "c":
        x -= w // 2
    elif anchor[0] == "r":
        x -= w
    if anchor[1] == "c":
        y -= h // 2
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return w, h
    sb = bgr[y0 - y:y1 - y, x0 - x:x1 - x]
    sa = alpha[y0 - y:y1 - y, x0 - x:x1 - x] * alpha_mul
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - sa) + sb * sa).astype(np.uint8)
    return w, h


def draw_panel(frame, x0, y0, x1, y1, color=(0, 0, 0), alpha=0.55):
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x0 >= x1 or y0 >= y1:
        return
    roi = frame[y0:y1, x0:x1]
    over = np.full_like(roi, color)
    frame[y0:y1, x0:x1] = cv2.addWeighted(roi, 1 - alpha, over, alpha, 0)


def draw_hands(frame, results):
    import mediapipe as mp
    if not results.multi_hand_landmarks:
        return
    du = mp.solutions.drawing_utils
    ds = mp.solutions.drawing_styles
    for hl in results.multi_hand_landmarks:
        du.draw_landmarks(frame, hl, mp.solutions.hands.HAND_CONNECTIONS,
                          ds.get_default_hand_landmarks_style(), ds.get_default_hand_connections_style())


def open_camera(index=0, width=1280, height=720):
    cap = None
    if os.name == "nt":  # Windows 기본 백엔드(MSMF)는 여는 데 오래 걸리는 경우가 많아 DirectShow 먼저 시도
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release(); cap = None
    if cap is None:
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"카메라 {index}번을 열 수 없습니다. --cam 옵션으로 다른 번호를 시도하세요. "
                         "(macOS: 시스템 설정 > 개인정보 보호 > 카메라 / Windows: 설정 > 개인 정보 > 카메라 에서 앱 권한 확인)")
    return cap


# ---------------------------------------------------------------------------
# 인 그림
# ---------------------------------------------------------------------------
_ICON_CACHE = {}


def seal_icon(sid, size):
    """정사각형 size x size 인 그림(BGR). 그림 파일이 없으면 한자 카드."""
    key = (sid, int(size))
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    path = os.path.join(ASSET_DIR, f"{sid}.png")
    img = None
    if os.path.exists(path):  # cv2.imread는 Windows에서 한글 경로를 못 읽어서 np.fromfile로 읽음
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    canvas = np.full((size, size, 3), 255, np.uint8)
    if img is not None:
        h, w = img.shape[:2]
        k = size / max(h, w)
        r = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
        canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    else:
        hz = SEAL_HANJA.get(sid, "?")
        txt, k = (hz, 0.55) if hz != "-" else ("평상", 0.3)
        put_text(canvas, txt, (size // 2, size // 2), int(size * k), (40, 40, 40), stroke=0, anchor="cc", bold=True)
    _ICON_CACHE[key] = canvas
    return canvas


def draw_seal_card(frame, sid, x, y, size, state="normal", label=True):
    """인 그림 카드. state: normal | done(완료, 주황 테두리) | next(다음 차례, 흐리게) | active(선택)"""
    H, W = frame.shape[:2]
    if x < 0 or y < 0 or x + size > W or y + size > H:
        return
    icon = seal_icon(sid, size)
    roi = frame[y:y + size, x:x + size]
    if state == "next":
        frame[y:y + size, x:x + size] = cv2.addWeighted(roi, 0.45, icon, 0.55, 0)
    else:
        frame[y:y + size, x:x + size] = icon
    col = {"done": (0, 160, 255), "active": (0, 255, 120), "next": (180, 180, 180)}.get(state, (90, 90, 90))
    cv2.rectangle(frame, (x, y), (x + size - 1, y + size - 1), col, 4 if state in ("done", "active") else 2)
    if label:
        txt = f"{SEAL_NAME[sid]} {SEAL_HANJA[sid] if SEAL_HANJA[sid] != '-' else ''}".strip()
        draw_panel(frame, x, y + size - 26, x + size, y + size, alpha=0.6)
        put_text(frame, txt, (x + size // 2, y + size - 25), 18, (255, 255, 255), stroke=0, anchor="ct")


# ---------------------------------------------------------------------------
# 키 입력 (한글 자판 상태에서도 동작, 방향키 지원)
# ---------------------------------------------------------------------------
_KO2EN = dict(zip("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡ", "qwertyuiopasdfghjklzxcvbnm"))
_SPECIAL = {
    27: "esc", 32: "space", 13: "enter", 10: "enter", 8: "backspace", 127: "backspace",
    63234: "left", 63235: "right", 63232: "up", 63233: "down",            # macOS
    2424832: "left", 2555904: "right", 2490368: "up", 2621440: "down",    # Windows
    65361: "left", 65363: "right", 65362: "up", 65364: "down",            # Linux GTK
    0x1000012: "left", 0x1000014: "right", 0x1000013: "up", 0x1000015: "down",  # Qt
}


def read_key(delay=1):
    """cv2.waitKeyEx 결과를 'q', '3', 'left', 'space' 같은 문자열로. 입력 없으면 None."""
    k = cv2.waitKeyEx(delay)
    if k is None or k < 0:
        return None
    if k in _SPECIAL:
        return _SPECIAL[k]
    if 0 <= k < 0x110000:
        ch = chr(k)
        ch = _KO2EN.get(ch, ch)
        return ch.lower()
    return None


# ---------------------------------------------------------------------------
# 카메라 프레임 (해상도가 달라도 화면 배치가 같도록 가로 1280으로 맞춤)
# ---------------------------------------------------------------------------
DISPLAY_W = 1280


def read_frame(cap):
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    frame = cv2.flip(frame, 1)  # 거울 모드
    h, w = frame.shape[:2]
    if w != DISPLAY_W:
        frame = cv2.resize(frame, (DISPLAY_W, int(round(h * DISPLAY_W / w))),
                           interpolation=cv2.INTER_AREA if w > DISPLAY_W else cv2.INTER_LINEAR)
    return frame


def make_window(name, w=1280, h=720):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, w, h)
    return name


class FPS:
    def __init__(self):
        self.t = time.time(); self.v = 0.0

    def tick(self):
        now = time.time(); dt = now - self.t; self.t = now
        if dt > 0:
            self.v = 0.9 * self.v + 0.1 / dt if self.v else 1.0 / dt
        return self.v
