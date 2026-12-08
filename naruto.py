"""나루토 인술 — 실시간 인 인식 + 인술 이펙트

    python naruto.py
    python naruto.py --cam 1 --timeout 4 --conf 0.85 --margin 0.3 --dist 1.0

키:
    Q/ESC : 종료        R : 스택 초기화      H : 인술표 on/off
    L     : 랜드마크    1~6 : 해당 인술 이펙트 바로 실행(데모/테스트)
    (한글 자판 상태여도 동작)
    --short : 원작 대신 줄인 인 순서 사용
"""
import argparse
import os
import time
from collections import deque

import cv2
import numpy as np

import common as C
import effects as E


class SealRecognizer:
    """프레임별 확률 → 평활화 → 3단계 거르기 → 일정 프레임 유지 시 '인 확정'

    '평상시' 같은 인이 아닌 클래스 없이, 아래 세 기준을 모두 넘어야 인으로 인정합니다.
      1) 확신도  : 가장 높은 확률 >= conf
      2) 차이    : 1등 확률 - 2등 확률 >= margin   (두 인 사이에서 헷갈리면 버림)
      3) 거리    : 학습한 그 인의 샘플과의 거리 <= 허용 거리 x dist
                   (모델은 처음 보는 손 모양에도 확신도를 높게 내기 쉬워서 필요)
    """

    def __init__(self, model, conf=0.85, hold=6, smooth=5, margin=0.3, dist=1.0):
        self.m = model
        self.conf, self.hold, self.margin, self.dist = conf, hold, margin, dist
        self.hist = deque(maxlen=smooth)
        self.rhist = deque(maxlen=smooth)
        self.cand, self.cand_n = None, 0
        self.locked = None       # 방금 확정된 인 (다른 인으로 바뀌기 전엔 다시 확정 안 함)
        self.other_n = 0
        self.label, self.p = "none", 0.0
        self.guess, self.reason, self.ratio = None, "", None
        self.use_dist = dist > 0 and bool(getattr(model, "protos", None))
        if dist > 0 and not self.use_dist:
            print("[!] 모델에 거리 기준이 없습니다. train.py를 다시 실행하면 낯선 자세 거르기가 켜집니다.")

    def update(self, lms, present):
        self.reason, self.ratio = "", None
        if present.sum() == 0:
            self.hist.clear(); self.rhist.clear()
            self.label, self.p, self.guess = "none", 0.0, None
        else:
            x = C.featurize(lms, present)
            prob = self.m.predict_proba(x)[0]
            self.hist.append(prob)
            avg = np.mean(self.hist, axis=0)
            order = np.argsort(avg)[::-1]
            i, j = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
            lab = self.m.labels[i]
            self.guess, self.p = lab, float(avg[i])
            gap = float(avg[i] - avg[j]) if j != i else 1.0
            if self.use_dist:
                self.rhist.append((lab, self.m.proto_ratio(x, lab)))
                rs = [r for l, r in self.rhist if l == lab]
                self.ratio = float(np.mean(rs))
            if lab not in C.SEAL_NAME:
                self.reason = "인 아님"
            elif self.p < self.conf:
                self.reason = f"확신도 낮음 {self.p * 100:.0f}%"
            elif gap < self.margin:
                self.reason = f"헷갈림: {C.SEAL_NAME[lab]} / {C.SEAL_NAME.get(self.m.labels[j], '?')}"
            elif self.ratio is not None and self.ratio > self.dist:
                self.reason = "학습한 인과 다른 자세"
            self.label = "unsure" if self.reason else lab
        lab = self.label
        # 잠금 해제: 잠긴 인과 다른 결과가 몇 프레임 이어지면
        if self.locked is not None:
            if lab != self.locked:
                self.other_n += 1
                if self.other_n >= 4:
                    self.locked = None
            else:
                self.other_n = 0
        if lab in ("none", "unsure"):
            self.cand, self.cand_n = None, 0
            return None
        if lab == self.cand:
            self.cand_n += 1
        else:
            self.cand, self.cand_n = lab, 1
        if self.cand_n >= self.hold and lab != self.locked:
            self.locked, self.other_n = lab, 0
            return lab
        return None

    def hold_progress(self):
        if self.cand is None or self.cand == self.locked:
            return 0.0
        return min(1.0, self.cand_n / self.hold)


class JutsuStack:
    """확정된 인을 쌓고, 인술 순서와 맞으면 발동. 제한 시간 넘기면 초기화."""

    def __init__(self, jutsu, available, timeout):
        self.all_jutsu = list(jutsu)
        self.jutsu = [j for j in jutsu if all(s in available for s in j[2])]   # 스택으로 맞추는 인술
        by_id = {j[0]: j for j in jutsu}
        self.combos = [(by_id[jid], spec) for jid, spec in C.JUTSU_COMBO.items()   # 연계 발동
                       if jid in by_id and all(s in available for s in spec["seq"])]
        self.usable_ids = {j[0] for j in self.jutsu} | {c[0][0] for c in self.combos}
        self.timeout = timeout
        self.stack = []
        self.last_t = 0.0
        self.event, self.event_t = "", 0.0

    def push(self, seal, now):
        self.stack.append(seal)
        self.last_t = now
        # 어떤 인술의 '앞부분'이 되는 가장 긴 꼬리만 남김
        for k in range(len(self.stack)):
            tail = self.stack[k:]
            if any(j[2][:len(tail)] == tail for j in self.jutsu):
                self.stack = tail
                break
        else:
            self.stack = []
            self.flash(f"{C.SEAL_NAME[seal]} — 이어지는 인술 없음", now)
        for j in self.jutsu:
            if j[2] == self.stack:
                self.stack = []
                return j
        return None

    def upgrade(self, j, active):
        """완성된 인술 j가 연계 조건을 만족하면 연계 인술로 바꿈.
        예) 그림자 분신술 재생 중에 십자인 → 나선환"""
        for c, spec in self.combos:
            need = E.EFFECTS[spec["after"]]
            if j[2] == spec["seq"] and any(isinstance(e, need) for e in active):
                return c
        return j

    def tick(self, now):
        if self.stack and now - self.last_t > self.timeout:
            self.stack = []
            self.flash("시간 초과 — 초기화", now)

    def remain(self, now):
        return max(0.0, 1 - (now - self.last_t) / self.timeout) if self.stack else 0.0

    def flash(self, text, now):
        self.event, self.event_t = text, now

    def candidates(self):
        n = len(self.stack)
        return [j for j in self.jutsu if n and j[2][:n] == self.stack]


# ---------------------------------------------------------------------------
def draw_hud(frame, rec, js, show_help, fps, now, demo):
    H, W = frame.shape[:2]
    # 좌상단: 현재 인식
    C.draw_panel(frame, 0, 0, 360, 150 if not demo else 80)
    if demo:
        C.put_text(frame, "모델 없음: 데모 모드 (1~6 키)", (12, 10), 22, (0, 200, 255), bold=True)
        C.put_text(frame, "collect.py → train.py 를 먼저 실행하세요", (12, 44), 18, (220, 220, 220))
    else:
        lab = rec.label
        if lab in C.SEAL_NAME:
            txt, col = f"{C.SEAL_NAME[lab]} {C.SEAL_HANJA[lab]}", (120, 255, 255)
        elif lab == "unsure" and rec.guess in C.SEAL_NAME:
            txt, col = f"{C.SEAL_NAME[rec.guess]}?", (150, 150, 150)
        elif lab == "unsure":
            txt, col = "인 아님", (150, 150, 150)
        else:
            txt, col = "손 없음", (120, 120, 120)
        C.put_text(frame, "현재 인", (12, 8), 18, (180, 180, 180))
        C.put_text(frame, txt, (12, 28), 34, col, bold=True)
        if rec.reason:
            C.put_text(frame, rec.reason, (12, 70), 17, (0, 170, 255))

        def gauge(y, name, value, limit, vmax, good_low):
            bw = 200
            cv2.rectangle(frame, (80, y), (80 + bw, y + 10), (70, 70, 70), -1)
            v = 0.0 if value is None else min(1.0, value / vmax)
            ok = value is not None and ((value <= limit) if good_low else (value >= limit))
            if int(bw * v) > 0:
                cv2.rectangle(frame, (80, y), (80 + int(bw * v), y + 10), (0, 210, 120) if ok else (0, 120, 255), -1)
            tx = 80 + int(bw * min(1.0, limit / vmax))
            cv2.line(frame, (tx, y - 3), (tx, y + 13), (255, 255, 255), 2)  # 기준선
            C.put_text(frame, name, (12, y - 5), 16, (200, 200, 200))
            C.put_text(frame, "-" if value is None else (f"{value * 100:.0f}%" if not good_low else f"{value:.2f}"),
                       (290, y - 5), 16, (220, 220, 220))

        gauge(100, "확신도", rec.p if rec.guess else None, rec.conf, 1.0, False)
        if rec.use_dist:
            gauge(126, "거리", rec.ratio, rec.dist, max(2.0, rec.dist * 1.5), True)
        else:
            C.put_text(frame, "거리 기준 없음 (train.py 재실행)", (12, 121), 15, (150, 150, 150))
        # 유지 진행 링
        hp = rec.hold_progress()
        if hp > 0:
            cv2.ellipse(frame, (325, 45), (22, 22), -90, 0, int(360 * hp), (0, 255, 120), 4, cv2.LINE_AA)
    C.put_text(frame, f"{fps:.0f} FPS", (W - 12, H - 30), 18, (200, 200, 200), anchor="rt")

    # 하단 중앙: 스택
    n = len(js.stack)
    cands = js.candidates()
    maxlen = max([len(j[2]) for j in cands], default=n)
    if n:
        box = 92
        total = maxlen * (box + 12) - 12
        x0, y0 = W // 2 - total // 2, H - box - 46
        C.draw_panel(frame, x0 - 16, y0 - 40, x0 + total + 16, H - 8)
        names = " / ".join(f"{j[1]} {n}/{len(j[2])}" for j in cands)
        C.put_text(frame, names, (W // 2, y0 - 34), 20, (255, 255, 255), anchor="ct")
        nxt = {j[2][n] for j in cands if len(j[2]) > n}
        for i in range(maxlen):
            x = x0 + i * (box + 12)
            if i < n:                                   # 이미 맺은 인
                C.draw_seal_card(frame, js.stack[i], x, y0, box, state="done")
            elif i == n and len(nxt) == 1:              # 다음에 맺을 인 (흐린 그림)
                C.draw_seal_card(frame, next(iter(nxt)), x, y0, box, state="next")
            else:
                cv2.rectangle(frame, (x, y0), (x + box, y0 + box), (120, 120, 120), 2)
        # 제한 시간 바
        r = js.remain(now)
        col = (0, 220, 120) if r > 0.4 else (0, 80, 255)
        cv2.rectangle(frame, (x0, H - 26), (x0 + total, H - 16), (60, 60, 60), -1)
        cv2.rectangle(frame, (x0, H - 26), (x0 + int(total * r), H - 16), col, -1)

    if js.event and now - js.event_t < 1.5:
        C.put_text(frame, js.event, (W // 2, H // 2 + 140), 30, (80, 80, 255), anchor="ct", bold=True,
                   alpha_mul=max(0.0, 1 - (now - js.event_t) / 1.5))

    # 우측: 인술표
    if show_help:
        pw = 410
        all_j = js.all_jutsu
        C.draw_panel(frame, W - pw, 0, W, 46 + 58 * len(all_j))
        C.put_text(frame, "인술표 (H: 숨기기)", (W - pw + 12, 10), 20, (200, 230, 255), bold=True)
        names = {j[0]: j[1] for j in all_j}
        for i, (jid, name, seq, color) in enumerate(all_j):
            y = 42 + 58 * i
            ok = jid in js.usable_ids
            matched = len(js.stack) if (ok and js.stack and seq[:len(js.stack)] == js.stack) else 0
            C.put_text(frame, f"{i + 1}. {name}", (W - pw + 12, y), 21, color if ok else (110, 110, 110), bold=True)
            x = W - pw + 24
            for k, s in enumerate(seq):
                c = (0, 200, 255) if k < matched else ((230, 230, 230) if ok else (110, 110, 110))
                w, _ = C.put_text(frame, f"{C.SEAL_NAME[s]}", (x, y + 28), 17, c)
                x += w + 4
                if k < len(seq) - 1:
                    w, _ = C.put_text(frame, "→", (x, y + 28), 17, (150, 150, 150))
                    x += w + 4
            spec = C.JUTSU_COMBO.get(jid)
            if spec:  # 연계 발동 방법도 표시
                alt = f"  또는 {names.get(spec['after'], '?')} 중 " + " → ".join(C.SEAL_NAME[s] for s in spec["seq"])
                C.put_text(frame, alt, (x + 4, y + 28), 17, (180, 220, 255) if ok else (110, 110, 110))
            if not ok:
                C.put_text(frame, "데이터 없음", (W - 12, y + 2), 15, (110, 110, 110), anchor="rt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=4.0, help="다음 인까지 제한 시간(초)")
    ap.add_argument("--conf", type=float, default=0.85, help="인 인식 최소 확신도 (0~1)")
    ap.add_argument("--margin", type=float, default=0.3, help="1등-2등 확률 최소 차이 (0~1)")
    ap.add_argument("--dist", type=float, default=1.0, help="허용 거리 배수 (클수록 너그러움, 0 = 끔)")
    ap.add_argument("--hold", type=int, default=6, help="인 확정에 필요한 연속 프레임 수")
    ap.add_argument("--short", action="store_true", help="원작 대신 줄인 인 순서 사용")
    args = ap.parse_args()

    demo = not os.path.exists(C.MODEL_PATH)
    if demo:
        print("모델이 없습니다 → 데모 모드 (1~6 키로 이펙트만 확인 가능)")
        model, available = None, set(C.SEAL_IDS)
    else:
        model = C.MLP.load(C.MODEL_PATH)
        available = set(model.labels)
        print("인식 가능한 인:", ", ".join(C.SEAL_NAME[s] for s in model.labels))
    rec = SealRecognizer(model, args.conf, args.hold, margin=args.margin, dist=args.dist) if model else None
    jutsu = C.resolve_jutsu(available if not demo else None, short=args.short)
    js = JutsuStack(jutsu, available if not demo else set(), args.timeout)
    for jid, name, seq, _ in jutsu:
        ok = all(s in available for s in seq) and not demo
        print(f"  {'O' if ok else 'X'} {name}: {' → '.join(C.SEAL_NAME[s] for s in seq)}")

    cap = C.open_camera(args.cam)
    hands = C.make_hands()
    seg_model = [None]
    face_model = [None]
    fps = C.FPS()
    active = []
    show_help, show_lms = True, True
    win = C.make_window("Naruto - jutsu")
    fails = 0

    while True:
        frame = C.read_frame(cap)
        if frame is None:
            fails += 1
            if fails > 30:
                print("카메라 프레임을 읽지 못했습니다. --cam 번호나 카메라 권한을 확인하세요."); break
            time.sleep(0.03)
            continue
        fails = 0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        lms, present = C.extract_landmarks(res, frame.shape)
        now = time.time()

        seg_cache = {}

        def seg():
            if "m" not in seg_cache:
                if seg_model[0] is None:
                    import mediapipe as mp
                    seg_model[0] = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
                r = seg_model[0].process(rgb)
                seg_cache["m"] = r.segmentation_mask
            return seg_cache["m"]

        face_cache = {}

        def face():
            """입 위치/얼굴 크기/얼굴 방향. 화둔 이펙트가 재생 중일 때만 호출됨."""
            if "f" not in face_cache:
                if face_model[0] is None:
                    import mediapipe as mp
                    face_model[0] = mp.solutions.face_mesh.FaceMesh(
                        max_num_faces=1, refine_landmarks=False,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
                r = face_model[0].process(rgb)
                face_cache["f"] = C.face_info(r, frame.shape)
            return face_cache["f"]

        ctx = {"t": now, "lms": lms, "present": present, "shape": frame.shape, "seg": seg, "face": face}

        # 인식 & 스택
        if rec is not None:
            seal = rec.update(lms, present)
            if seal is not None:
                j = js.push(seal, now)
                if j is not None:
                    j = js.upgrade(j, active)
                    active.append(E.EFFECTS[j[0]](j[1], j[3], ctx))
            js.tick(now)

        if show_lms:
            C.draw_hands(frame, res)

        # 이펙트
        active = [e for e in active if e.update(frame, ctx)]

        draw_hud(frame, rec, js, show_help, fps.tick(), now, demo)
        cv2.imshow(win, frame)
        k = C.read_key(1)
        if k in ("q", "esc"):
            break
        elif k == "r":
            js.stack = []; js.flash("초기화", now)
        elif k == "h":
            show_help = not show_help
        elif k == "l":
            show_lms = not show_lms
        elif k is not None and k in "123456" and len(k) == 1:
            j = jutsu[int(k) - 1]
            active.append(E.EFFECTS[j[0]](j[1], j[3], ctx))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
