"""인(印) 데이터 수집기

사용법:
    conda activate claude
    python collect.py                       # 기본 카메라
    python collect.py --cam 1 --record 10 --ready 3

조작 (한글 자판 상태여도 동작):
    ← / → 또는 A / D   : 녹화할 인 선택 (왼쪽 목록을 마우스로 클릭해도 됨)
    SPACE / ENTER      : 선택한 인 녹화 시작 (준비 3초 → 녹화 10초), 진행 중이면 취소
    X                  : 이번 실행에서 마지막으로 저장한 녹화 삭제(되돌리기)
    L                  : 손 랜드마크 표시 on/off
    Q / ESC            : 종료

저장 형식: data/<인id>/<인id>_<시각>.npz
    lms     (N,2,21,3)  화면비 보정 좌표 (손목 x 기준 왼쪽→오른쪽 정렬)
    present (N,2)       손 존재 플래그
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

import common as C

LIST_X, LIST_Y, ROW_H, LIST_W = 0, 44, 40, 300
CARD = 230


def count_data():
    out = {}
    for sid in C.SEAL_IDS:
        files = sorted(glob.glob(os.path.join(C.DATA_DIR, sid, "*.npz")))
        frames = 0
        for f in files:
            try:
                with np.load(f) as d:
                    frames += len(d["present"])
            except Exception:
                pass
        out[sid] = (len(files), frames)
    return out


def wrap(text, size, max_w):
    """put_text 폭 기준 줄바꿈"""
    font = C._font(size, False)
    lines, cur = [], ""
    for word in text.split(" "):
        t = (cur + " " + word).strip()
        if font.getlength(t) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur); cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_list(frame, sel, counts, busy):
    H = frame.shape[0]
    C.draw_panel(frame, LIST_X, 0, LIST_X + LIST_W, LIST_Y + ROW_H * len(C.SEALS) + 8)
    C.put_text(frame, "인 목록   녹화 횟수 / 프레임", (12, 12), 19, (200, 230, 255), bold=True)
    for i, sid in enumerate(C.SEAL_IDS):
        y = LIST_Y + ROW_H * i
        n, fr = counts[sid]
        if i == sel:
            C.draw_panel(frame, 0, y, LIST_W, y + ROW_H, color=(0, 90, 160) if not busy else (0, 0, 160), alpha=0.8)
        icon = C.seal_icon(sid, ROW_H - 6)
        frame[y + 3:y + ROW_H - 3, 8:8 + ROW_H - 6] = icon
        col = (120, 255, 120) if n >= 2 else ((0, 220, 255) if n == 1 else (210, 210, 210))
        hz = C.SEAL_HANJA[sid]
        C.put_text(frame, f"{C.SEAL_NAME[sid]} {hz if hz != '-' else ''}", (8 + ROW_H, y + 8), 20, col)
        C.put_text(frame, f"{n}회 / {fr}", (LIST_W - 10, y + 10), 17, col, anchor="rt")


def draw_card(frame, sid):
    W = frame.shape[1]
    x0 = W - CARD - 16
    lines = wrap(C.SEAL_HELP[sid], 17, CARD)
    C.draw_panel(frame, x0 - 10, 0, W, 16 + CARD + 46 + 22 * len(lines) + 10)
    C.draw_seal_card(frame, sid, x0, 12, CARD, state="active", label=False)
    hz = C.SEAL_HANJA[sid]
    C.put_text(frame, f"{C.SEAL_NAME[sid]} {hz if hz != '-' else ''}", (x0 + CARD // 2, 12 + CARD + 6), 30,
               (255, 255, 255), anchor="ct", bold=True)
    for i, ln in enumerate(lines):
        C.put_text(frame, ln, (x0, 12 + CARD + 48 + 22 * i), 17, (210, 230, 255), stroke=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--ready", type=float, default=3.0, help="준비 시간(초)")
    ap.add_argument("--record", type=float, default=10.0, help="녹화 시간(초)")
    args = ap.parse_args()

    cap = C.open_camera(args.cam)
    hands = C.make_hands()
    counts = count_data()
    sel = 0                 # 선택된 인 (목록 순서)
    state = "idle"          # idle | ready | rec
    t0 = 0.0
    buf_l, buf_p = [], []
    ok_frames = 0
    last_saved = []
    show_lms = True
    msg, msg_col, msg_t = "", (120, 255, 120), 0.0
    fps = C.FPS()
    fails = 0

    win = C.make_window("Naruto - collect")
    click = {"row": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x < LIST_W and LIST_Y <= y < LIST_Y + ROW_H * len(C.SEALS):
            click["row"] = (y - LIST_Y) // ROW_H

    cv2.setMouseCallback(win, on_mouse)

    while True:
        frame = C.read_frame(cap)
        if frame is None:
            fails += 1
            if fails > 30:
                print("카메라 프레임을 읽지 못했습니다. --cam 번호나 카메라 권한을 확인하세요."); break
            time.sleep(0.03)
            continue
        fails = 0
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lms, present = C.extract_landmarks(res, frame.shape)
        if show_lms:
            C.draw_hands(frame, res)
        H, W = frame.shape[:2]
        now = time.time()
        nhand = int(present.sum())
        target = C.SEAL_IDS[sel]
        need = C.SEAL_HANDS[target]

        # ---------------- 상태 머신 ----------------
        if state == "ready" and now - t0 >= args.ready:
            state, t0 = "rec", now
            buf_l, buf_p, ok_frames = [], [], 0
        if state == "rec":
            if nhand > 0:  # 손이 하나도 없는 프레임은 저장하지 않음
                buf_l.append(lms.copy()); buf_p.append(present.copy())
                ok_frames += int(need == 0 or (nhand == 1 if need == 1 else nhand >= need))
            if now - t0 >= args.record:
                state = "idle"
                if len(buf_l) >= 10:
                    d = os.path.join(C.DATA_DIR, target)
                    os.makedirs(d, exist_ok=True)
                    path = os.path.join(d, f"{target}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
                    np.savez_compressed(path, lms=np.array(buf_l, np.float32), present=np.array(buf_p, np.float32))
                    last_saved.append(path)
                    counts = count_data()
                    ratio = ok_frames / len(buf_l)
                    msg = f"저장: {C.SEAL_NAME[target]} {len(buf_l)}프레임"
                    msg_col = (120, 255, 120)
                    if need == 2 and ratio < 0.6:
                        msg += f"  (두 손 인식 {ratio * 100:.0f}% — 손이 화면에 다 들어오게 다시 녹화 권장, X로 삭제)"
                        msg_col = (0, 200, 255)
                    elif need == 1 and ratio < 0.6:
                        msg += f"  (한 손만 보인 프레임 {ratio * 100:.0f}% — 다른 손은 화면 밖에 두고 다시 녹화 권장, X로 삭제)"
                        msg_col = (0, 200, 255)
                else:
                    msg, msg_col = f"손이 거의 인식되지 않아 저장하지 않았습니다 ({len(buf_l)}프레임)", (80, 80, 255)
                msg_t = now

        # ---------------- 화면 ----------------
        draw_list(frame, sel, counts, state != "idle")
        draw_card(frame, target)
        C.put_text(frame, f"손 {nhand}개  ·  {fps.tick():.0f} FPS", (W // 2, 10), 20, (255, 255, 255), anchor="ct")

        C.draw_panel(frame, 0, H - 36, W, H)
        C.put_text(frame, "←/→ 또는 A/D·클릭: 인 선택    SPACE: 녹화 시작/취소    X: 마지막 녹화 삭제    "
                          "L: 랜드마크    Q/ESC: 종료",
                   (W // 2, H - 29), 18, (230, 230, 230), anchor="ct")

        cx = LIST_W + (W - CARD - 26 - LIST_W) // 2  # 목록과 그림 사이 중앙
        if state == "idle":
            C.put_text(frame, "SPACE를 눌러 녹화 시작", (cx, H - 120), 30, (255, 255, 255), anchor="ct", bold=True)
            C.put_text(frame, "TIP: 인마다 2~3회, 위치·거리·각도를 바꿔 녹화하세요", (cx, H - 78), 20,
                       (200, 200, 200), anchor="ct")
        elif state == "ready":
            remain = args.ready - (now - t0)
            C.put_text(frame, f"{int(np.ceil(remain))}", (cx, H // 2 - 20), 180, (0, 230, 255), stroke=6,
                       anchor="cc", bold=True)
            C.put_text(frame, f"{C.SEAL_NAME[target]} 인을 준비하세요", (cx, H // 2 + 90), 34, (255, 255, 255),
                       anchor="cc", bold=True)
        elif state == "rec":
            el = now - t0
            frac = min(1.0, el / args.record)
            if int(now * 2) % 2 == 0:
                cv2.circle(frame, (LIST_W + 34, 30), 12, (0, 0, 255), -1)
            C.put_text(frame, "REC", (LIST_W + 52, 18), 22, (0, 0, 255), bold=True)
            bx0, bx1, by = cx - 300, cx + 300, H - 80
            cv2.rectangle(frame, (bx0, by), (bx1, by + 18), (60, 60, 60), -1)
            cv2.rectangle(frame, (bx0, by), (bx0 + int((bx1 - bx0) * frac), by + 18), (0, 0, 255), -1)
            C.put_text(frame, f"{C.SEAL_NAME[target]} 녹화 중  {args.record - el:4.1f}초  ·  {len(buf_l)}프레임",
                       (cx, by - 66), 26, (255, 255, 255), anchor="ct", bold=True)
            C.put_text(frame, "인을 유지한 채 손을 조금씩 움직이고 기울여 주세요", (cx, by - 30), 20,
                       (220, 220, 220), anchor="ct")
            if nhand == 0:
                C.put_text(frame, "손이 보이지 않습니다!", (cx, H // 2), 40, (0, 0, 255), anchor="cc", bold=True)
            elif need == 2 and nhand < 2:
                C.put_text(frame, "두 손이 다 보이지 않습니다", (cx, H // 2), 32, (0, 160, 255), anchor="cc",
                           bold=True)
            elif need == 1 and nhand > 1:
                C.put_text(frame, "한 손만 보이게 해 주세요", (cx, H // 2), 32, (0, 160, 255), anchor="cc",
                           bold=True)
        if msg and now - msg_t < 4:
            C.put_text(frame, msg, (cx, H - 160), 22, msg_col, anchor="ct", bold=True)

        cv2.imshow(win, frame)
        k = C.read_key(1)
        if click["row"] is not None:
            if state == "idle":
                sel = int(click["row"])
            click["row"] = None
        if k is None:
            continue
        if k in ("q", "esc"):
            break
        elif k == "l":
            show_lms = not show_lms
        elif k in ("space", "enter"):
            if state == "idle":
                state, t0 = "ready", now
            else:
                state = "idle"; msg, msg_col, msg_t = "취소했습니다", (200, 200, 200), now
        elif state == "idle" and k in ("left", "up", "a", "w"):
            sel = (sel - 1) % len(C.SEALS)
        elif state == "idle" and k in ("right", "down", "d", "s"):
            sel = (sel + 1) % len(C.SEALS)
        elif state == "idle" and k == "x":
            if last_saved:
                p = last_saved.pop()
                if os.path.exists(p):
                    os.remove(p)
                counts = count_data()
                msg, msg_col, msg_t = f"삭제: {os.path.basename(p)}", (200, 200, 255), now
            else:
                msg, msg_col, msg_t = "이번 실행에서 저장한 녹화가 없습니다", (200, 200, 200), now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
