"""Camera: how the camera was held and moved, which lens / device.

Support and movement come from the global-motion fit already computed for every shot (features.motion_summary):
jittery translation = handheld, smooth translation = moving rig or careful handheld, none = fixed. Lens and device
are the image readers' call (perspective distortion, depth of field, picture quality)."""
from __future__ import annotations

from ..i18n import LangDict, T, join, semi

from .base import Aspect, Field, ShotCtx, field_table, filmed_shots, register, seen, weighted_mode

SUPPORT = {"handheld_like": "handheld", "smooth_move": "moving", "static": "fixed", "static_with_subject_motion": "fixed",
           "planar_zoom_pan": "fixed"}
SUPPORT_ZH = LangDict({"handheld": "핸드헬드", "moving": "이동 카메라(짐벌/핸드헬드 이동)", "fixed": "고정 카메라(삼각대/거치대/책상에 놓음)"},
                      en={"handheld": "handheld", "moving": "moving camera (gimbal / handheld pan)", "fixed": "fixed camera (tripod / mount / on the desk)"})


class Camera(Aspect):
    def __init__(self):
        super().__init__(key="camera", title="카메라 위치", title_en="Camera", shot_fields=[
            Field("camera_support", "촬영 방식", "핸드헬드 셀카(전면 카메라)|다른 사람이 핸드헬드|삼각대/거치대 고정|짐벌|책상 위 탑뷰 거치대|판단 불가", prefer="seen", en="camera support"),
            Field("lens", "렌즈", "휴대폰 전면 광각|휴대폰 후면 메인|휴대폰 망원|카메라 인물/망원|판단 불가(근거: 원근 왜곡, 배경 흐림)", prefer="seen", en="lens"),
            Field("speed", "속도", "정상|슬로 모션|타임랩스|속도 변화(빠르게 시작해 느려짐 등)|역재생; 근거(물보라, 머리카락, 인파, 구름의 움직임)", prefer="seen", en="speed"),
        ], video_fields=[
            Field("setups", "카메라 위치/장면", "장면과 카메라 위치가 총 몇 곳이며 각각 무엇을 찍었는지", prefer="seen", en="set-ups / locations"),
            Field("gear_guess", "추정 장비", "휴대폰/카메라 급, 짐벌, 마이크(핀 마이크/카메라 상단 마이크), 보조광 등, 근거를 함께 작성", prefer="seen", en="likely gear"),
        ])

    def measure(self, ctx: ShotCtx) -> dict:
        f = ctx.features
        cam = f.get("camera")
        traj = f.get("camera_traj")
        move = None
        z, pan = f.get("zoom_per_s", 0.0) or 0.0, f.get("pan_px_per_s", 0.0) or 0.0
        if abs(z) > 0.01:
            move = T("푸시 인", "push-in") if z > 0 else T("풀 아웃", "pull-out")
        elif traj in ("push_in", "pull_out"):
            move = T("푸시 인", "push-in") if traj == "push_in" else T("풀 아웃", "pull-out")
        elif pan > 6 or traj in ("pan_left", "pan_right", "tilt_up", "tilt_down"):
            move = T("팬/트랙", "pan / track")
        return {"support": SUPPORT.get(cam), "motion": cam, "move": move, "trajectory": traj,
                "shake": round(float(f.get("sign_flip_rate", 0.0) or 0.0), 3)}

    def interpret(self, shot: dict) -> dict:
        m = ((shot.get("aspects") or {}).get(self.key) or {}).get("measured") or {}
        s = seen(shot, self.key, "camera_support")
        from .vocab import show

        return {"support": m.get("support"), "support_zh": s.get("agent") or s.get("vlm") or SUPPORT_ZH.get(m.get("support")),
                "move": show(m.get("move"))}

    def summarize(self, shots: list[dict], b: dict) -> dict:
        main = filmed_shots(shots, b)
        if not main:
            return {}
        res = {r["index"]: (r.get("aspects") or {}).get(self.key, {}).get("result") or {} for r in main}
        sup, shares = weighted_mode([(res[r["index"]].get("support"), r["duration"]) for r in main])
        # "mixed" when a second way of holding the camera covers a real part of the video
        second = sorted(shares.items(), key=lambda kv: -kv[1])[1:2]
        support = "mixed" if second and second[0][1] >= 0.3 else sup
        moves, _ = weighted_mode([(res[r["index"]].get("move"), r["duration"]) for r in main])
        text = join(f"{SUPPORT_ZH.get(k, k)} {v:.0%}" for k, v in shares.items())
        lines = [T("카메라 위치: {t}", "Camera: {t}", t=text or T("측정 못 함", "not measured")) + (semi() + T("자주 쓴 카메라 움직임 {m}", "typical move {m}", m=moves) if moves else "")]
        return {"result": {"support": support}, "support_shares": shares, "lines": lines,
                "fields": field_table(self, main, b, {"camera_support": SUPPORT_ZH.get(support, T("혼합: ", "mixed: ") + text) if support else None})}


register(Camera())
