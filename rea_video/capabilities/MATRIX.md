# 능력 매트릭스(자동 생성, 직접 수정 금지)

`python3 scripts/validate_capabilities.py --matrix`가 `rea_video/capabilities/`를 바탕으로 생성합니다.
신뢰도: ● high ◐ medium ○ low. 종료된 모델은 표시하지 않습니다.

| 원시 요소 | 이름 | 사용 가능 모델 |
|---|---|---|
| `analyze.video_understanding` | 영상 의미 이해 | ◐ `doubao-seed-2.0-pro`, ◐ `gemini-3.1-pro`, ◐ `gemini-3.5-flash`, ◐ `pegasus-1.5`, ◐ `qwen3.5-397b-a17b` |
| `analyze.shot_boundary` | 컷 감지 | ● `pyscenedetect`, ● `transnetv2` |
| `analyze.asr_word_align` | 음성 인식 + 글자 단위 정렬 | ◐ `funasr-sensevoice`, ● `whisperx` |
| `analyze.ocr_text_track` | 화면 글자 인식과 궤적 | ● `paddleocr` |
| `analyze.segmentation` | 분할과 추적 | ◐ `sam-video` |
| `analyze.matting` | 영상 누끼(alpha) | ◐ `matanyone-2`, ◐ `robust-video-matting`, ◐ `volcengine-matting` |
| `analyze.camera_motion` | 카메라 움직임 역산 | ◐ `megasam` |
| `analyze.audio_separation` | 오디오 트랙 분리 | ● `demucs` |
| `analyze.beat_tempo` | 박자와 구간 분석 | ◐ `librosa-madmom` |
| `analyze.depth_video` | 영상 깊이 추정 | ◐ `video-depth-anything` |
| `analyze.pose_track` | 인체 뼈대 추적 | ◐ `dwpose` |
| `analyze.body_mocap` | 단안 영상 모션 캡처 | ◐ `rokoko-vision` |
| `analyze.image_layer_decompose` | 단일 프레임 레이어 분해 | ◐ `seedream-5.0`, ◐ `seedream-5.5` |
| `image.t2i` | 텍스트-이미지 | ◐ `flux-3`, ◐ `flux-3-klein`, ● `gpt-image-2.5`, ◐ `gpt-image-2.6`, ◐ `grok-imagine-image-2.0`, ○ `ideogram-4.5`, ◐ `kling-o3-image`, ◐ `mai-image-2.6`, ○ `midjourney-v8.2`, ◐ `minimax-h3-image`, ◐ `nano-banana-2-lite`, ◐ `nano-banana-2.1`, ◐ `qwen-image-2.1`, ◐ `qwen-image-3.0`, ◐ `qwen-image-3.0-pro`, ◐ `seedream-5.0`, ◐ `seedream-5.5` |
| `image.edit_multi_ref` | 다중 참조 이미지 편집/합성 | ◐ `flux-3`, ◐ `flux-3-klein`, ● `gpt-image-2.5`, ◐ `gpt-image-2.6`, ◐ `grok-imagine-image-2.0`, ○ `ideogram-4.5`, ◐ `kling-o3-image`, ◐ `mai-image-2.6`, ○ `midjourney-v8.2`, ◐ `minimax-h3-image`, ◐ `nano-banana-2.1`, ◐ `qwen-image-2.1`, ◐ `qwen-image-3.0`, ◐ `qwen-image-3.0-pro`, ◐ `seedream-5.0`, ◐ `seedream-5.5` |
| `image.text_render` | 화면 속 글자 렌더 | ◐ `flux-3`, ● `gpt-image-2.5`, ◐ `gpt-image-2.6`, ○ `ideogram-4.5`, ◐ `mai-image-2.6`, ◐ `minimax-h3-image`, ◐ `nano-banana-2.1`, ◐ `qwen-image-2.1`, ◐ `qwen-image-3.0`, ◐ `qwen-image-3.0-pro`, ◐ `seedream-5.0`, ◐ `seedream-5.5` |
| `image.storyboard_series` | 콘티 이미지 세트 | ◐ `kling-o3-image`, ◐ `seedream-5.0` |
| `image.tryon` | 가상 피팅 | ◐ `fashn-tryon-max`, ◐ `fashn-v1.6`, ◐ `kling-kolors-tryon`, ◐ `kling-virtual-tryon-3`, ◐ `qwen-image-2.1` |
| `video.t2v` | 텍스트-영상 | ◐ `flux-3-video`, ○ `flux-3-video-max`, ◐ `gemini-omni-flash`, ◐ `grok-imagine-video-1.5`, ○ `grok-imagine-video-1.5-lite`, ◐ `hailuo-2.3`, ○ `happyhorse-1.0`, ◐ `heygen-video-1`, ◐ `hunyuanvideo-1.5`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `kling-4.0-flash`, ◐ `kling-o3`, ◐ `ltx-2.5`, ○ `luma-ray3.2`, ● `minimax-h3`, ◐ `minimax-h3-max`, ○ `p-video-2-pro`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `runway-gen-4.5`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ○ `skyreels-v4`, ○ `utopai-x`, ◐ `veo-3.1`, ◐ `vidu-q3`, ● `wan-2.2`, ◐ `wan-3.0` |
| `video.i2v_first_frame` | 이미지-영상(첫 프레임) | ◐ `flux-3-video`, ○ `flux-3-video-max`, ◐ `gemini-omni-flash`, ◐ `grok-imagine-video-1.5`, ○ `grok-imagine-video-1.5-lite`, ◐ `hailuo-2.3`, ○ `happyhorse-1.0`, ◐ `heygen-video-1`, ◐ `hunyuanvideo-1.5`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `kling-4.0-flash`, ◐ `kling-o3`, ◐ `ltx-2.5`, ○ `luma-ray3.2`, ● `minimax-h3`, ◐ `minimax-h3-max`, ○ `p-video-2-pro`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `runway-gen-4.5`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ○ `skyreels-v4`, ◐ `veo-3.1`, ◐ `vidu-q3`, ◐ `vidu-q4-preview`, ● `wan-2.2`, ◐ `wan-3.0`, ◐ `wan-vace` |
| `video.i2v_first_last` | 첫·끝 프레임 생성 | ◐ `flux-3-video`, ○ `flux-3-video-max`, ◐ `gemini-omni-flash`, ◐ `grok-imagine-video-1.5`, ◐ `heygen-video-1`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `kling-o3`, ● `minimax-h3`, ◐ `minimax-h3-max`, ○ `p-video-2-pro`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ◐ `veo-3.1`, ◐ `vidu-q3`, ◐ `wan-3.0` |
| `video.keyframes` | 다중 키프레임 제어 | ◐ `flux-3-video`, ○ `flux-3-video-max`, ◐ `grok-imagine-video-1.5`, ◐ `kling-4.0`, ◐ `runway-gen-4.5` |
| `video.multi_reference` | 다중 참조 영상 생성(주체 일관) | ◐ `gemini-omni-flash`, ◐ `grok-imagine-video-1.5`, ○ `happyhorse-1.0`, ◐ `heygen-video-1`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `kling-4.0-flash`, ◐ `kling-o3`, ● `minimax-h3`, ◐ `minimax-h3-max`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ◐ `veo-3.1`, ◐ `vidu-q3`, ◐ `vidu-q4-preview`, ◐ `wan-3.0` |
| `video.reference_video` | 참조 영상 생성(동작/카메라/효과 전이) | ◐ `gemini-omni-flash`, ◐ `heygen-video-1`, ◐ `kling-4.0`, ◐ `kling-4.0-flash`, ◐ `kling-o3`, ● `minimax-h3`, ◐ `minimax-h3-max`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ○ `skyreels-v4`, ◐ `wan-3.0` |
| `video.reference_audio` | 참조 오디오 생성 | ◐ `grok-imagine-video-1.5`, ◐ `heygen-video-1`, ◐ `kling-4.0-flash`, ◐ `ltx-2.5`, ● `minimax-h3`, ◐ `minimax-h3-max`, ◐ `pika-h3-flex`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ◐ `vidu-q4-preview`, ◐ `wan-3.0` |
| `video.multi_shot` | 한 번에 멀티 샷 | ◐ `flux-3-video`, ◐ `gemini-omni-flash`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `kling-4.0-flash`, ◐ `kling-o3`, ◐ `ltx-2.5`, ● `minimax-h3`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `seedance-2.0`, ● `seedance-2.5`, ◐ `veo-3.1`, ◐ `vidu-q3`, ◐ `vidu-q4-preview`, ◐ `wan-3.0` |
| `video.extend` | 이어 쓰기 연장 | ◐ `flux-3-video`, ◐ `gemini-omni-flash`, ● `seedance-2.5`, ◐ `veo-3.1` |
| `video.edit_v2v` | 영상 편집(동작 유지) | ◐ `flux-3-video`, ◐ `gemini-omni-flash`, ○ `happyhorse-1.0`, ○ `higgsfield-genjutsu`, ◐ `kling-4.0`, ◐ `kling-o3`, ◐ `ltx-2.5`, ○ `luma-ray3.2`, ◐ `pika-h3-flex`, ○ `runway-aleph-2`, ◐ `runway-gen-4.5`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `skyreels-v4`, ◐ `viggle-animate`, ◐ `wan-2.2-animate`, ○ `wan-2.7-edit`, ◐ `wan-vace` |
| `video.camera_control` | 카메라 움직임과 렌즈 파라미터 제어 | ◐ `gemini-omni-flash`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `pixverse-v6`, ○ `runway-aleph-2`, ◐ `runway-gen-4.5`, ● `seedance-2.5` |
| `video.native_audio` | 소리·화면 동시 생성 | ◐ `flux-3-video`, ○ `flux-3-video-max`, ◐ `gemini-omni-flash`, ◐ `grok-imagine-video-1.5`, ○ `grok-imagine-video-1.5-lite`, ◐ `heygen-video-1`, ◐ `kling-3.0`, ◐ `kling-4.0`, ◐ `kling-4.0-flash`, ◐ `kling-o3`, ◐ `ltx-2.5`, ● `minimax-h3`, ◐ `minimax-h3-max`, ○ `p-video-2-pro`, ◐ `pika-h3-flex`, ◐ `pixverse-v6`, ◐ `seedance-2.0`, ● `seedance-2.5`, ○ `seedance-2.5-flash`, ○ `skyreels-v4`, ○ `utopai-x`, ◐ `veo-3.1`, ◐ `vidu-q3`, ◐ `vidu-q4-preview`, ◐ `wan-3.0` |
| `video.control_video` | 제어 영상 구동 생성 | ◐ `wan-vace` |
| `motion.transfer` | 동작 전이 | ○ `dreamactor-m2.0`, ○ `higgsfield-genjutsu`, ◐ `kling-motion-control`, ◐ `runway-gen-4.5`, ◐ `viggle-animate`, ◐ `viggle-v4`, ◐ `wan-2.2-animate`, ◐ `wan-animate-2` |
| `avatar.audio_driven` | 오디오 구동 디지털 휴먼 | ○ `creatify-aurora`, ○ `hedra-omnia`, ◐ `heygen-avatar-v`, ◐ `kling-avatar-v2`, ◐ `longcat-video-avatar-1.5`, ◐ `ltx-2.3-lipsync`, ◐ `ltx-2.5`, ◐ `mirage-avatar-x`, ◐ `omnihuman-2.0`, ◐ `sync-3`, ◐ `synthesia-express-3`, ○ `veed-fabric-1.0` |
| `lipsync.redub` | 립 재더빙 | ◐ `heygen-avatar-v`, ◐ `sync-3`, ◐ `sync-react-1` |
| `threed.image_to_3d` | 이미지-3D | ◐ `hunyuan-3d`, ◐ `rodin-gen-2.5`, ◐ `tripo-p1` |
| `audio.tts` | 음성 합성 | ◐ `cosyvoice-3`, ○ `doubao-tts`, ● `elevenlabs-v3`, ◐ `heygen-avatar-v`, ● `indextts-2`, ● `minimax-speech-2.8`, ◐ `mirage-avatar-x`, ◐ `qwen3-tts`, ◐ `sync-3`, ◐ `synthesia-express-3` |
| `audio.voice_clone` | 음색 복제 | ◐ `cosyvoice-3`, ○ `doubao-tts`, ● `elevenlabs-v3`, ◐ `heygen-avatar-v`, ● `indextts-2`, ● `minimax-speech-2.8`, ◐ `mirage-avatar-x`, ◐ `qwen3-tts` |
| `audio.tts_duration_control` | 길이 제어 더빙 | ● `indextts-2` |
| `audio.music_gen` | 음악 생성 | ◐ `lyria-3-pro`, ◐ `minimax-music-2.5`, ◐ `suno-v5.5` |
| `audio.sfx_gen` | 텍스트-효과음 | ◐ `elevenlabs-sfx` |
| `audio.v2a_foley` | 영상-효과음(Foley) | ● `hunyuanvideo-foley`, ● `mmaudio` |
| `render.code_graphics` | 코드 렌더 모션 | ◐ `html-gsap-playwright`, ● `motion-canvas`, ● `remotion` |
| `render.web_capture` | 웹/화면 녹화 | ◐ `html-gsap-playwright` |
| `render.3d_scene` | 3D 장면 렌더 | ● `blender` |
| `render.compose` | 합성과 인코딩 | ● `ffmpeg`, ● `remotion` |
| `post.upscale` | 영상 초해상도 | ◐ `flashvsr`, ◐ `real-esrgan`, ◐ `seedvr2`, ◐ `topaz-video` |
| `post.frame_interp` | 프레임 보간 | ● `rife`, ◐ `topaz-video` |

## 모델 일람

| 모델 | 업체 | 분류 | 상태 | 길이 상한(s) | 네이티브 오디오 | 상업 이용 | 검증 근거 |
|---|---|---|---|---|---|---|---|
| Demucs（htdemucs） | Meta(오픈 소스) | analysis | ga |  |  | 예 | knowledge 2026-10-29 |
| Doubao Seed 2.0 Pro | ByteDance | analysis | ga |  |  | 예 | third-party 2026-10-29 |
| DWPose | IDEA Research(오픈 소스) | analysis | ga |  |  | 예 | knowledge 2026-11-14 |
| FunASR / SenseVoice | Alibaba(오픈 소스) | analysis | ga |  |  | 조건부 | knowledge 2026-10-29 |
| Gemini 3.1 Pro | Google | analysis | ga | 10800 |  | 예 | third-party 2026-10-29 |
| Gemini 3.5 Flash | Google | analysis | ga | 10800 |  | 예 | third-party 2026-10-29 |
| librosa / madmom | 오픈 소스 | analysis | ga |  |  | 예 | knowledge 2026-10-29 |
| MatAnyone 2 | 학술 오픈 소스 | analysis | ga |  |  | 조건부 | third-party 2026-10-29 |
| MegaSaM | 학술 오픈 소스(CVPR 2025) | analysis | ga |  |  | 조건부 | vendor 2026-10-29 |
| PaddleOCR | Baidu(오픈 소스) | analysis | ga |  |  | 예 | knowledge 2026-10-29 |
| Twelve Labs Pegasus 1.5 | Twelve Labs | analysis | ga | 7200 |  | 예 | third-party 2026-10-29 |
| PySceneDetect | 오픈 소스 | analysis | ga |  |  | 예 | knowledge 2026-10-29 |
| Qwen3.5 397B-A17B(오픈 소스) | Alibaba | analysis | ga |  |  | 조건부 | third-party 2026-10-29 |
| RobustVideoMatting（RVM） | 오픈 소스 | analysis | ga |  |  | 조건부 | knowledge 2026-10-29 |
| Rokoko Vision 3.0 | Rokoko | analysis | ga |  |  | 조건부 | vendor 2026-11-14 |
| SAM 시리즈(SAM 2 / SAM 3) | Meta(오픈 소스) | analysis | ga |  |  | 조건부 | knowledge 2026-10-29 |
| TransNetV2 | 오픈 소스 | analysis | ga |  |  | 예 | knowledge 2026-10-29 |
| Video Depth Anything | ByteDance(오픈 소스) | analysis | ga |  |  | 조건부 | third-party 2026-11-14 |
| Volcano Engine 인물 영상 매팅 | ByteDance | analysis | ga |  |  | 예 | third-party 2026-10-29 |
| WhisperX | 오픈 소스 | analysis | ga |  |  | 예 | knowledge 2026-10-29 |
| CosyVoice 3(오픈 소스) / Bailian CosyVoice v3.5 | Alibaba | audio | ga |  |  | 조건부 | third-party 2026-10-29 |
| Doubao 음성 합성 / 음성 복제(Volcano Engine) | ByteDance | audio | ga |  |  | 예 | third-party 2026-10-29 |
| ElevenLabs Sound Effects | ElevenLabs | audio | ga | 30 |  | 예 | third-party 2026-10-29 |
| ElevenLabs Eleven v3 | ElevenLabs | audio | ga |  |  | 예 | third-party 2026-10-29 |
| HunyuanVideo-Foley | Tencent | audio | ga |  |  | 조건부 | third-party 2026-10-29 |
| IndexTTS2 / IndexTTS 2.5(오픈 소스, Bilibili) | Bilibili | audio | ga |  |  | 조건부 | vendor 2026-10-29 |
| Lyria 3 Pro | Google | audio | ga | 180 |  | 예 | third-party 2026-10-29 |
| MiniMax Music 2.5 | MiniMax | audio | ga | 240 |  | 예 | third-party 2026-10-29 |
| MiniMax Speech 2.8（Turbo / HD） | MiniMax | audio | ga |  |  | 예 | user 2026-10-29 |
| MMAudio | 학술 오픈 소스 | audio | ga | 8 |  | 아니오 | third-party 2026-10-29 |
| Qwen3-TTS(오픈 소스 1.7B / 0.6B) | Alibaba | audio | ga |  |  | 예 | third-party 2026-10-29 |
| Suno v5.5 | Suno | audio | ga |  |  | 조건부 | third-party 2026-10-29 |
| Creatify Aurora | Creatify | character | ga |  |  | 조건부 | third-party 2026-11-12 |
| DreamActor M2.0 | ByteDance | character | ga |  |  | 예 | vendor 2026-11-12 |
| FASHN Try-On Max | FASHN | character | ga |  |  | 예 | vendor 2026-11-12 |
| FASHN Virtual Try-On v1.6 | FASHN | character | ga |  |  | 예 | third-party 2026-10-29 |
| Hedra Omnia（Alpha） | Hedra | character | preview | 8 |  | 조건부 | vendor 2026-11-12 |
| HeyGen Avatar V | HeyGen | character | ga |  |  | 예 | vendor 2026-11-12 |
| Kling Avatar v2 | Kuaishou | character | ga |  |  | 예 | third-party 2026-10-29 |
| Kling Kolors Virtual Try-On v1.5 | Kuaishou | character | ga |  |  | 예 | third-party 2026-10-29 |
| Kling Motion Control（2.6 / 3.0） | Kuaishou | character | ga |  |  | 예 | third-party 2026-10-29 |
| Kling Virtual Try-On 3.0 | Kuaishou | character | ga |  |  | 예 | vendor 2026-11-12 |
| LongCat-Video-Avatar-1.5 | Meituan LongCat | character | ga |  |  | 예 | vendor 2026-11-12 |
| LTX 2.3 Lipsync | Lightricks | character | ga |  |  | 조건부 | third-party 2026-10-29 |
| Mirage Avatar X(구 Captions) | Mirage | character | ga |  |  | 조건부 | vendor 2026-11-12 |
| OmniHuman 2.0 | ByteDance | character | ga |  |  | 예 | vendor 2026-11-12 |
| Sync 3（Sync Labs） | Sync Labs | character | ga |  |  | 예 | vendor 2026-11-12 |
| sync react-1 | Sync Labs | character | ga |  |  | 예 | vendor 2026-11-12 |
| Synthesia Express-3 | Synthesia | character | ga |  |  | 예 | vendor 2026-11-12 |
| VEED Fabric 1.0(Fast 포함) | VEED | character | ga |  |  | 조건부 | third-party 2026-11-12 |
| Viggle-Animate | Viggle | character | ga |  |  | 조건부 | vendor 2026-11-12 |
| Viggle V4 | Viggle | character | ga |  |  | 조건부 | vendor 2026-11-12 |
| Wan 2.2 Animate(animate-mix 인물 교체 포함) | Alibaba | character | ga |  |  | 예 | third-party 2026-10-29 |
| Wan-Animate-2 | Alibaba | character | ga |  |  | 예 | vendor 2026-11-12 |
| FLUX 3 Image | Black Forest Labs | image | ga |  |  | 예 | vendor 2026-11-12 |
| FLUX 3 Image Klein | Black Forest Labs | image | ga |  |  | 조건부 | vendor 2026-11-12 |
| GPT Image 2.5 | OpenAI | image | ga |  |  | 예 | user 2026-10-29 |
| GPT Image 2.6（Sunburst / Flare） | OpenAI | image | ga |  |  | 예 | vendor 2026-11-12 |
| Grok Imagine Image 2.0 | xAI | image | ga |  |  | 예 | vendor 2026-11-12 |
| Ideogram 4.5 | Ideogram | image | ga |  |  | 조건부 | third-party 2026-11-12 |
| Kling Image 3.0 / 3.0 Omni（O3 Image） | Kuaishou | image | ga |  |  | 예 | vendor 2026-11-12 |
| MAI-Image-2.6(Flash 포함) | Microsoft AI | image | ga |  |  | 예 | vendor 2026-11-12 |
| Midjourney V8.2 | Midjourney | image | ga |  |  | 조건부 | third-party 2026-11-12 |
| MiniMax H3 Image(Highspeed 포함) | MiniMax | image | ga |  |  | 조건부 | vendor 2026-11-12 |
| Nano Banana 2 Lite（Gemini 3.1 Flash Lite Image） | Google | image | ga |  |  | 예 | vendor 2026-11-12 |
| Nano Banana 2.1 | Google | image | ga |  |  | 예 | vendor 2026-11-12 |
| Qwen Image 2.1(오픈 소스 7B, Pro / Turbo API 포함) | Alibaba | image | ga |  |  | 조건부 | vendor 2026-11-12 |
| Qwen Image 3.0 | Alibaba | image | ga |  |  | 예 | vendor 2026-11-12 |
| Qwen Image 3.0 Pro | Alibaba | image | ga |  |  | 예 | third-party 2026-10-29 |
| Seedream 5.0（Lite / Pro / Flash） | ByteDance Seed | image | ga |  |  | 예 | vendor 2026-11-12 |
| Seedream 5.5 | ByteDance Seed | image | ga |  |  | 예 | vendor 2026-11-12 |
| FlashVSR | 학술 오픈 소스 | post | ga |  |  | 조건부 | third-party 2026-10-29 |
| Real-ESRGAN | 오픈 소스 | post | ga |  |  | 예 | third-party 2026-10-29 |
| RIFE | 오픈 소스 | post | ga |  |  | 예 | knowledge 2026-10-29 |
| SeedVR2 | ByteDance Seed(오픈 소스) | post | ga |  |  | 조건부 | third-party 2026-10-29 |
| Topaz Video(Starlight 시리즈 포함) | Topaz Labs | post | ga |  |  | 예 | third-party 2026-10-29 |
| Blender | 오픈 소스 | render | ga |  |  | 예 | knowledge 2026-10-29 |
| FFmpeg | 오픈 소스 | render | ga |  |  | 예 | knowledge 2026-10-29 |
| HTML + GSAP + Playwright 녹화 | 오픈 소스 조합 | render | ga |  |  | 예 | knowledge 2026-10-29 |
| Motion Canvas | 오픈 소스 | render | ga |  |  | 예 | knowledge 2026-10-29 |
| Remotion | Remotion(오픈 소스, 상용은 라이선스 필요) | render | ga |  |  | 조건부 | knowledge 2026-10-29 |
| Hunyuan 3D（3.x） | Tencent | threed | ga |  |  | 예 | third-party 2026-10-29 |
| Rodin Gen-2.5 | Hyper3D / Deemos | threed | ga |  |  | 예 | third-party 2026-10-29 |
| Tripo P1 | Tripo | threed | ga |  |  | 예 | third-party 2026-10-29 |
| FLUX 3 Video | Black Forest Labs | video | ga | 20 | 예 | 조건부 | vendor 2026-11-12 |
| FLUX 3 Max(영상) | Black Forest Labs | video | ga | 20 | 예 | 조건부 | vendor 2026-11-12 |
| Gemini Omni Flash | Google | video | ga | 15 | 예 | 예 | vendor 2026-11-12 |
| Grok Imagine Video 1.5 | xAI | video | ga | 15 | 예 | 조건부 | vendor 2026-11-12 |
| Grok Imagine Video 1.5 Lite | xAI | video | ga | 15 | 예 | 조건부 | vendor 2026-11-12 |
| Hailuo 2.3 / 2.3 Fast | MiniMax | video | ga | 10 | 아니오 | 예 | third-party 2026-10-29 |
| HappyHorse 1.0 | Alibaba | video | ga |  |  | 조건부 | third-party 2026-11-12 |
| HeyGen Video 1 | HeyGen | video | ga | 30 | 예 | 조건부 | vendor 2026-11-12 |
| Higgsfield Genjutsu(Lite 포함) | Higgsfield | video | ga |  |  | 조건부 | vendor 2026-11-12 |
| HunyuanVideo 1.5(오픈 소스) | Tencent | video | ga |  |  | 조건부 | third-party 2026-10-29 |
| Kling 3.0(Turbo 포함) | Kuaishou | video | ga | 15 | 예 | 예 | third-party 2026-10-29 |
| Kling 4.0 | Kuaishou | video | ga | 30 | 예 | 예 | vendor 2026-11-12 |
| Kling 4.0 Flash | Kuaishou | video | ga | 20 | 예 | 예 | vendor 2026-11-12 |
| Kling O3（Omni） | Kuaishou | video | ga | 15 | 예 | 예 | vendor 2026-11-22 |
| LTX-2.5(오픈 소스) | Lightricks | video | ga |  | 예 | 조건부 | third-party 2026-11-12 |
| Luma Ray3.2 / Modify | Luma AI | video | ga | 10 | 아니오 | 예 | vendor 2026-11-12 |
| MiniMax H3 / H3 Max | MiniMax | video | ga | 15 | 예 | 조건부 | vendor 2026-11-22 |
| MiniMax H3 Max | MiniMax | video | ga | 15 | 예 | 조건부 | vendor 2026-11-12 |
| P-Video-2-Pro | Pruna AI | video | ga | 15 | 예 | 조건부 | third-party 2026-11-12 |
| Pika H3 Flex | Pika | video | ga | 15 | 예 | 조건부 | vendor 2026-11-12 |
| PixVerse V6 | PixVerse | video | ga | 15 | 예 | 예 | third-party 2026-10-29 |
| Runway Aleph 2 | Runway | video | ga |  |  | 예 | vendor 2026-11-12 |
| Runway Gen-4.5(Act-Two 포함) | Runway | video | ga | 10 | 아니오 | 예 | third-party 2026-10-29 |
| Seedance 2.0(Mini / Fast 포함) | ByteDance Seed | video | ga | 15 | 예 | 예 | third-party 2026-11-11 |
| Seedance 2.5 | ByteDance Seed | video | ga | 30 | 예 | 예 | vendor 2026-11-11 |
| Seedance 2.5 Flash | ByteDance Seed | video | preview |  | 예 | 조건부 | third-party 2026-11-12 |
| SkyReels V4 | Kunlun Skywork | video | ga |  |  | 조건부 | third-party 2026-11-12 |
| Sora 2 / Sora 2 Pro | OpenAI | video | shutdown | 20 |  | 아니오 | third-party 2026-10-29 |
| Utopai X | Utopai Studios | video | ga |  |  | 조건부 | vendor 2026-11-12 |
| Veo 3.1(Lite 포함) | Google | video | ga | 8 | 예 | 예 | third-party 2026-10-29 |
| Vidu Q3 | Shengshu | video | ga | 16 | 예 | 예 | vendor 2026-10-29 |
| Vidu Q4 Preview | Shengshu | video | preview | 16 | 예 | 조건부 | vendor 2026-11-12 |
| Wan 2.2(오픈 소스, TI2V-5B 포함) | Alibaba | video | ga |  | 아니오 | 예 | third-party 2026-10-29 |
| Wan 2.7 영상 편집 | Alibaba | video | ga |  |  | 예 | third-party 2026-10-29 |
| Wan 3.0 | Alibaba | video | ga | 30 | 예 | 예 | vendor 2026-11-12 |
| Wan VACE（Wan 2.1 VACE / Wan2.2-VACE-Fun） | Alibaba | video | ga |  | 아니오 | 예 | third-party 2026-11-14 |
