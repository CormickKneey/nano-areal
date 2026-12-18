#!/usr/bin/env bash
# Hardware-accelerated 720p@24fps YouTube Live RTMP streamer for macOS (VideoToolbox).
#
# Usage:
#   # Verify your avfoundation screen capture device index first:
#   #   ffmpeg -f avfoundation -list_devices true -i ""
#   # Note: On Macs with Continuity / Studio cameras, screen capture devices are
#   # often `[3] Capture screen 0` / `[4] Capture screen 1` rather than index 1.
#   export YOUTUBE_STREAM_KEY="xxxx-xxxx-xxxx-xxxx-xxxx"
#   VIDEO_DEVICE="3" ./scripts/bg_stream_youtube.sh
#
# Optional overrides:
#   VIDEO_DEVICE="1"         # avfoundation screen capture index (verify via: ffmpeg -f avfoundation -list_devices true -i ""; often 3/4 on Macs with Continuity/Studio cameras)
#   AUDIO_DEVICE="none"      # audio input index or "none" (generates silent AAC track required by YouTube)
#   FPS="24"
#   VIDEO_BITRATE="2500k"
#   RTMP_URL="rtmp://a.rtmp.youtube.com/live2"
#   DRY_RUN="1"              # print ffmpeg command without starting stream

set -euo pipefail

if [[ -z "${YOUTUBE_STREAM_KEY:-}" ]]; then
  echo "Error: YOUTUBE_STREAM_KEY environment variable is not set." >&2
  echo "Set it with: export YOUTUBE_STREAM_KEY='your-stream-key'" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Error: ffmpeg not found in PATH. Install with: brew install ffmpeg" >&2
  exit 1
fi

VIDEO_DEVICE="${VIDEO_DEVICE:-1}"
AUDIO_DEVICE="${AUDIO_DEVICE:-none}"
FPS="${FPS:-24}"
VIDEO_BITRATE="${VIDEO_BITRATE:-2500k}"
MAXRATE="${MAXRATE:-3000k}"
BUFSIZE="${BUFSIZE:-5000k}"
GOP="$((FPS * 2))"
RTMP_BASE="${RTMP_URL:-rtmp://a.rtmp.youtube.com/live2}"
TARGET_URL="${RTMP_BASE}/${YOUTUBE_STREAM_KEY}"

CMD=(
  ffmpeg
  -hide_banner
  -loglevel warning
  -f avfoundation
  -framerate "${FPS}"
  -capture_cursor 1
  -i "${VIDEO_DEVICE}:${AUDIO_DEVICE}"
)

if [[ "${AUDIO_DEVICE}" == "none" ]]; then
  CMD+=(
    -f lavfi
    -i "anullsrc=channel_layout=stereo:sample_rate=44100"
  )
fi

CMD+=(
  -vf "scale=1280:720:flags=lanczos,format=nv12"
  -c:v h264_videotoolbox
  -profile:v high
  -realtime 1
  -b:v "${VIDEO_BITRATE}"
  -maxrate "${MAXRATE}"
  -bufsize "${BUFSIZE}"
  -g "${GOP}"
  -keyint_min "${GOP}"
  -c:a aac
  -b:a 128k
  -ar 44100
  -f flv
  "${TARGET_URL}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  # Mask stream key in dry-run output
  printf '%q ' "${CMD[@]/${YOUTUBE_STREAM_KEY}/***MASKED***}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
