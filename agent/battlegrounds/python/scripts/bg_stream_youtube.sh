#!/usr/bin/env bash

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
  printf '%q ' "${CMD[@]/${YOUTUBE_STREAM_KEY}/***MASKED***}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
