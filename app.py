import cv2
import sys
import base64
import threading
import time
import numpy as np
import ollama
from flask import Flask, render_template
from flask_socketio import SocketIO

import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from health_analyzer import HealthAnalyzer
from modules.vitals.heart_rate_estimator import HeartRateEstimator

app    = Flask(__name__)
socket = SocketIO(app, cors_allowed_origins="*",
                  async_mode='threading')

analyzer     = HealthAnalyzer()
hr_estimator = HeartRateEstimator(measurement_seconds=15)

# ---------------------------------------------------------------
# Shared state between the fast camera/video loop and the slow
# background "heavy analysis" thread (skin CNN, eyes/lips/nose
# scoring). A lock protects everything that's written by one
# thread and read by the other.
# ---------------------------------------------------------------
state_lock     = threading.Lock()
latest_frame   = None      # most recent raw frame (for heavy thread)
latest_face    = None      # most recent face_result (points, symmetry)
latest_heavy   = {}         # most recent skin/eyes/lips/nose/alerts dict
report         = "Initializing health analysis..."
generating     = False

# Box colors (B, G, R)
COLOR_EYE  = (0, 255, 255)   # yellow
COLOR_NOSE = (255, 200, 0)   # cyan-blue
COLOR_LIP  = (0, 0, 255)     # red
COLOR_FACE = (0, 255, 0)     # green


def gen_report(r):
    global report, generating
    if generating:
        return
    generating = True
    def run():
        global report, generating
        try:
            prompt = (
                f"Health scan: "
                f"Face symmetry {r['face']['symmetry']:.0f}%, "
                f"Skin: {r['skin']['disease']} "
                f"({r['skin']['confidence']:.0f}% confidence), "
                f"Eye fatigue: {r['eyes']['fatigue']}, "
                f"Lip color: {r['lips']['lip_color']}, "
                f"Alerts: {len(r['alerts'])}. "
                f"Write 2 sentences health summary "
                f"in plain professional English."
            )
            resp = ollama.chat(
                model='phi3:mini',
                messages=[{
                    'role': 'user',
                    'content': prompt
                }]
            )
            raw = resp['message']['content']
            sentences = raw.replace('\n',' ').split('.')
            report = '. '.join(
                sentences[:2]).strip() + '.'
        except:
            report = "Analysis complete."
        generating = False
    threading.Thread(target=run,
                     daemon=True).start()


def safe_bool(val):
    return bool(val)


def safe_float(val, default=0.0):
    try:
        return float(val)
    except:
        return default


def safe_str(val, default=''):
    try:
        return str(val)
    except:
        return default


def bounding_rect(points, indices, frame_shape, pad=8):
    """Compute a padded bounding box (x1,y1,x2,y2) around a set of
    landmark indices, clipped to the frame."""
    pts = [points[i] for i in indices if i in points]
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1 = min(xs) - pad, min(ys) - pad
    x2, y2 = max(xs) + pad, max(ys) + pad
    h, w = frame_shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    return (x1, y1, x2, y2)


def draw_box(frame, box, color, label=None):
    if box is None:
        return
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(frame, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                    cv2.LINE_AA)


def draw_face_boxes(frame, points):
    """Draw live bounding boxes for eyes, nose, lips (and overall
    face) directly on the frame using the face-mesh landmarks that
    were just computed for THIS frame. This runs every frame so the
    boxes track the face instantly (e.g. when you turn your head)."""
    if not points:
        return frame

    left_eye  = analyzer.eyes.LEFT_EYE
    right_eye = analyzer.eyes.RIGHT_EYE
    lips      = analyzer.lips.OUTER_LIPS
    nose_pts  = [1, 2, 98, 327, 129, 358]

    draw_box(frame, bounding_rect(points, left_eye, frame.shape, pad=6),
              COLOR_EYE, "Eye")
    draw_box(frame, bounding_rect(points, right_eye, frame.shape, pad=6),
              COLOR_EYE, "Eye")
    draw_box(frame, bounding_rect(points, nose_pts, frame.shape, pad=8),
              COLOR_NOSE, "Nose")
    draw_box(frame, bounding_rect(points, lips, frame.shape, pad=6),
              COLOR_LIP, "Lips")

    # Overall face box from all landmark points
    all_idx = list(points.keys())
    draw_box(frame, bounding_rect(points, all_idx, frame.shape, pad=10),
              COLOR_FACE, "Face")

    return frame


def heavy_analysis_loop():
    """Runs the EXPENSIVE steps (skin-disease CNN, eyes/lips/nose
    scoring, alerts, heart rate) in the background on a slower cadence,
    so they never block the live video stream. Reads the latest frame
    + latest face landmarks that the fast camera loop keeps updated."""
    global latest_heavy, report
    counter = 0
    while True:
        with state_lock:
            frame = None if latest_frame is None else latest_frame.copy()
            face  = latest_face

        if frame is None or face is None:
            time.sleep(0.05)
            continue

        try:
            results = analyzer.analyze_heavy(frame, face)

            with state_lock:
                latest_heavy = results

            if counter % 15 == 0:  # roughly every ~15 heavy cycles
                gen_report(results)
        except Exception as e:
            print("heavy_analysis_loop error:", e)

        counter += 1
        # Heavy cycle target: a few times per second is plenty for
        # skin/eyes/lips/nose stats -- they don't need to run at
        # video frame-rate. Tune this down if your CPU/GPU is slow.
        time.sleep(0.3)


def camera_loop():
    global latest_frame, latest_face

    cap = cv2.VideoCapture(0)
    t0  = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        fps = 1 / max(time.time() - t0, 0.001)
        t0  = time.time()

        # --- FAST PATH: runs on every single frame ---------------
        # Face landmark detection (mediapipe) is cheap enough to run
        # every frame, so the box overlay tracks your face instantly
        # (turn left/right and it updates immediately).
        face_result = analyzer.face.analyze(frame)
        points = face_result['points'] if face_result else None

        # Heart rate (rPPG) needs a sample every frame to build its
        # pulse signal -- it's cheap (just averaging small pixel
        # patches), so keep it in the fast path, NOT the heavy thread.
        bpm, hr_quality, hr_status, hr_progress = (None, None, 'no_face', 0)
        if face_result is not None:
            bpm, hr_quality, hr_status, hr_progress = hr_estimator.update(frame, points)
        else:
            # No face this frame -- tell the estimator so that when a
            # face comes back (possibly a different person) it starts
            # a brand-new measurement instead of reusing old data.
            hr_estimator.face_lost()

        if face_result is not None:
            draw_face_boxes(frame, points)
            with state_lock:
                latest_frame = frame.copy()
                latest_face  = face_result

        # Grab whatever the (slower) heavy-analysis thread has most
        # recently produced -- never blocks on it.
        with state_lock:
            heavy = latest_heavy

        # Encode frame to base64 for browser -- sent EVERY frame now
        _, buf = cv2.imencode(
            '.jpg', frame,
            [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_b64 = base64.b64encode(buf).decode('utf-8')

        skin   = heavy.get('skin',  {})
        eyes   = heavy.get('eyes',  {})
        lips   = heavy.get('lips',  {})
        nose   = heavy.get('nose',  {})
        face   = heavy.get('face',  face_result or {})
        alerts = heavy.get('alerts', [])

        raw_scores = skin.get('all_scores', {})
        clean_scores = {
            safe_str(k): round(safe_float(v), 1)
            for k, v in raw_scores.items()
        }

        data = {
            'frame' : frame_b64,
            'fps'   : round(safe_float(fps), 1),
            'report': safe_str(report),
            'face': {
                'symmetry' : round(safe_float(
                    face.get('symmetry', 0)), 1),
                'landmarks': int(len(
                    face.get('points', {}))),
            },
            'skin': {
                'disease'   : safe_str(
                    skin.get('disease', '')),
                'confidence': round(safe_float(
                    skin.get('confidence', 0)), 1),
                'urgent'    : safe_bool(
                    skin.get('urgent', False)),
                'scores'    : clean_scores,
            },
            'eyes': {
                'fatigue'      : safe_bool(
                    eyes.get('fatigue', False)),
                'fatigue_score': round(safe_float(
                    eyes.get('fatigue_score', 0)), 1),
                'redness'      : round(safe_float(
                    eyes.get('redness', 0)), 1),
                'dark_circles' : safe_bool(
                    eyes.get('dark_circles', False)),
            },
            'lips': {
                'lip_color': safe_str(
                    lips.get('lip_color', 'Normal')),
                'cyanosis' : safe_bool(
                    lips.get('cyanosis', False)),
                'pallor'   : safe_bool(
                    lips.get('pallor', False)),
                'dryness'  : safe_bool(
                    lips.get('dryness', False)),
                'symmetry' : round(safe_float(
                    lips.get('symmetry', 0)), 1),
            },
            'nose': {
                'redness'     : round(safe_float(
                    nose.get('redness', 0)), 1),
                'pore_size'   : safe_str(
                    nose.get('pore_size', 'Normal')),
                'blackheads'  : safe_bool(
                    nose.get('blackheads', False)),
                'color_change': safe_str(
                    nose.get('color_change',
                             'Normal')),
                'symmetry'    : round(safe_float(
                    nose.get('symmetry', 0)), 1),
            },
            'alerts': [
                {
                    'level'  : safe_str(a['level']),
                    'message': safe_str(a['message'])
                }
                for a in alerts
            ],
            'sensors': {
                'temperature': 'Pending (needs IR sensor)',
                'heart_rate' : (f'{bpm} bpm' if bpm else
                    (f'Measuring... {hr_progress}%' if hr_status == 'measuring'
                     else 'Low signal — adjust lighting/position')),
                'spo2'       : 'Pending (needs SpO2 sensor)',
                'hrv'        : 'Pending (needs SpO2 sensor)',
            }
        }

        socket.emit('health_data', data)
        # ~30fps cap on streaming; lower this (e.g. 0.05) if the
        # network/browser can't keep up, raise it for smoother video.
        time.sleep(0.01)


@app.route('/')
def index():
    return render_template('index.html')


if __name__ == '__main__':
    t1 = threading.Thread(target=camera_loop, daemon=True)
    t2 = threading.Thread(target=heavy_analysis_loop, daemon=True)
    t1.start()
    t2.start()
    print("\nMirror Analyzer Web Dashboard")
    print("Open Chrome and go to:")
    print("http://localhost:5000\n")
    socket.run(app, host='0.0.0.0',
               port=5000, debug=False)
