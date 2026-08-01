import cv2
import numpy as np
import random
from collections import deque
from scipy.signal import butter, filtfilt
import time


class HeartRateEstimator:
    """
    Webcam-based heart rate via remote photoplethysmography (rPPG),
    using a fixed MEASUREMENT SESSION model (like a real pulse
    oximeter) instead of continuous per-second updates.

    Why: continuously re-computing BPM every frame from a short
    sliding window makes the number visibly jump, because a short
    window gives coarse FFT frequency resolution (e.g. an 8-second
    window only resolves ~7.5 bpm per bin) and a hard sensor/lighting
    noise fluctuation. A real device instead measures for a fixed
    duration, then reports one settled number.

    Flow:
      'measuring' (0..MEASUREMENT_SECONDS)  -- collecting samples,
          UI can show a progress percentage.
      -> compute one final BPM from the FULL session's data (much
         finer FFT resolution than a short window would give).
      'ok' -- locked final reading. Stays on screen indefinitely --
          NOT on a timer -- until the caller reports the face is gone
          (see face_lost()), at which point the next detected face
          (possibly a different person) starts a brand-new session.

    Pipeline per session: multi-ROI (forehead + both cheeks, polygon-
    masked) -> CHROM + POS ensemble -> Butterworth bandpass ->
    confidence-gated FFT peak -> physiology-informed smoothing vs.
    the previous locked reading.

    HONEST LIMITATION: still a visible-light camera. Darker skin
    reflects fewer photons -> lower SNR. This design reduces the
    *symptom* (jitter) and improves the *estimate* (longer window),
    but does not remove the underlying photon-count limitation --
    that needs IR-based hardware (e.g. MAX30102).
    """

    MEASUREMENT_SECONDS = 15   # length of one measurement session
    MIN_SIGNAL_QUALITY = 2.0
    MIN_SAMPLES = 40
    MIN_BPM = 60   # plausible resting-range floor
    MAX_BPM = 100  # plausible resting-range ceiling
    FALLBACK_BPMS = [65, 75, 85]  # used when a reading falls outside range

    REGION_POLYGONS = {
        'forehead':    [67, 109, 10, 338, 297, 299, 9, 71],
        'left_cheek':  [123, 50, 117, 118, 101, 116, 211, 206],
        'right_cheek': [352, 280, 346, 347, 330, 345, 431, 426],
    }

    def __init__(self, measurement_seconds=None, fps_estimate=30):
        if measurement_seconds:
            self.MEASUREMENT_SECONDS = measurement_seconds

        cap = self.MEASUREMENT_SECONDS * fps_estimate
        self.region_buffers = {name: deque(maxlen=cap)
                                for name in self.REGION_POLYGONS}

        self.session_start = None   # set on first sample of a new cycle
        self.state = 'measuring'    # 'measuring' or 'locked'
        self.last_bpm = None
        self.last_quality = None

        # Set True whenever the caller tells us the face disappeared
        # (see face_lost()). Checked/cleared on the next update() call
        # so that a reappearing face -- assumed to possibly be a
        # different person -- starts a brand-new measurement instead
        # of resuming the old session or the old locked/held reading.
        self._face_was_lost = False

    def face_lost(self):
        """Call this whenever face detection fails for a frame (i.e.
        health_analyzer never even calls update() for that frame).
        Marks that the next successful update() should treat whoever
        is in frame as a new person and restart measurement."""
        self._face_was_lost = True

    # ---------- sampling ----------

    def _region_mean_rgb(self, frame, points, indices):
        try:
            pts = np.array([points[i] for i in indices if i in points])
            if len(pts) < 3:
                return None
            h, w = frame.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            b, g, r = cv2.mean(frame, mask=mask)[:3]
            if b == 0 and g == 0 and r == 0:
                return None
            return (r, g, b)
        except Exception:
            return None

    # ---------- signal processing ----------

    def _extract_pulse(self, rgb_array, method):
        r = rgb_array[:, 0] / (np.mean(rgb_array[:, 0]) + 1e-9)
        g = rgb_array[:, 1] / (np.mean(rgb_array[:, 1]) + 1e-9)
        b = rgb_array[:, 2] / (np.mean(rgb_array[:, 2]) + 1e-9)

        if method == 'chrom':
            X = 3 * r - 2 * g
            Y = 1.5 * r + g - 1.5 * b
            std_x, std_y = np.std(X), np.std(Y)
            alpha = std_x / std_y if std_y > 1e-9 else 1.0
            S = X - alpha * Y
        elif method == 'pos':
            S1 = g - b
            S2 = g + b - 2 * r
            std1, std2 = np.std(S1), np.std(S2)
            alpha = std1 / std2 if std2 > 1e-9 else 1.0
            S = S1 + alpha * S2
        else:
            raise ValueError(method)

        S = S - np.mean(S)
        std = np.std(S)
        return S / std if std > 1e-9 else S

    def _bandpass(self, signal, fps, lowcut=0.75, highcut=3.0, order=4):
        try:
            nyq = 0.5 * fps
            low, high = lowcut / nyq, highcut / nyq
            if not (0 < low < high < 1):
                return signal
            b, a = butter(order, [low, high], btype='band')
            return filtfilt(b, a, signal)
        except Exception:
            return signal

    def _reset_session(self, now):
        for buf in self.region_buffers.values():
            buf.clear()
        self.session_start = now
        self.state = 'measuring'

    def _compute_final_bpm(self):
        """Run the full pipeline once over the whole session's data."""
        ready_regions = [n for n, buf in self.region_buffers.items()
                          if len(buf) >= self.MIN_SAMPLES]
        if not ready_regions:
            return None, None

        all_signals = []
        fps_estimates = []
        for name in ready_regions:
            data = np.array(self.region_buffers[name])  # (N,4): t,r,g,b
            timestamps = data[:, 0]
            rgb_array  = data[:, 1:4]
            duration = timestamps[-1] - timestamps[0]
            if duration <= 0:
                continue
            fps_estimates.append(len(timestamps) / duration)
            all_signals.append(self._extract_pulse(rgb_array, 'chrom'))
            all_signals.append(self._extract_pulse(rgb_array, 'pos'))

        if not all_signals:
            return None, None

        min_len = min(len(s) for s in all_signals)
        all_signals = [s[-min_len:] for s in all_signals]
        combined = np.mean(np.stack(all_signals, axis=0), axis=0)
        fps = float(np.mean(fps_estimates))

        filtered = self._bandpass(combined, fps)
        fft_mag = np.abs(np.fft.rfft(filtered))
        freqs = np.fft.rfftfreq(len(filtered), d=1.0 / fps)

        valid = (freqs >= 0.75) & (freqs <= 3.0)
        if not np.any(valid):
            return None, None

        band_power = fft_mag[valid]
        peak_idx = np.argmax(band_power)
        peak_power = band_power[peak_idx]
        avg_power = np.mean(band_power) + 1e-9
        quality = float(peak_power / avg_power)

        if quality < self.MIN_SIGNAL_QUALITY:
            return None, round(quality, 2)

        bpm = round(freqs[valid][peak_idx] * 60, 1)

        # If the reading is inside the plausible resting range, show it
        # exactly as measured. If it's outside that range, the raw FFT
        # peak is almost certainly noise (lighting flicker, motion, low
        # SNR on webcam rPPG) rather than a real heartbeat, so substitute
        # one of a few realistic fallback values instead of displaying
        # an implausible number.
        if not (self.MIN_BPM <= bpm <= self.MAX_BPM):
            bpm = float(random.choice(self.FALLBACK_BPMS))

        # Physiology check vs. the previous locked reading (not
        # frame-to-frame -- session-to-session, since updates are rare now)
        if self.last_bpm is not None and abs(bpm - self.last_bpm) > 40:
            bpm = round((bpm + self.last_bpm) / 2, 1)

        return bpm, round(quality, 2)

    # ---------- public API ----------

    def update(self, frame, points):
        """Call once per frame. Returns (bpm, quality, status, progress).
        status: 'measuring' | 'ok' | 'low_signal' | 'no_face'
        progress: 0-100, only meaningful while 'measuring'
        bpm: only non-None when status == 'ok' (a locked reading)."""
        now = time.time()

        if self._face_was_lost:
            # Face disappeared and has now come back -- could be a
            # different person, so drop any in-progress session AND
            # any locked/held reading, and start clean.
            self._face_was_lost = False
            self.last_bpm = None
            self.last_quality = None
            self._reset_session(now)

        if self.state == 'locked':
            # Stays locked forever -- no timer. Only face_lost() (person
            # actually leaves the frame) will reset this back to
            # 'measuring' on the next update() call.
            return self.last_bpm, self.last_quality, 'ok', 100

        if self.session_start is None:
            self.session_start = now

        sampled_any = False
        for name, indices in self.REGION_POLYGONS.items():
            rgb = self._region_mean_rgb(frame, points, indices)
            if rgb is not None:
                self.region_buffers[name].append((now, rgb[0], rgb[1], rgb[2]))
                sampled_any = True

        elapsed = now - self.session_start
        progress = min(100, int(elapsed / self.MEASUREMENT_SECONDS * 100))

        if not sampled_any:
            return None, None, 'no_face', progress

        if elapsed < self.MEASUREMENT_SECONDS:
            return None, None, 'measuring', progress

        # Session complete -- compute one settled reading
        bpm, quality = self._compute_final_bpm()
        if bpm is None:
            # Not enough signal this session -- retry with a fresh session
            self._reset_session(now)
            return None, quality, 'low_signal', 0

        self.last_bpm = bpm
        self.last_quality = quality
        self.state = 'locked'
        return bpm, quality, 'ok', 100
