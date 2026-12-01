"""Acoustic Air-Gap Receiver (Listener).

Listens continuously via the microphone using sounddevice, detects the
17500 Hz Start signal, calibrates per-frequency speaker/mic gain using the
Ref0 (18500 Hz) and Ref1 (19500 Hz) pulses, samples every bit on a synchronous
sample clock with exact matched-filter correlation, corrects single-bit errors
via Hamming(12,8), and verifies integrity with CRC-8.
"""

import queue
import sys
import numpy as np
import sounddevice as sd

# Audio and FSK protocol parameters (must match sender.py and index.html)
SAMPLE_RATE = 44100
FREQ_SYNC = 17500   # Start / Stop marker
FREQ_ZERO = 18500   # Bit '0'
FREQ_ONE = 19500    # Bit '1'

SYNC_DURATION = 0.24
SYNC_GAP = 0.08
BIT_DURATION = 0.060
BIT_GAP = 0.025
BIT_PERIOD = BIT_DURATION + BIT_GAP  # 0.085 s

HOP_DURATION = 0.010      # 10 ms detection hop
SYNC_WIN_DURATION = 0.030 # 30 ms matched-filter window for sync search
BIT_WIN_DURATION = 0.042  # 42 ms center window inside 60 ms bit tone
MIN_ABS_MAG = 4e-5
SYNC_SNR_THRESHOLD = 4.0
SYNC_MIN_SEC = 0.075


def crc8(data: bytes) -> int:
    """Compute CRC-8-CCITT (poly 0x07) checksum over bytes."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def hamming12_decode_bits(bits: list[int] | str) -> tuple[int, bool]:
    """Decode 12 bits using Hamming(12,8). Returns (byte_value, corrected)."""
    b = [0] + [int(x) for x in bits[:12]]
    syndrome = 0
    for p in (1, 2, 4, 8):
        parity = sum(b[pos] for pos in range(1, 13) if (pos & p)) & 1
        if parity:
            syndrome |= p

    corrected = False
    if 1 <= syndrome <= 12:
        b[syndrome] ^= 1
        corrected = True

    data_positions = (3, 5, 6, 7, 9, 10, 11, 12)
    value = 0
    for pos in data_positions:
        value = (value << 1) | b[pos]
    return value, corrected


def bits_to_text(bits: str) -> str:
    """Convert raw '0'/'1' bits (8 bits per byte) into UTF-8 text."""
    usable_len = (len(bits) // 8) * 8
    if usable_len == 0:
        return ""
    raw_bytes = bytes(int(bits[i:i + 8], 2) for i in range(0, usable_len, 8))
    return raw_bytes.decode("utf-8", errors="replace")


def select_input_device() -> tuple[int | None, int, int]:
    """Pick the best ultrasonic-capable input device (device_id, samplerate, channels)."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    for dev in devices:
        if dev["max_input_channels"] <= 0 or dev["default_samplerate"] < 44100:
            continue
        api_name = hostapis[dev["hostapi"]]["name"]
        if "WDM-KS" in api_name and "Microphone Array" in dev["name"]:
            sr = int(dev["default_samplerate"])
            ch = min(2, int(dev["max_input_channels"]))
            try:
                with sd.InputStream(device=dev["index"], samplerate=sr, channels=ch, dtype="float32"):
                    pass
                return dev["index"], sr, ch
            except sd.PortAudioError:
                pass

    default_in = sd.default.device[0]
    if default_in is not None and default_in >= 0:
        dev = sd.query_devices(default_in)
        sr = int(dev["default_samplerate"]) if dev["default_samplerate"] >= 44100 else SAMPLE_RATE
        return int(default_in), sr, 1
    return None, SAMPLE_RATE, 1


class FSKDecoder:
    """Sample-accurate synchronous FSK decoder with calibration and Hamming(12,8) ECC."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, verbose: bool = True):
        self.sample_rate = sample_rate
        self.verbose = verbose

        self.hop_size = max(1, int(round(sample_rate * HOP_DURATION)))
        self.sync_win = max(64, int(round(sample_rate * SYNC_WIN_DURATION)))
        self.bit_win = max(64, int(round(sample_rate * BIT_WIN_DURATION)))
        self.bit_period_samples = sample_rate * BIT_PERIOD
        self.sync_gap_samples = sample_rate * SYNC_GAP
        self.bit_dur_samples = sample_rate * BIT_DURATION

        self._sync_bases = self._precompute_bases(self.sync_win)
        self._bit_bases = self._precompute_bases(self.bit_win)
        self.reset_state()

    def _precompute_bases(self, n: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        t = np.arange(n, dtype=np.float64) / self.sample_rate
        win = np.hanning(n)
        norm = 2.0 / (n * float(np.mean(win)))
        bases = {}
        for label, freq in (
            ("SYNC", FREQ_SYNC),
            ("0", FREQ_ZERO),
            ("1", FREQ_ONE),
            ("N1", 16800),
            ("N2", 18000),
            ("N3", 19000),
            ("N4", 20200),
        ):
            bases[label] = (
                (win * np.cos(2.0 * np.pi * freq * t) * norm).astype(np.float32),
                (win * np.sin(2.0 * np.pi * freq * t) * norm).astype(np.float32),
            )
        return bases

    def _measure_tones(self, segment: np.ndarray, bases: dict) -> dict[str, float]:
        seg = segment.astype(np.float32, copy=False)
        out = {}
        for label, (c, s) in bases.items():
            re = float(np.dot(seg, c))
            im = float(np.dot(seg, s))
            out[label] = float(np.hypot(re, im))
        return out

    def reset_state(self) -> None:
        self.state = "IDLE"  # IDLE | WAIT_SYNC_END | CALIBRATE | DECODE_BITS | WAIT_STOP_END
        self.samples = np.zeros(0, dtype=np.float32)
        self.global_offset = 0
        self.scan_pos = 0

        self.sync_start_pos: int | None = None
        self.sync_peak = 0.0
        self.sync_end_pos: int | None = None

        self.ref_sync = 1e-4
        self.ref_0 = 1e-4
        self.ref_1 = 1e-4
        self.bit_center = 0.0
        self.bit_index = 0
        self.coded_bits: list[int] = []
        self.expected_total_bytes: int | None = None
        self.corrected_count = 0
        self.decoded_messages: list[str] = []

    def _trim_before(self, keep_from: int) -> None:
        drop = keep_from - self.global_offset
        if drop > 0:
            self.samples = self.samples[drop:]
            self.global_offset += drop

    def _at_sample(self, center: float, width: int) -> np.ndarray | None:
        start = int(round(center - width / 2)) - self.global_offset
        end = start + width
        if start < 0 or end > len(self.samples):
            return None
        return self.samples[start:end]

    def process_chunk(self, chunk: np.ndarray) -> list[str]:
        if len(chunk) == 0:
            return []
        self.samples = np.concatenate((self.samples, chunk.astype(np.float32, copy=False)))
        completed: list[str] = []

        while True:
            if self.state == "IDLE":
                if self.scan_pos - self.global_offset + self.sync_win > len(self.samples):
                    self._trim_before(max(self.global_offset, self.scan_pos - self.sync_win))
                    break

                seg = self.samples[
                    self.scan_pos - self.global_offset : self.scan_pos - self.global_offset + self.sync_win
                ]
                m = self._measure_tones(seg, self._sync_bases)
                noise = float(np.median([m["N1"], m["N2"], m["N3"], m["N4"]])) + 1e-9

                if (
                    m["SYNC"] > MIN_ABS_MAG
                    and m["SYNC"] > noise * SYNC_SNR_THRESHOLD
                    and m["SYNC"] > max(m["0"], m["1"]) * 1.5
                ):
                    if self.sync_start_pos is None:
                        self.sync_start_pos = self.scan_pos
                        self.sync_peak = m["SYNC"]
                    else:
                        self.sync_peak = max(self.sync_peak, m["SYNC"])

                    if (self.scan_pos - self.sync_start_pos) >= self.sample_rate * SYNC_MIN_SEC:
                        self.state = "WAIT_SYNC_END"
                else:
                    self.sync_start_pos = None
                    self.sync_peak = 0.0

                self.scan_pos += self.hop_size
                continue

            if self.state == "WAIT_SYNC_END":
                if self.scan_pos - self.global_offset + self.sync_win > len(self.samples):
                    break

                seg = self.samples[
                    self.scan_pos - self.global_offset : self.scan_pos - self.global_offset + self.sync_win
                ]
                m = self._measure_tones(seg, self._sync_bases)
                self.sync_peak = max(self.sync_peak, m["SYNC"])

                if m["SYNC"] < self.sync_peak * 0.45:
                    # Exact end of the 17500 Hz Start tone (center of falling window)
                    self.sync_end_pos = self.scan_pos + self.sync_win // 2
                    self.ref_sync = self.sync_peak
                    self.state = "CALIBRATE"
                    continue

                self.scan_pos += self.hop_size
                continue

            if self.state == "CALIBRATE":
                expected_c0 = self.sync_end_pos + self.sync_gap_samples + self.bit_dur_samples * 0.5
                expected_c1 = expected_c0 + self.bit_period_samples
                search_margin = int(round(self.sample_rate * 0.035))
                needed_end = int(round(expected_c1 + search_margin + self.bit_win / 2))

                if needed_end - self.global_offset > len(self.samples):
                    break

                step = max(1, int(round(self.sample_rate * 0.002)))
                best_c0, best_p0 = expected_c0, -1.0
                for cand in range(int(expected_c0 - search_margin), int(expected_c0 + search_margin) + 1, step):
                    seg = self._at_sample(cand, self.bit_win)
                    if seg is not None:
                        p = self._measure_tones(seg, self._bit_bases)["0"]
                        if p > best_p0:
                            best_p0, best_c0 = p, float(cand)

                fine_margin = int(round(self.sample_rate * 0.015))
                expected_c1_from_c0 = best_c0 + self.bit_period_samples
                best_c1, best_p1 = expected_c1_from_c0, -1.0
                for cand in range(int(expected_c1_from_c0 - fine_margin), int(expected_c1_from_c0 + fine_margin) + 1, step):
                    seg = self._at_sample(cand, self.bit_win)
                    if seg is not None:
                        p = self._measure_tones(seg, self._bit_bases)["1"]
                        if p > best_p1:
                            best_p1, best_c1 = p, float(cand)

                self.ref_0 = max(best_p0, MIN_ABS_MAG)
                self.ref_1 = max(best_p1, MIN_ABS_MAG)
                self.bit_center = 0.5 * ((best_c0 + self.bit_period_samples) + best_c1) + self.bit_period_samples
                self.bit_index = 0
                self.coded_bits = []
                self.expected_total_bytes = None
                self.corrected_count = 0
                self.state = "DECODE_BITS"

                if self.verbose:
                    print(
                        f"\n[START] Kalibratsiya OK (Sync={self.ref_sync:.4f}, "
                        f"Ref0={self.ref_0:.4f}, Ref1={self.ref_1:.4f}). Qabul qilinmoqda...",
                        flush=True,
                    )
                continue

            if self.state == "DECODE_BITS":
                track_shift = int(round(self.sample_rate * 0.004))
                needed_end = int(round(self.bit_center + track_shift + self.bit_win / 2))
                if needed_end - self.global_offset > len(self.samples):
                    break

                seg = self._at_sample(self.bit_center, self.bit_win)
                m = self._measure_tones(seg, self._bit_bases)

                norm_sync = m["SYNC"] / self.ref_sync
                norm_0 = m["0"] / self.ref_0
                norm_1 = m["1"] / self.ref_1

                # Stop condition: either STOP tone arrived or exact length completed
                if (
                    self.bit_index >= 36
                    and norm_sync > 0.35
                    and norm_sync > max(norm_0, norm_1) * 1.35
                ):
                    msg = self._finalize_frame()
                    if msg is not None:
                        completed.append(msg)
                    self.state = "WAIT_STOP_END"
                    self.scan_pos = int(round(self.bit_center))
                    continue

                bit = 1 if norm_1 >= norm_0 else 0
                self.coded_bits.append(bit)

                # Early-late fine clock tracking on the active symbol
                seg_e = self._at_sample(self.bit_center - track_shift, self.bit_win)
                seg_l = self._at_sample(self.bit_center + track_shift, self.bit_win)
                if seg_e is not None and seg_l is not None:
                    key = "1" if bit == 1 else "0"
                    pe = self._measure_tones(seg_e, self._bit_bases)[key]
                    pl = self._measure_tones(seg_l, self._bit_bases)[key]
                    if pe + pl > 0:
                        self.bit_center += ((pl - pe) / (pe + pl)) * track_shift * 0.35

                # Decode header length as soon as 2 bytes (24 Hamming bits) arrive
                if len(self.coded_bits) == 24 and self.expected_total_bytes is None:
                    b0, c0 = hamming12_decode_bits(self.coded_bits[0:12])
                    b1, c1 = hamming12_decode_bits(self.coded_bits[12:24])
                    self.corrected_count += int(c0) + int(c1)
                    payload_len = (b0 << 8) | b1
                    if payload_len <= 4096:
                        self.expected_total_bytes = 2 + payload_len + 1

                self.bit_index += 1
                self.bit_center += self.bit_period_samples
                self._trim_before(int(round(self.bit_center - self.bit_win * 2)))

                if (
                    self.expected_total_bytes is not None
                    and len(self.coded_bits) >= self.expected_total_bytes * 12
                ):
                    msg = self._finalize_frame()
                    if msg is not None:
                        completed.append(msg)
                    self.state = "WAIT_STOP_END"
                    self.scan_pos = int(round(self.bit_center))
                elif self.bit_index > 12000:
                    if self.verbose:
                        print("\n[TIMEOUT] Xabar haddan tashqari uzun, bekor qilindi.")
                    self.state = "IDLE"
                    self.scan_pos = int(round(self.bit_center))
                continue

            if self.state == "WAIT_STOP_END":
                if self.scan_pos - self.global_offset + self.sync_win > len(self.samples):
                    break
                seg = self.samples[
                    self.scan_pos - self.global_offset : self.scan_pos - self.global_offset + self.sync_win
                ]
                m = self._measure_tones(seg, self._sync_bases)
                if m["SYNC"] < self.ref_sync * 0.35:
                    self.state = "IDLE"
                    self.sync_start_pos = None
                    self.sync_peak = 0.0
                self.scan_pos += self.hop_size
                continue

        return completed

    def _finalize_frame(self) -> str | None:
        num_bytes = len(self.coded_bits) // 12
        if num_bytes < 3:
            return None

        raw_bytes = bytearray()
        corrected = self.corrected_count if num_bytes > 2 else 0
        # Decode all bytes cleanly from self.coded_bits
        corrected = 0
        for i in range(num_bytes):
            val, was_corr = hamming12_decode_bits(self.coded_bits[i * 12 : (i + 1) * 12])
            raw_bytes.append(val)
            if was_corr:
                corrected += 1

        payload_len = (raw_bytes[0] << 8) | raw_bytes[1]
        if len(raw_bytes) < 2 + payload_len + 1:
            payload = bytes(raw_bytes[2:-1]) if len(raw_bytes) > 3 else bytes(raw_bytes)
            crc_ok = False
        else:
            header_and_payload = bytes(raw_bytes[: 2 + payload_len])
            recv_crc = raw_bytes[2 + payload_len]
            crc_ok = crc8(header_and_payload) == recv_crc
            payload = bytes(raw_bytes[2 : 2 + payload_len])

        text = payload.decode("utf-8", errors="replace")
        self.decoded_messages.append(text)
        if self.verbose:
            raw_bits = "".join(f"{b:08b}" for b in payload)
            print(f"Bitlar ({len(raw_bits)} bit): {' '.join(raw_bits[i:i+8] for i in range(0, len(raw_bits), 8))}")
            print(f"[STOP] CRC-8: {'OK' if crc_ok else 'XATO'} | Tuzatilgan bitlar (Hamming): {corrected}")
            print(f"Qabul qilingan matn: {text}\n")
            print("Keyingi xabar kutilmoqda...")
        return text


def main() -> None:
    device_id, sample_rate, channels = select_input_device()
    dev_name = sd.query_devices(device_id)["name"] if device_id is not None else "Default"

    print("=== Acoustic Air-Gap: Receiver (Qabul qiluvchi) ===")
    print(f"Mikrofon: [{device_id}] {dev_name} ({sample_rate} Hz, {channels} ch)")
    print(
        f"Tinglanayotgan chastotalar: Start/Stop = {FREQ_SYNC} Hz | "
        f"0 = {FREQ_ZERO} Hz | 1 = {FREQ_ONE} Hz (Synchronous + Hamming 12,8 + CRC-8)"
    )
    print("Mikrofon orqali signal kutilmoqda... (To'xtatish uchun Ctrl+C)\n")

    audio_queue: queue.Queue[np.ndarray] = queue.Queue()
    decoder = FSKDecoder(sample_rate=sample_rate, verbose=True)

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[Audio status]: {status}", file=sys.stderr)
        audio_queue.put(indata[:, 0].copy())

    try:
        with sd.InputStream(
            device=device_id,
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
            blocksize=decoder.hop_size,
            callback=audio_callback,
        ):
            while True:
                chunk = audio_queue.get()
                decoder.process_chunk(chunk)
    except KeyboardInterrupt:
        print("\nQabul qiluvchi to'xtatildi.")
    except sd.PortAudioError as exc:
        print(f"Mikrofon xatosi: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
