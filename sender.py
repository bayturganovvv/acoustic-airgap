"""Acoustic Air-Gap Sender (Transmitter).

Encodes UTF-8 text into a framed payload (2-byte length + payload + CRC-8),
applies Hamming(12,8) forward error correction, and modulates using calibrated
ultrasonic FSK audio tones via numpy and sounddevice:
    - 17500 Hz: Start / Stop sync signal
    - 18500 Hz: Binary '0' (and Ref0 calibration pulse)
    - 19500 Hz: Binary '1' (and Ref1 calibration pulse)
"""

import sys
import numpy as np
import sounddevice as sd

# Audio and FSK protocol parameters (must match receiver.py and index.html)
SAMPLE_RATE = 44100
FREQ_SYNC = 17500   # Start / Stop marker
FREQ_ZERO = 18500   # Bit '0'
FREQ_ONE = 19500    # Bit '1'

SYNC_DURATION = 0.24   # seconds for start/stop tone
SYNC_GAP = 0.08        # silence after start tone
BIT_DURATION = 0.060   # seconds per bit tone
BIT_GAP = 0.025        # silence between bits (BIT_PERIOD = 0.085 s)
LEAD_SILENCE = 0.25    # wake-up padding so audio device doesn't clip start
TRAIL_SILENCE = 0.15   # trailing padding
RAMP_DURATION = 0.006  # cosine fade-in/fade-out to avoid audible clicks
AMPLITUDE = 0.85       # output volume (0.0 - 1.0)


def crc8(data: bytes) -> int:
    """Compute CRC-8-CCITT (poly 0x07) checksum over bytes."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def hamming12_encode_byte(byte: int) -> str:
    """Encode an 8-bit integer into a 12-bit Hamming(12,8) codeword string."""
    d = [(byte >> (7 - i)) & 1 for i in range(8)]
    b = [0] * 13  # 1-indexed [1..12]
    data_positions = (3, 5, 6, 7, 9, 10, 11, 12)
    for idx, pos in enumerate(data_positions):
        b[pos] = d[idx]

    for p in (1, 2, 4, 8):
        b[p] = sum(b[pos] for pos in range(1, 13) if (pos & p) and pos != p) & 1

    return "".join(str(b[pos]) for pos in range(1, 13))


def build_frame_bits(text: str) -> tuple[str, str]:
    """Return (hamming_coded_bits, raw_payload_bits) for UTF-8 text."""
    payload = text.encode("utf-8")
    if len(payload) > 65535:
        raise ValueError("Matn juda uzun (maksimum 65535 bayt).")

    header = len(payload).to_bytes(2, "big")
    frame = header + payload + bytes([crc8(header + payload)])

    raw_bits = "".join(f"{byte:08b}" for byte in payload)
    coded_bits = "".join(hamming12_encode_byte(byte) for byte in frame)
    return coded_bits, raw_bits


def text_to_bits(text: str) -> str:
    """Convert UTF-8 text into raw binary bits (8 bits per byte)."""
    return "".join(f"{byte:08b}" for byte in text.encode("utf-8"))


def generate_tone(freq: float, duration: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate a smooth sine wave burst with raised-cosine fade-in/fade-out."""
    num_samples = int(round(sample_rate * duration))
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    wave = np.sin(2.0 * np.pi * freq * t).astype(np.float32)

    ramp_samples = min(int(round(sample_rate * RAMP_DURATION)), num_samples // 2)
    if ramp_samples > 0:
        fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_samples) / ramp_samples))
        fade_out = fade_in[::-1]
        wave[:ramp_samples] *= fade_in.astype(np.float32)
        wave[-ramp_samples:] *= fade_out.astype(np.float32)

    return wave * AMPLITUDE


def generate_silence(duration: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate silence of the given duration in seconds."""
    return np.zeros(int(round(sample_rate * duration)), dtype=np.float32)


def encode_message(text: str, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, str]:
    """Encode text into a calibrated ultrasonic FSK waveform and return (signal, raw_bits)."""
    coded_bits, raw_bits = build_frame_bits(text)

    sync_tone = generate_tone(FREQ_SYNC, SYNC_DURATION, sample_rate)
    sync_gap = generate_silence(SYNC_GAP, sample_rate)
    tone_zero = generate_tone(FREQ_ZERO, BIT_DURATION, sample_rate)
    tone_one = generate_tone(FREQ_ONE, BIT_DURATION, sample_rate)
    bit_gap = generate_silence(BIT_GAP, sample_rate)

    # Start sync + Ref0 + Ref1 calibration pulses before payload
    segments = [
        generate_silence(LEAD_SILENCE, sample_rate),
        sync_tone,
        sync_gap,
        tone_zero,
        bit_gap,
        tone_one,
        bit_gap,
    ]

    for bit in coded_bits:
        segments.append(tone_one if bit == "1" else tone_zero)
        segments.append(bit_gap)

    segments.extend([
        sync_tone,
        generate_silence(TRAIL_SILENCE, sample_rate),
    ])

    signal = np.concatenate(segments)
    return signal, raw_bits


def main() -> None:
    print("=== Acoustic Air-Gap: Sender (Uzatuvchi) ===")
    print(
        f"Chastotalar: Start/Stop = {FREQ_SYNC} Hz | "
        f"0 = {FREQ_ZERO} Hz | 1 = {FREQ_ONE} Hz (Hamming 12,8 + CRC-8)"
    )
    print("Chiqish uchun bo'sh matn qoldiring yoki Ctrl+C bosing.\n")

    while True:
        try:
            text = input("Yuboriladigan matn (masalan, parol): ")
        except (EOFError, KeyboardInterrupt):
            print("\nDastur to'xtatildi.")
            break

        if not text:
            print("Dastur yakunlandi.")
            break

        signal, raw_bits = encode_message(text)
        duration_sec = len(signal) / SAMPLE_RATE

        print(f"Ikkilik kod ({len(raw_bits)} bit): {' '.join(raw_bits[i:i+8] for i in range(0, len(raw_bits), 8))}")
        print(f"Tovush orqali uzatilmoqda ({duration_sec:.2f} soniya)...")

        try:
            sd.play(signal, samplerate=SAMPLE_RATE, blocking=True)
            print("Uzatish muvaffaqiyatli yakunlandi!\n")
        except sd.PortAudioError as exc:
            print(f"Audio qurilma xatosi: {exc}", file=sys.stderr)
            break


if __name__ == "__main__":
    main()
