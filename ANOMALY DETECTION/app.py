"""
app.py - Hardware Raw String Parser + Decision Tree Predict
Hardware format: E858H008S000T36P000E000H000S000T38P000_
Parses each E,H,S,T,P reading and predicts Normal / Abnormal
"""

import pickle
import os
import sys
import time
import re

# ─────────────────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────────────────
MODEL_PATH   = "dt_model.pkl"
FEATURE_COLS = ['E', 'H', 'S', 'P', 'T']

SERIAL_PORT  = "COM10"       # Windows: "COM3" | Linux: "/dev/ttyUSB0"
BAUD_RATE    = 9600
READ_INTERVAL = 0.5         # seconds between serial reads

# DEMO_MODE = False  → hardware இல்லாம simulate பண்ணும்
# DEMO_MODE = False → actual serial port படிக்கும்
DEMO_MODE = True
# ─────────────────────────────────────────────────────


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] '{MODEL_PATH}' not found!")
        print("  -> முதல்ல run பண்ணுங்க: python train.py\n")
        sys.exit(1)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print(f"[OK] Model loaded: {MODEL_PATH}")
    return model


def open_serial():
    try:
        import serial
    except ImportError:
        print("\n[ERROR] pyserial not installed!")
        print("  -> Run: pip install pyserial\n")
        sys.exit(1)
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=3)
        time.sleep(2)  # Arduino reset settle time
        print(f"[OK] Serial port open: {SERIAL_PORT} @ {BAUD_RATE} baud\n")
        return ser
    except Exception as e:
        print(f"\n[ERROR] Cannot open serial port: {e}")
        print(f"  -> Check SERIAL_PORT = '{SERIAL_PORT}'")
        print(f"  -> Windows: Device Manager -> Ports")
        print(f"  -> Linux  : ls /dev/tty*\n")
        sys.exit(1)


def parse_hardware_line(raw_line):
    """
    Hardware format: E858H008S000T36P000E000H000S000T38P000_
    Pattern: E<val>H<val>S<val>T<val>P<val>  (repeating)
    Returns: list of dicts [{E,H,S,P,T}, ...]
    """
    raw_line = raw_line.strip()
    if not raw_line:
        return []

    # Match every E...H...S...T...P... group
    pattern = r'E(\d+)H(\d+)S(\d+)T(\d+)P(\d+)'
    matches = re.findall(pattern, raw_line)

    readings = []
    for m in matches:
        e, h, s, t, p = [float(x) for x in m]
        readings.append({'E': e, 'H': h, 'S': s, 'P': p, 'T': t})
    return readings


def predict(model, data):
    features = [[data['E'], data['H'], data['S'], data['P'], data['T']]]
    pred  = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    return int(pred), proba


def display(reading_num, data, pred, proba, n_count, ab_count):
    is_ab = pred == 1

    RED   = "\033[91m"
    GREEN = "\033[92m"
    BOLD  = "\033[1m"
    RESET = "\033[0m"

    color  = RED   if is_ab else GREEN
    border = "!" * 54 if is_ab else "-" * 54
    status = "ABNORMAL" if is_ab else "NORMAL"
    icon   = "WARNING"  if is_ab else "OK"

    bar_fill = int(proba[1] * 20)
    bar = "#" * bar_fill + "." * (20 - bar_fill)

    print(color + BOLD + border + RESET)
    print(color + BOLD + f"  #{reading_num:04d}  [{icon}]  STATUS: {status}" + RESET)
    print(color + border + RESET)
    print(f"  Raw Hardware Data:")
    print(f"    E (Energy)      : {data['E']:>8.1f}")
    print(f"    H (Humidity)    : {data['H']:>8.1f}")
    print(f"    S (Speed)       : {data['S']:>8.1f}")
    print(f"    P (Pressure)    : {data['P']:>8.1f}  <- key feature")
    print(f"    T (Temperature) : {data['T']:>8.1f}")
    print(f"\n  Confidence  Normal:{proba[0]*100:5.1f}%  |  Abnormal:{proba[1]*100:5.1f}%  [{bar}]")
    print(color + border + RESET)

    total = n_count + ab_count
    pct   = ab_count / total * 100 if total > 0 else 0
    print(f"  Total -> Normal:{n_count}  Abnormal:{ab_count}  Rate:{pct:.1f}%\n")


def demo_raw_line():
    """Demo: simulate hardware raw string like E858H008S000T36P000"""
    import random
    parts = ""
    count = random.randint(1, 3)  # hardware sends 1-3 readings per line
    for _ in range(count):
        if random.random() > 0.4:
            # Normal (P <= 250)
            e = random.randint(100, 500)
            h = random.randint(8, 80)
            s = random.randint(0, 93)
            t = random.randint(35, 47)
            p = random.randint(200, 250)
        else:
            # Abnormal (P >= 251)
            e = random.randint(500, 1076)
            h = random.randint(80, 268)
            s = random.randint(94, 382)
            t = random.randint(48, 240)
            p = random.randint(251, 443)
        parts += f"E{e:03d}H{h:03d}S{s:03d}T{t:02d}P{p:03d}"
    parts += "_"
    return parts


def print_header():
    mode = "DEMO MODE" if DEMO_MODE else f"HARDWARE -> {SERIAL_PORT}"
    print("\n" + "=" * 54)
    print("   HARDWARE ANOMALY DETECTION  |  Decision Tree ML")
    print("=" * 54)
    print(f"  Mode     : {mode}")
    print(f"  Format   : E<val>H<val>S<val>T<val>P<val>")
    print(f"  Example  : E858H008S000T36P000_")
    print(f"  Classes  : 0 = NORMAL  |  1 = ABNORMAL")
    print("=" * 54)
    print("  Ctrl+C to stop\n")


def main():
    model = load_model()
    print_header()

    ser = None
    if not DEMO_MODE:
        ser = open_serial()

    n_count  = 0
    ab_count = 0
    reading  = 0

    try:
        while True:
            # ── Get raw line from hardware or demo ────────
            if DEMO_MODE:
                raw_line = demo_raw_line()
                print(f"  [RAW] {raw_line}")
            else:
                raw_bytes = ser.readline()
                raw_line  = raw_bytes.decode('utf-8', errors='ignore').strip()
                if raw_line:
                    print(f"  [RAW] {raw_line}")

            # ── Parse: one line may have multiple readings ─
            readings = parse_hardware_line(raw_line)

            if not readings:
                print(f"  [SKIP] No valid E/H/S/T/P data found in: '{raw_line}'")
                time.sleep(READ_INTERVAL)
                continue

            # ── Predict each reading in the line ──────────
            for data in readings:
                reading += 1
                pred, proba = predict(model, data)

                if pred == 1:
                    ab_count += 1
                else:
                    n_count += 1

                display(reading, data, pred, proba, n_count, ab_count)

            time.sleep(READ_INTERVAL)

    except KeyboardInterrupt:
        if ser:
            ser.close()
        print("\n" + "=" * 54)
        print("  MONITORING STOPPED")
        print(f"  Total Readings : {reading}")
        print(f"  Normal         : {n_count}")
        print(f"  Abnormal       : {ab_count}")
        if reading > 0:
            print(f"  Abnormal Rate  : {ab_count/reading*100:.1f}%")
        print("=" * 54 + "\n")


if __name__ == "__main__":
    main()
