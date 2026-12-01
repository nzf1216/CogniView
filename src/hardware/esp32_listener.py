
import serial
import time
from datetime import datetime

PORT = "COM5"
BAUD_RATE = 115200


def start_screening():
    print("\n" + "=" * 50)
    print("COGNIVIEW DEMONSTRATION INITIATED")
    print("=" * 50)
    print("Time:", datetime.now().strftime("%H:%M:%S"))
    print("ESP32 Status: Connected")
    print("START Button: Pressed")
    print("Distance: 50 cm (Simulated)")
    print("Position: Ready (Demo)")
    print("Hardware Trigger: Successful")
    print("=" * 50)
    print("Waiting for next START button press...\n")


def main():
    try:
        with serial.Serial(PORT, BAUD_RATE, timeout=1) as esp32:

            time.sleep(2)

            print("=" * 50)
            print("COGNIVIEW HARDWARE INTERFACE")
            print("=" * 50)
            print(f"Connected to ESP32 on {PORT}")
            print("Waiting for START button...\n")

            while True:
                message = esp32.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if message:
                    print(f"[ESP32] {message}")

                    if message == "START_SCREENING":
                        start_screening()

    except serial.SerialException as error:
        print("Serial connection error:", error)

    except KeyboardInterrupt:
        print("\nCogniView hardware interface stopped.")


if __name__ == "__main__":
    main()
