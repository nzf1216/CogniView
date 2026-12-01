
import serial
import cv2
import time
from datetime import datetime

PORT = "COM5"
BAUD_RATE = 115200


def start_camera():

    print("\n" + "=" * 50)
    print("COGNIVIEW DEMONSTRATION INITIATED")
    print("=" * 50)
    print("Time:", datetime.now().strftime("%H:%M:%S"))
    print("ESP32 Status: Connected")
    print("START Button: Pressed")
    print("Distance: 50 cm (Simulated)")
    print("Position: Ready (Demo)")
    print("Activating webcam...")

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("ERROR: Unable to access webcam.")
        camera.release()
        return

    print("Webcam activated successfully.")
    print("Press Q to end the camera session.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to capture frame.")
                break

            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame,
                "COGNIVIEW",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Ocular Acquisition - Demo",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Hardware: Connected",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Distance: 50 cm (Simulated)",
                (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Press Q to exit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("CogniView Live Acquisition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("Camera session completed.")
    print("Waiting for next START button...\n")


def main():

    try:

        with serial.Serial(PORT, BAUD_RATE, timeout=1) as esp32:

            time.sleep(2)

            print("=" * 50)
            print("COGNIVIEW INTEGRATED HARDWARE SYSTEM")
            print("=" * 50)
            print(f"ESP32 connected on {PORT}")
            print("System Status: READY")
            print("Press physical START button...\n")

            while True:

                message = esp32.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if message:

                    print(f"[ESP32] {message}")

                    if message == "START_SCREENING":

                        start_camera()

                        # Discard button events received
                        # during the active camera session.
                        esp32.reset_input_buffer()

    except serial.SerialException as error:
        print("Serial connection error:", error)

    except KeyboardInterrupt:
        print("\nCogniView hardware system stopped.")


if __name__ == "__main__":
    main()
