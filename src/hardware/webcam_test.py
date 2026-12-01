
import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Unable to access webcam.")
    camera.release()
    raise SystemExit(1)

print("CogniView webcam activated.")
print("Press Q to close the camera.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Unable to capture frame.")
            break

        cv2.putText(
            frame,
            "COGNIVIEW - OCULAR ACQUISITION",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Camera Status: Active",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.imshow("CogniView Live Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Webcam closed successfully.")
