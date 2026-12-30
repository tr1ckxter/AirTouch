import cv2

camera = None

for index in range(6):
    print(f"Testing camera {index}...")

    cap = cv2.VideoCapture(index)

    if cap.isOpened():
        success, frame = cap.read()

        if success:
            print(f"Camera found at index {index}")
            camera = cap
            break

    cap.release()

if camera is None:
    print("No working camera found.")
    exit()

while True:
    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    cv2.imshow("AirTouch - Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()