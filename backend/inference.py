from pyfirmata import Arduino
import time
import cv2

board = Arduino('/dev/ttyACM0')  # change COM3 to your port

#while True:
def jarvis_on():
    board.digital[12].write(1)
def jarvis_off():
    board.digital[12].write(0)
    time.sleep(2)

  #  board.digital[12].write(0) # LED ON
    #time.sleep(0.1)
    #board.digital[12].write(0)  # LED OFF
    #time.sleep(0.1)
    #print('sahil')

# Load cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)
cap = cv2.VideoCapture(0)

blink_count = 0
eyes_detected_last = True

while True:
    ret, frame = cap.read()
    jarvis_on()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    eyes_detected = False

    for (x, y, w, h) in faces:
        face_gray = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(face_gray, 1.1, 5)

        if len(eyes) >= 1:
            eyes_detected = True

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(face_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

    # Blink detection logic
    if eyes_detected_last and not eyes_detected:
        blink_count += 1
        jarvis_off()

    eyes_detected_last = eyes_detected

    cv2.putText(frame, f"Blinks: {blink_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2)

    cv2.imshow("Blink Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()


