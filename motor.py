import cv2
import mediapipe as mp
import math
import pyfirmata
import numpy as np
import time

# Inform pyfirmata which port to use
my_port = '/dev/ttyACM1'
board = pyfirmata.Arduino(my_port)
iter8 = pyfirmata.util.Iterator(board)
iter8.start()

# Pin number of our ESC (same way we controlled servo)
esc_pin = board.get_pin('d:9:s')

# Mediapipe drawing and hand detection setup
mp_drawing = mp.solutions.drawing_utils
hand_mpDraw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Initialize current throttle
current_throttle = 0  # Global variable

# Function to send throttle signal to ESC
def move_motor(target_throttle):
    global current_throttle
    # Ramp speed (the bigger, the faster)
    ramp_speed = 1.5  # percent per update

    if abs(target_throttle - current_throttle) < ramp_speed:
        current_throttle = target_throttle
    elif target_throttle > current_throttle:
        current_throttle += ramp_speed
    else:
        current_throttle -= ramp_speed

    current_throttle = np.clip(current_throttle, 0, 100)

    angle = np.interp(current_throttle, [0, 100], [0, 180])
    esc_pin.write(angle)

# Function to arm the ESC
def arm_esc():
    print("[INFO] Arming ESC... Sending minimum throttle.")
    esc_pin.write(0)
    time.sleep(3)
    print("[INFO] ESC armed! Ready to control motor.")

# Function to draw a dotted line
def drawline(img, pt1, pt2, color, thickness=1, style='dotted', gap=20):
    dist = ((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2) ** 0.5
    pts = []
    for i in np.arange(0, dist, gap):
        r = i / dist
        x = int((pt1[0] * (1 - r) + pt2[0] * r) + 0.5)
        y = int((pt1[1] * (1 - r) + pt2[1] * r) + 0.5)
        p = (x, y)
        pts.append(p)
    if style == 'dotted':
        for p in pts:
            cv2.circle(img, p, thickness, color, -1)
    else:
        s = pts[0]
        e = pts[0]
        i = 0
        for p in pts:
            s = e
            e = p
            if i % 2 == 1:
                cv2.line(img, s, e, color, thickness)
            i += 1

cap = cv2.VideoCapture(0)

# ==== ARM ESC BEFORE START ====
arm_esc()

target_throttle = 0  # desired throttle based on hand gesture

with mp_hands.Hands(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        success, image = cap.read()
        image = cv2.flip(image, 1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                lmList = []
                for id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = image.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])

                if len(lmList) >= 21:
                    # draw tips
                    tips = [4, 8]
                    for tip_id in tips:
                        cv2.circle(image, (lmList[tip_id][1], lmList[tip_id][2]), 15, (0, 255, 0), cv2.FILLED)

                    drawline(image, (lmList[4][1], lmList[4][2]), (lmList[8][1], lmList[8][2]),
                             (0, 0, 255), thickness=1, style='dotted', gap=10)

                    # measure distance between thumb tip (id=4) and index tip (id=8)
                    distance = math.hypot(lmList[8][1] - lmList[4][1], lmList[8][2] - lmList[4][2])

                    # Map distance to throttle %
                    target_throttle = np.interp(distance, [30, 200], [0, 100])
                    target_throttle = np.clip(target_throttle, 0, 100)

                    print(f"Distance: {distance:.2f}, Target Throttle: {target_throttle:.2f}%, Current Throttle: {current_throttle:.2f}%")

                    # Optional: Show target throttle % on screen
                    cv2.putText(image, f"Throttle: {int(current_throttle)}%", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=hand_mpDraw.DrawingSpec(color=(0, 255, 0)),
                    connection_drawing_spec=hand_mpDraw.DrawingSpec(color=(255, 0, 0)))

        # Call move_motor OUTSIDE of hand detection
        move_motor(target_throttle)

        cv2.imshow('Gesture Controlled BLDC Motor (Smooth)', image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
