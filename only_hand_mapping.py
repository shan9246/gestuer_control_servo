import cv2
import mediapipe as mp
import math
import numpy as np

# Mediapipe drawing and hand detection setup
mp_drawing = mp.solutions.drawing_utils
hand_mpDraw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Function to draw a dotted line
def drawline(img, pt1, pt2, color, thickness=1, style='dotted', gap=20):
    dist = ((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2) ** 0.5
    pts = []
    for i in np.arange(0, dist, gap):
        r = i / dist
        x = int((pt1[0] * (1 - r) + pt2[0] * r) + .5)
        y = int((pt1[1] * (1 - r) + pt2[1] * r) + .5)
        pts.append((x, y))
    if style == 'dotted':
        for p in pts:
            cv2.circle(img, p, thickness, color, -1)
    else:
        for i in range(1, len(pts), 2):
            cv2.line(img, pts[i-1], pts[i], color, thickness)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue

        image = cv2.flip(image, 1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Exit instruction
        exit_x, exit_y = 700, 100
        exit_w, exit_h = 400, 100
        cv2.rectangle(image, (exit_x, exit_y), (exit_x + exit_w, exit_y + exit_h), (255, 0, 255), cv2.FILLED)
        cv2.putText(image, "Join your index and middle fingers to exit", (exit_x + 30, exit_y + 65),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                lmList = []
                h, w, c = image.shape
                for id, lm in enumerate(hand_landmarks.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])
                    if id in [0, 4, 8, 12, 16, 20]:
                        cv2.circle(image, (cx, cy), 15, (0, 255, 0), cv2.FILLED)

                if len(lmList) > 8:
                    # Draw dotted line between thumb tip (4) and index tip (8)
                    drawline(image, (lmList[4][1], lmList[4][2]), (lmList[8][1], lmList[8][2]),
                             (0, 0, 255), thickness=1, style='dotted', gap=10)

                    # Calculate distance
                    distance = math.hypot(lmList[8][1] - lmList[4][1], lmList[8][2] - lmList[4][2])
                    angle = np.interp(distance, [10, 200], [0, 180])

                    cv2.putText(image, f"Dist: {int(distance)} Angle: {int(angle)}",
                                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=hand_mpDraw.DrawingSpec(color=(0, 255, 0)),
                    connection_drawing_spec=hand_mpDraw.DrawingSpec(color=(255, 0, 0)))

        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
