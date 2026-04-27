import cv2
import mediapipe as mp
import numpy as np
from pynput.mouse import Controller, Button
import time
import wx

# -----------------------------
# 1. INITIAL SETUP
# -----------------------------
mouse = Controller()
cap = cv2.VideoCapture(0)

cam_w, cam_h = 640, 480
cap.set(3, cam_w)
cap.set(4, cam_h)

# Screen resolution
app = wx.App(False)
screen_w, screen_h = wx.GetDisplaySize()

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# -----------------------------
# 2. PARAMETERS (TUNED)
# -----------------------------
ROI_MARGIN = 100              # comfortable hand movement zone
PINCH_THRESHOLD = 40
PINCH_HOLD_TIME = 0.35

SCROLL_PINCH_THRESHOLD = 35
SCROLL_ACTIVATION_TIME = 0.25

left_clicked = False
right_clicked = False


# Cursor smoothing
prev_x, prev_y = mouse.position

# Click timers
pinch_start_left = None
pinch_start_right = None

# Scroll state
scroll_mode = False
scroll_start_time = None
scroll_anchor_y = None

# -----------------------------
# 3. HELPER FUNCTION
# -----------------------------
def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# -----------------------------
# 4. MAIN LOOP
# -----------------------------
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            h, w, _ = img.shape
            lm = {}

            for i, pt in enumerate(hand_landmarks.landmark):
                lm[i] = (int(pt.x * w), int(pt.y * h))

            thumb = lm[4]
            index = lm[8]
            middle = lm[12]

            # -----------------------------
            # SCROLL MODE (Index + Middle)
            # -----------------------------
            scroll_dist = distance(index, middle)

            if scroll_dist < SCROLL_PINCH_THRESHOLD:
                if not scroll_mode:
                    if scroll_start_time is None:
                        scroll_start_time = time.time()
                    elif time.time() - scroll_start_time > SCROLL_ACTIVATION_TIME:
                        scroll_mode = True
                        scroll_anchor_y = index[1]
                else:
                    dy = index[1] - scroll_anchor_y
                    scroll_amount = int(dy / 10)  # velocity-based

                    if scroll_amount != 0:
                        mouse.scroll(0, -scroll_amount)
                        scroll_anchor_y = index[1]
            else:
                scroll_mode = False
                scroll_start_time = None
                scroll_anchor_y = None

            # -----------------------------
            # CURSOR MOVEMENT (Disabled in scroll mode)
            # -----------------------------
            if not scroll_mode:
                screen_x = np.interp(
                    index[0],
                    (ROI_MARGIN, cam_w - ROI_MARGIN),
                    (0, screen_w)
                )
                screen_y = np.interp(
                    index[1],
                    (ROI_MARGIN, cam_h - ROI_MARGIN),
                    (0, screen_h)
                )

                screen_x = np.clip(screen_x, 0, screen_w)
                screen_y = np.clip(screen_y, 0, screen_h)

                speed = np.hypot(screen_x - prev_x, screen_y - prev_y)
                smooth = max(4, min(8, 15 / (speed + 1)))

                curr_x = prev_x + (screen_x - prev_x) / smooth
                curr_y = prev_y + (screen_y - prev_y) / smooth

                mouse.position = (curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

            # -----------------------------
            # LEFT CLICK (Index + Thumb)
            # -----------------------------
            left_dist = distance(index, thumb)

            if left_dist < PINCH_THRESHOLD:
                if pinch_start_left is None:
                    pinch_start_left = time.time()
                    left_clicked = False

                elif (time.time() - pinch_start_left > PINCH_HOLD_TIME) and not left_clicked:
                    mouse.click(Button.left)
                    left_clicked = True   # 🔒 lock click
            else:
                pinch_start_left = None
                left_clicked = False     # 🔓 reset when fingers separate

            # -----------------------------
            # RIGHT CLICK (Middle + Thumb)
            # -----------------------------
            right_dist = distance(middle, thumb)

            if right_dist < PINCH_THRESHOLD:
                if pinch_start_right is None:
                        pinch_start_right = time.time()
                        right_clicked = False

                elif (time.time() - pinch_start_right > PINCH_HOLD_TIME) and not right_clicked:
                    mouse.click(Button.right)
                    right_clicked = True
            else:
                pinch_start_right = None
                right_clicked = False


            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Virtual Mouse - MediaPipe (Final)", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# -----------------------------
# 5. CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()
