import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
import subprocess

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# SETTINGS
frame_margin = 80
smooth = 4

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

screen_w, screen_h = pyautogui.size()

# Load model
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.4,
    min_tracking_confidence=0.4
)

detector = vision.HandLandmarker.create_from_options(options)

# Camera
cap = cv2.VideoCapture(0)
cap.set(3,640)
cap.set(4,480)
cap.set(cv2.CAP_PROP_BUFFERSIZE,1)

prev_x, prev_y = 0,0
last_click = 0
dragging = False
prev_index_angle = None
last_volume_step = 0.0
current_volume = 50

gesture_buffer = []

VOLUME_COOLDOWN = 0.12
VOLUME_ANGLE_STEP = 10.0
VOLUME_MIN_ANGLE = 30.0
VOLUME_MAX_ANGLE = 130.0

# FUNCTIONS



def get_finger_state(pts, hand_label):

    fingers = []

    # Thumb detection depends on hand side
    if hand_label == "Right":
        fingers.append(1 if pts[4][0] < pts[3][0] else 0)
    else:
        fingers.append(1 if pts[4][0] > pts[3][0] else 0)

    tips = [8,12,16,20]

    for tip in tips:
        fingers.append(1 if pts[tip][1] < pts[tip-2][1] else 0)

    return fingers


def classify_gesture(fingers):

    if fingers == [0,1,0,0,0]:
        return "MOVE"

    elif fingers == [1,1,0,0,0]:
        return "CLICK"

    elif fingers == [0,1,1,0,0]:
        return "SCROLL"

    elif fingers == [0,1,1,1,0]:
        return "DRAG"

    elif fingers == [0,1,0,0,1]:
        return "VOLUME"

    elif fingers == [0,0,0,0,0]:
        return "PAUSE"

    elif fingers == [1,1,1,1,1]:
        return "RESET"

    return "NONE"


def get_index_rotation_angle(pts):

    mcp_x, mcp_y = pts[5]
    tip_x, tip_y = pts[8]

    dx = tip_x - mcp_x
    dy = tip_y - mcp_y

    return math.degrees(math.atan2(-dy, dx))


def angle_delta_deg(current, previous):

    return (current - previous + 180.0) % 360.0 - 180.0


def normalize_angle_360(angle):

    return (angle + 360.0) % 360.0


def angle_to_volume_percent(angle):

    angle = normalize_angle_360(angle)
    clamped = float(np.clip(angle, VOLUME_MIN_ANGLE, VOLUME_MAX_ANGLE))
    # 130 deg -> 0%, 30 deg -> 100%
    return int(round((VOLUME_MAX_ANGLE - clamped) / (VOLUME_MAX_ANGLE - VOLUME_MIN_ANGLE) * 100.0))


def set_system_volume(percent):

    percent = int(np.clip(percent, 0, 100))

    commands = [
        ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"],
        ["amixer", "set", "Master", f"{percent}%"],
    ]

    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                return True
        except FileNotFoundError:
            continue

    return False


def draw_volume_arc(frame, center, radius, volume_percent):

    start_angle = int(VOLUME_MIN_ANGLE)
    end_angle = int(VOLUME_MAX_ANGLE)

    cv2.ellipse(
        frame,
        center,
        (radius, radius),
        0,
        start_angle,
        end_angle,
        (180, 180, 180),
        3,
    )

    arc_points = cv2.ellipse2Poly(center, (radius, radius), 0, start_angle, end_angle, 1)
    if len(arc_points) == 0:
        return

    t = float(np.clip(volume_percent, 0, 100)) / 100.0
    point_index = int(round((1.0 - t) * (len(arc_points) - 1)))
    marker_x, marker_y = arc_points[point_index]

    cv2.circle(frame, (marker_x, marker_y), 8, (0, 255, 255), -1)
    cv2.putText(frame, f"VOL {volume_percent}%", (center[0] - 55, center[1] + radius + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

# MAIN LOOP

while True:

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    h,w,_ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(time.time()*1000)

    result = detector.detect_for_video(mp_image, timestamp)

    

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]

        pts = []

        for lm in landmarks:
            pts.append((int(lm.x*w), int(lm.y*h)))

        index_tip = pts[8]

        # Draw control frame
        cv2.rectangle(frame,
                      (frame_margin,frame_margin),
                      (w-frame_margin,h-frame_margin),
                      (255,0,255),2)

        # Clamp finger
        clamped_x = max(frame_margin, min(index_tip[0], w-frame_margin))
        clamped_y = max(frame_margin, min(index_tip[1], h-frame_margin))

        # Map to screen
        x = np.interp(clamped_x,(frame_margin,w-frame_margin),(0,screen_w))
        y = np.interp(clamped_y,(frame_margin,h-frame_margin),(0,screen_h))

        curr_x = prev_x + (x-prev_x)/smooth
        curr_y = prev_y + (y-prev_y)/smooth

        

        hand_label = result.handedness[0][0].category_name

        # Finger states with hand side consideration
        fingers = get_finger_state(pts, hand_label)

        gesture = classify_gesture(fingers)

        # Gesture buffer for stability
        gesture_buffer.append(gesture)

        if len(gesture_buffer) > 5:
            gesture_buffer.pop(0)

        gesture = max(set(gesture_buffer), key=gesture_buffer.count)

        # ACTIONS

        if gesture == "MOVE":
            pyautogui.moveTo(curr_x,curr_y)
            prev_index_angle = None

        elif gesture == "CLICK" and time.time()-last_click > 0.5:
            pyautogui.click()
            last_click = time.time()
            prev_index_angle = None

        elif gesture == "SCROLL":
            scroll_amount = int((prev_y - curr_y) / 2)
            pyautogui.scroll(scroll_amount)
            prev_index_angle = None

        elif gesture == "DRAG":

            if not dragging:
                pyautogui.mouseDown()
                dragging = True

            pyautogui.moveTo(curr_x,curr_y)

            prev_index_angle = None

        elif gesture == "VOLUME":

            curr_angle = get_index_rotation_angle(pts)
            mapped_volume = angle_to_volume_percent(curr_angle)

            if time.time() - last_volume_step >= VOLUME_COOLDOWN:
                if set_system_volume(mapped_volume):
                    current_volume = mapped_volume
                    last_volume_step = time.time()

            prev_index_angle = curr_angle

        else:

            if dragging:
                pyautogui.mouseUp()
                dragging = False

            prev_index_angle = None

        prev_x,prev_y = curr_x,curr_y
        
        # Draw landmarks
        for p in pts:
            cv2.circle(frame,p,4,(0,255,0),-1)

        cv2.putText(frame,gesture,(50,60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,255,0),2)

        if gesture == "VOLUME" and prev_index_angle is not None:
            # cv2.putText(frame, f"Index Rot: {int(prev_index_angle)}", (50, 100),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Mapped Vol: {current_volume}%", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # arc_center = (w - 140, 180)
            # arc_radius = 80
            # draw_volume_arc(frame, arc_center, arc_radius, current_volume)

    cv2.imshow("Gesture Mouse",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()