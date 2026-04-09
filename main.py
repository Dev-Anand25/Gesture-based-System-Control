import cv2
import numpy as np
import mediapipe as mp
import torch
import pygame
import sys

from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

# -------------------- ADD MIDAS PATH --------------------
sys.path.append("midas")

from model_loader import load_model

# -------------------- LOAD MIDAS --------------------
device = "cpu"   # change to "cuda" if GPU available

midas, transform, net_w, net_h = load_model(
    device=device,
    model_type = "dpt_swin2_tiny_256",
    model_path = "midas/weights/dpt_swin2_tiny_256.pt",
    optimize=False
)

midas.eval()

# -------------------- MEDIAPIPE --------------------
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.65
)

landmarker = HandLandmarker.create_from_options(options)

# -------------------- OPENGL --------------------
pygame.init()
display = (800, 600)
pygame.display.set_mode(display, DOUBLEBUF | OPENGL)

gluPerspective(45, display[0]/display[1], 0.1, 50.0)
glTranslatef(0.0, 0.0, -5)

cube_pos = [0, 0, -2]
grabbed = False
cube_rot = [0.0, 0.0, 0.0]

# Smoothed interaction state
smooth_pos = [0.0, 0.0, -2.0]
smooth_depth = 0.5
pinch_frames = 0

PINCH_ON_FRAMES = 3
PINCH_OFF_FRAMES = 2
PINCH_ON_DIST = 0.045
PINCH_OFF_DIST = 0.065

# -------------------- FUNCTIONS --------------------
def draw_cube(pos):
    vertices = [
        [1,1,-1], [1,-1,-1], [-1,-1,-1], [-1,1,-1],
        [1,1,1], [1,-1,1], [-1,-1,1], [-1,1,1]
    ]

    edges = [
        (0,1),(1,2),(2,3),(3,0),
        (4,5),(5,6),(6,7),(7,4),
        (0,4),(1,5),(2,6),(3,7)
    ]

    glPushMatrix()
    glTranslatef(pos[0], pos[1], pos[2])

    glBegin(GL_LINES)
    for edge in edges:
        for vertex in edge:
            glVertex3fv(vertices[vertex])
    glEnd()

    glPopMatrix()

def get_depth(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()

    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)

    return depth

def calc_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(cos_angle))


def landmark_distance_3d(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )


def update_grab_state(hand, is_grabbed, pinch_counter):
    """Use hysteresis + frame confirmation to reduce false pinch toggles."""
    thumb_tip = hand[4]
    index_tip = hand[8]
    pinch_dist = landmark_distance_3d(thumb_tip, index_tip)

    if is_grabbed:
        if pinch_dist > PINCH_OFF_DIST:
            pinch_counter += 1
            if pinch_counter >= PINCH_OFF_FRAMES:
                return False, 0, pinch_dist
        else:
            pinch_counter = 0
    else:
        if pinch_dist < PINCH_ON_DIST:
            pinch_counter += 1
            if pinch_counter >= PINCH_ON_FRAMES:
                return True, 0, pinch_dist
        else:
            pinch_counter = 0

    return is_grabbed, pinch_counter, pinch_dist

# -------------------- MAIN --------------------
cap = cv2.VideoCapture(0)
frame_id = 0

glEnable(GL_DEPTH_TEST)
glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_id += 1

    # Resize for performance
    frame_small = cv2.resize(frame, (320, 240))

    depth_map = get_depth(frame_small)
    depth_map = cv2.resize(depth_map, (frame.shape[1], frame.shape[0]))

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    result = landmarker.detect_for_video(mp_image, frame_id)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        h, w, _ = frame.shape

        index_tip = hand[8]
        middle_tip = hand[12]

        ix, iy = int(index_tip.x * w), int(index_tip.y * h)
        ix = max(0, min(w - 1, ix))
        iy = max(0, min(h - 1, iy))

        grabbed, pinch_frames, pinch_dist = update_grab_state(hand, grabbed, pinch_frames)

        # Depth
        z_midas = float(depth_map[iy, ix])
        z_hand = float(np.clip(-index_tip.z * 2.0, 0.0, 1.0))
        z = 0.7 * z_midas + 0.3 * z_hand
        smooth_depth += (z - smooth_depth) * 0.15

        # Smooth movement
        target_x = (ix - w/2) / 180
        target_y = -(iy - h/2) / 180
        target_z = -1.0 - smooth_depth * 3.5

        smooth_pos[0] += (target_x - smooth_pos[0]) * 0.2
        smooth_pos[1] += (target_y - smooth_pos[1]) * 0.2
        smooth_pos[2] += (target_z - smooth_pos[2]) * 0.2

        # Use index-to-middle vector for intuitive yaw/pitch rotation.
        dx = middle_tip.x - index_tip.x
        dy = middle_tip.y - index_tip.y
        target_rot_y = float(np.clip(dx * 220, -60, 60))
        target_rot_x = float(np.clip(-dy * 220, -60, 60))

        cube_rot[0] += (target_rot_x - cube_rot[0]) * 0.2
        cube_rot[1] += (target_rot_y - cube_rot[1]) * 0.2

        if grabbed:
            cube_pos = smooth_pos.copy()

        # Angle (finger bend)
        angle = calc_angle(
            [hand[5].x, hand[5].y],
            [hand[6].x, hand[6].y],
            [hand[8].x, hand[8].y]
        )

        cv2.putText(frame, f"Angle: {int(angle)}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f"Depth: {smooth_depth:.2f}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.putText(frame, f"Pinch3D: {pinch_dist:.3f}", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        cv2.putText(frame, f"Grab: {'ON' if grabbed else 'OFF'}", (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0) if grabbed else (0,0,255), 2)

        cv2.circle(frame, (ix, iy), 8, (0,255,0), -1)

    # ---------------- OPENGL ----------------
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    glPushMatrix()
    glRotatef(cube_rot[0], 1, 0, 0)
    glRotatef(cube_rot[1], 0, 1, 0)
    draw_cube(cube_pos)
    glPopMatrix()

    pygame.display.flip()
    pygame.time.wait(10)

    # Show camera
    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.quit()