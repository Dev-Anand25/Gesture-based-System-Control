import cv2
import mediapipe as mp
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

pygame.init()
display = (800,600)
pygame.display.set_mode(display, DOUBLEBUF|OPENGL)

gluPerspective(45, (display[0]/display[1]), 0.1, 50.0)
glTranslatef(0.0,0.0, -5)

cap = cv2.VideoCapture(0)

def draw_point(x,y,z):
    glPointSize(8)
    glBegin(GL_POINTS)
    glVertex3f(x,y,z)
    glEnd()

while True:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            quit()

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            for lm in hand_landmarks.landmark:

                x = (lm.x - 0.5) * 2
                y = -(lm.y - 0.5) * 2
                z = lm.z

                draw_point(x,y,z)

    pygame.display.flip()
    pygame.time.wait(10)