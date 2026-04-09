from OpenGL.GL import *

connections = [
(0,1),(1,2),(2,3),(3,4),
(0,5),(5,6),(6,7),(7,8),
(5,9),(9,10),(10,11),(11,12),
(9,13),(13,14),(14,15),(15,16),
(13,17),(17,18),(18,19),(19,20),
(0,17)
]

def draw_hand(landmarks):

    glBegin(GL_LINES)

    for c in connections:
        for point in c:
            lm = landmarks[point]

            x = (lm.x - 0.5) * 10
            y = -(lm.y - 0.5) * 10
            z = -lm.z * 5

            glVertex3f(x,y,z)

    glEnd()