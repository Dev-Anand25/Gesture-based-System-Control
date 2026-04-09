from OpenGL.GL import *

class Cube:

    def __init__(self):

        self.x = 0
        self.y = 0
        self.z = 0
        self.grabbed = False

    def draw(self):

        glPushMatrix()

        glTranslatef(self.x,self.y,self.z)

        glBegin(GL_QUADS)

        vertices = [
        (-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
        (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)
        ]

        faces = [
        (0,1,2,3),(4,5,6,7),(0,1,5,4),
        (2,3,7,6),(1,2,6,5),(0,3,7,4)
        ]

        for face in faces:
            for v in face:
                glVertex3fv(vertices[v])

        glEnd()

        glPopMatrix()
        