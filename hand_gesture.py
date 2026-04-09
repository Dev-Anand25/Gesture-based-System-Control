import math

def distance(a,b):

    return math.sqrt(
        (a.x-b.x)**2 +
        (a.y-b.y)**2 +
        (a.z-b.z)**2
    )

def is_pinch(landmarks):

    thumb = landmarks[4]
    index = landmarks[8]

    if distance(thumb,index) < 0.05:
        return True

    return False