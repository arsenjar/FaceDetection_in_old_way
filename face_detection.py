import cv2
import numpy as np
img = cv2.imread("CROWDIDSNEY.jpg")
want_img = cv2.imread("detect.png")
img =cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
want_img =cv2.resize(want_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
i_gray = cv2.blur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5,5))
wanted_gray =cv2.blur(cv2.cvtColor(want_img, cv2.COLOR_BGR2GRAY), (5,5))
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
faces = face_cascade.detectMultiScale(
    i_gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(55, 55)
)
if len(faces) == 0:
    cv2.imshow("Image", img)
    cv2.imshow("Wanted", want_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    exit()
wanted_h, wanted_w = wanted_gray.shape
best_score = -3.0
best_box = None
for (x, y, w, h) in faces:
    cropped = img[y:y+h, x:x+w]
    cropped_gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    cropped_gray = cv2.resize(cropped_gray, (wanted_w, wanted_h))
    result = cv2.matchTemplate(cropped_gray, wanted_gray, cv2.TM_CCOEFF_NORMED)
    score = result[0][0]
    if score > best_score:
        best_score = score
        best_box = (x, y, w, h)
print("Score: ", best_score)
for (x, y, w, h) in faces:
    if best_box is not None and (x, y, w, h) == best_box:
        color = (0, 0, 255)
    else:
        color = (0, 255, 0)
cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
cv2.imshow("Image", img)
cv2.imshow("Wanted", want_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
