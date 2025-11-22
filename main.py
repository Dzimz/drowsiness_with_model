import cv2
import pyglet.media
from cvzone.FaceMeshModule import FaceMeshDetector
import csv
from datetime import datetime

# -------- Camera setup --------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = FaceMeshDetector(maxFaces=1)

breakcount_s, breakcount_y = 0, 0
counter_s, counter_y = 0, 0
state_s, state_y = False, False

frame_count = 0  # for logging "Normal" samples

sound = pyglet.media.load("alarm.wav", streaming=False)


def alert():
    # Uses global img
    cv2.rectangle(img, (700, 20), (1250, 80), (0, 0, 255), cv2.FILLED)
    cv2.putText(img, "DROWSINESS ALERT!!!", (710, 60),
                cv2.FONT_HERSHEY_PLAIN, 3, (255, 255, 255), 2)


def recordData(condition, eyeLeft_ratio, eyeRight_ratio, mouth_ratio):
    """
    Append one row to database.csv:
    datetime, eyeLeft_ratio, eyeRight_ratio, mouth_ratio, condition
    """
    with open("database.csv", "a", newline="") as file:
        now = datetime.now()
        dtString = now.strftime("%d-%m-%Y %H:%M:%S")
        row = (dtString, eyeLeft_ratio, eyeRight_ratio, mouth_ratio, condition)
        writer = csv.writer(file)
        writer.writerow(row)


while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    frame_count += 1

    img, faces = detector.findFaceMesh(img, draw=True)

    if faces:
        face = faces[0]
        eyeLeft = [159, 23, 130, 243]   # up, down, left, right
        eyeRight = [386, 253, 463, 359]  # up, down, left, right
        mouth = [11, 16, 57, 287]      # up, down, left, right
        faceId = [159, 23, 130, 243, 386, 253, 463, 359, 11, 16, 57, 287]

        # --- calculate eye left distance ratio ---
        eyeLeft_ver, _ = detector.findDistance(face[eyeLeft[0]], face[eyeLeft[1]])
        eyeLeft_hor, _ = detector.findDistance(face[eyeLeft[2]], face[eyeLeft[3]])
        eyeLeft_ratio = int((eyeLeft_ver / eyeLeft_hor) * 100)

        # --- calculate eye right distance ratio ---
        eyeRight_ver, _ = detector.findDistance(face[eyeRight[0]], face[eyeRight[1]])
        eyeRight_hor, _ = detector.findDistance(face[eyeRight[2]], face[eyeRight[3]])
        eyeRight_ratio = int((eyeRight_ver / eyeRight_hor) * 100)

        # --- calculate mouth distance ratio ---
        mouth_ver, _ = detector.findDistance(face[mouth[0]], face[mouth[1]])
        mouth_hor, _ = detector.findDistance(face[mouth[2]], face[mouth[3]])
        mouth_ratio = int((mouth_ver / mouth_hor) * 100)

        # --- display text on image ---
        cv2.rectangle(img, (30, 20), (400, 150), (0, 255, 255), cv2.FILLED)
        cv2.putText(img, f'Eye Left Ratio: {eyeLeft_ratio}', (50, 60),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        cv2.putText(img, f'Eye Right Ratio: {eyeRight_ratio}', (50, 100),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        cv2.putText(img, f'Mouth Ratio: {mouth_ratio}', (50, 140),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        cv2.rectangle(img, (30, 200), (350, 300), (255, 0, 0), cv2.FILLED)
        cv2.putText(img, f'Sleep Count: {counter_s}', (40, 240),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)
        cv2.putText(img, f'Yawn Count: {counter_y}', (40, 280),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

        # -------- DROWSINESS DETECTION (RULE-BASED) --------
        # -------------------- Eye (Sleep) -------------------
        if eyeLeft_ratio <= 30 and eyeRight_ratio <= 30:
            breakcount_s += 1
            if breakcount_s >= 30:
                alert()
                if not state_s:
                    counter_s += 1
                    
                    recordData("Sleep", eyeLeft_ratio, eyeRight_ratio, mouth_ratio)
                    state_s = True
        else:
            breakcount_s = 0
            if state_s:
                state_s = False

        # -------------------- Mouth (Yawn) ------------------
        if mouth_ratio > 60:
            breakcount_y += 1
            if breakcount_y >= 30:
                alert()
                if not state_y:
                    counter_y += 1
                    
                    recordData("Yawn", eyeLeft_ratio, eyeRight_ratio, mouth_ratio)
                    state_y = True
        else:
            breakcount_y = 0
            if state_y:
                state_y = False

        # -------- Log NORMAL samples occasionally --------
        if not state_s and not state_y and frame_count % 60 == 0:
            recordData("Normal", eyeLeft_ratio, eyeRight_ratio, mouth_ratio)

        # Draw landmarks
        for id in faceId:
            cv2.circle(img, face[id], 5, (0, 0, 255), cv2.FILLED)

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == 27:  # press ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
