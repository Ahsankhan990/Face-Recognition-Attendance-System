import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

import os
import sys

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = ""
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'

if 'SPY_PYTHONPATH' in os.environ:
    import matplotlib
    matplotlib.use('Agg')

import cv2
import face_recognition
import numpy as np
from datetime import datetime
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
import time
import winsound

cv2.ocl.setUseOpenCL(False)


class FaceRecognitionAttendanceSystem:
    def __init__(self):
        self.students_dir = "students"
        self.excel_file = "attendance.xlsx"
        self.known_encodings = []
        self.known_names = []
        self.last_seen = {}
        self.cooldown = 300
        self.mode = None

        if not os.path.exists(self.students_dir):
            os.makedirs(self.students_dir)

        self.load_students()
        self.setup_excel()

    def load_students(self):
        print("\nLoading student database...")

        for student_folder in os.listdir(self.students_dir):
            folder_path = os.path.join(self.students_dir, student_folder)

            if not os.path.isdir(folder_path):
                continue

            student_encodings = []

            for img_file in os.listdir(folder_path):
                if not img_file.endswith(('.jpg', '.jpeg', '.png')):
                    continue

                try:
                    img_path = os.path.join(folder_path, img_file)
                    image = face_recognition.load_image_file(img_path)
                    encodings = face_recognition.face_encodings(image)

                    if encodings:
                        student_encodings.append(encodings[0])

                except:
                    pass

            if student_encodings:
                self.known_encodings.extend(student_encodings)
                self.known_names.extend([student_folder] * len(student_encodings))

                print(f"✓ {student_folder}: {len(student_encodings)} photos")

        unique = len(set(self.known_names))

        print(f"\n✓ Total: {unique} students, {len(self.known_encodings)} face samples\n")

    def setup_excel(self):
        if not os.path.exists(self.excel_file):
            wb = Workbook()
            ws = wb.active
            ws.title = "Attendance"

            headers = ["Name", "Date", "Time", "Day"]
            ws.append(headers)

            fill = PatternFill(
                start_color="4472C4",
                end_color="4472C4",
                fill_type="solid"
            )

            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = fill

            ws.column_dimensions['A'].width = 25
            ws.column_dimensions['B'].width = 15
            ws.column_dimensions['C'].width = 12
            ws.column_dimensions['D'].width = 12

            wb.save(self.excel_file)

    def save_attendance(self, name):
        try:
            wb = load_workbook(self.excel_file)
            ws = wb.active

            now = datetime.now()

            ws.append([
                name,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S"),
                now.strftime("%A")
            ])

            wb.save(self.excel_file)

            winsound.Beep(1000, 200)

            print(f"SAVED: {name} at {now.strftime('%H:%M:%S')}")

        except Exception as e:
            print("Excel Save Error:", e)

    def capture_training_photos(self, name, num_photos=12):
        print(f"\nCapturing {num_photos} training photos for: {name}")

        print("\nInstructions:")
        print("Look at camera")
        print("Slowly turn head left and right")
        print("Try different expressions")
        print("Move slightly closer/farther")

        print("\nStarting in 3 seconds...\n")

        time.sleep(3)

        cap = self.open_camera()

        if not cap:
            print("Camera error!")
            return False

        folder = os.path.join(self.students_dir, name)

        if not os.path.exists(folder):
            os.makedirs(folder)

        captured = 0
        last_capture = 0

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        window_name = 'Training - Capture Photos'

        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 640, 480)

        except:
            pass

        ret, test_frame = cap.read()

        if ret:
            test_frame = cv2.resize(test_frame, (640, 480))

            cv2.putText(
                test_frame,
                "CAMERA READY - Starting capture...",
                (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(window_name, test_frame)

            for _ in range(10):
                cv2.waitKey(100)

                try:
                    cv2.setWindowProperty(
                        window_name,
                        cv2.WND_PROP_TOPMOST,
                        1
                    )

                except:
                    pass

        while captured < num_photos:
            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                color = (0, 255, 0) if len(faces) == 1 else (0, 165, 255)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)

                if len(faces) == 1:
                    cv2.putText(
                        frame,
                        "READY",
                        (x + w//2 - 40, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

            counter_text = f"{captured}/{num_photos}"

            text_size = cv2.getTextSize(
                counter_text,
                cv2.FONT_HERSHEY_DUPLEX,
                2.5,
                4
            )[0]

            text_x = (640 - text_size[0]) // 2

            cv2.rectangle(
                frame,
                (text_x - 20, 10),
                (text_x + text_size[0] + 20, 90),
                (0, 0, 0),
                -1
            )

            cv2.rectangle(
                frame,
                (text_x - 20, 10),
                (text_x + text_size[0] + 20, 90),
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                counter_text,
                (text_x, 70),
                cv2.FONT_HERSHEY_DUPLEX,
                2.5,
                (0, 255, 0),
                4
            )

            progress_width = int((captured / num_photos) * 600)

            cv2.rectangle(frame, (20, 440), (620, 470), (50, 50, 50), -1)

            cv2.rectangle(
                frame,
                (20, 440),
                (20 + progress_width, 470),
                (0, 255, 0),
                -1
            )

            cv2.rectangle(frame, (20, 440), (620, 470), (255, 255, 255), 2)

            progress_pct = int((captured / num_photos) * 100)

            cv2.putText(
                frame,
                f"{progress_pct}% Complete",
                (240, 462),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Slowly move your head left/right",
                (120, 420),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Student: {name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) != -1:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

            now = time.time()

            if len(faces) == 1 and (now - last_capture) >= 0.8:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                filename = f"{name}_{captured+1:02d}_{timestamp}.jpg"

                cv2.imwrite(os.path.join(folder, filename), frame)

                captured += 1
                last_capture = now

                flash = np.ones_like(frame) * 255

                flash_frame = cv2.addWeighted(
                    frame,
                    0.3,
                    flash.astype(np.uint8),
                    0.7,
                    0
                )

                cv2.imshow(window_name, flash_frame)

                cv2.waitKey(100)

                print(f"Photo {captured}/{num_photos}")

                winsound.Beep(800, 100)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        if captured >= num_photos:
            print(f"\nTraining complete! {captured} photos captured\n")
            return True

        else:
            print(f"\nOnly {captured} photos captured\n")
            return False

    def open_camera(self):
        for i in range(3):
            cap = cv2.VideoCapture(i)

            if cap.isOpened():
                ret, _ = cap.read()

                if ret:
                    return cap

                cap.release()

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if cap.isOpened():
            return cap

        return None

    def registration_mode(self):
        print("\n" + "="*60)
        print("STUDENT REGISTRATION MODE")
        print("="*60)

        while True:
            name = input("Enter student name (or 'DONE' to finish): ").strip()

            if name.upper() == 'DONE':
                break

            if not name:
                print("Invalid name!\n")
                continue

            if name in [
                f for f in os.listdir(self.students_dir)
                if os.path.isdir(os.path.join(self.students_dir, f))
            ]:
                overwrite = input(
                    f"'{name}' already exists. Overwrite? (y/n): "
                ).strip().lower()

                if overwrite != 'y':
                    continue

            success = self.capture_training_photos(name, num_photos=12)

            if success:
                self.known_encodings = []
                self.known_names = []

                self.load_students()

        print("\n" + "="*60)
        print("REGISTRATION COMPLETE")
        print(f"Total students: {len(set(self.known_names))}")
        print("="*60)

    def live_recognition_mode(self):
        print("\n" + "="*60)
        print("LIVE ATTENDANCE MODE")
        print("="*60)

        print(f"\nRegistered students: {len(set(self.known_names))}")

        print("\nPress Q to quit\n")

        time.sleep(2)

        cap = self.open_camera()

        if not cap:
            print("Camera error!")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        process_interval = 5
        frame_count = 0
        last_faces = []

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            display_frame = frame.copy()

            frame_count += 1

            if frame_count % process_interval == 0:
                try:
                    small = cv2.resize(frame, (160, 120))

                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

                    locations = face_recognition.face_locations(
                        rgb,
                        model="hog",
                        number_of_times_to_upsample=1
                    )

                    if locations:
                        encodings = face_recognition.face_encodings(
                            rgb,
                            locations,
                            num_jitters=1
                        )

                        last_faces = list(zip(encodings, locations))

                    else:
                        last_faces = []

                except Exception:
                    pass

            for encoding, location in last_faces:
                top, right, bottom, left = location

                scale = 4

                top *= scale
                right *= scale
                bottom *= scale
                left *= scale

                name = "Unknown"
                color = (0, 0, 255)
                confidence = 0

                if self.known_encodings:
                    distances = face_recognition.face_distance(
                        self.known_encodings,
                        encoding
                    )

                    min_distance = np.min(distances)

                    if min_distance < 0.5:
                        idx = np.argmin(distances)

                        name = self.known_names[idx]

                        color = (0, 255, 0)

                        confidence = int((1 - min_distance) * 100)

                        now = time.time()

                        if (
                            name not in self.last_seen or
                            (now - self.last_seen[name]) >= self.cooldown
                        ):
                            self.save_attendance(name)
                            self.last_seen[name] = now

                cv2.rectangle(
                    display_frame,
                    (left, top),
                    (right, bottom),
                    color,
                    2
                )

                label_h = 35

                cv2.rectangle(
                    display_frame,
                    (left, top - label_h),
                    (right, top),
                    color,
                    -1
                )

                cv2.putText(
                    display_frame,
                    name,
                    (left + 5, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                if name != "Unknown":
                    cv2.putText(
                        display_frame,
                        f"{confidence}%",
                        (left + 5, top - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1
                    )

            cv2.rectangle(display_frame, (0, 0), (640, 60), (0, 0, 0), -1)

            cv2.putText(
                display_frame,
                "FACE RECOGNITION ATTENDANCE SYSTEM",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"DB: {len(set(self.known_names))} | "
                f"{datetime.now().strftime('%H:%M:%S')}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow('Face Recognition Attendance', display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def run(self):
        while True:
            print("\n" + "="*60)
            print("FACE RECOGNITION ATTENDANCE SYSTEM")
            print("="*60)

            print(f"\nCurrent database: {len(set(self.known_names))} students")

            print("\n1. REGISTER NEW STUDENTS")
            print("2. START LIVE ATTENDANCE")
            print("3. EXIT")

            choice = input("\nEnter choice (1-3): ").strip()

            if choice == '1':
                self.registration_mode()

            elif choice == '2':
                self.live_recognition_mode()

            elif choice == '3':
                print("\nGoodbye!")
                break

            else:
                print("Invalid choice!")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("FACE RECOGNITION ATTENDANCE SYSTEM")
    print("Production Ready v3.0")
    print("="*60)

    try:
        system = FaceRecognitionAttendanceSystem()
        system.run()

    except KeyboardInterrupt:
        print("\n\nSystem stopped")

    except Exception as e:
        print(f"\nError: {e}")

        import traceback
        traceback.print_exc()