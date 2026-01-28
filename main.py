import cv2
import numpy as np
import random
import time
import threading
import subprocess
import os
import platform

class DoomscrollDetector:
    def __init__(self):
        # face landmark detection
        try:
            import dlib
            self.use_dlib = True
            self.detector = dlib.get_frontal_face_detector()
            # Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
            self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
            print("Using dlib for face tracking")
        except Exception as e:
            # Fallback to OpenCV Haar Cascades
            self.use_dlib = False
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml'
            )
            print(f"Using OpenCV Haar Cascades for face tracking (dlib unavailable: {e})")

        # Roasting messages
        self.roasts = [
            "You'll fail if you don't stop!",
            "Your dreams called - they want your attention back!",
            "Scrolling won't make that deadline disappear!",
            "The phone can wait. Your future can't.",
            "Success doesn't scroll itself into existence!",
            "That screen won't study for you!",
            "Your goals > Your feed. Remember that.",
            "Your parents do not love you",
            "Future you is watching. They're disappointed.",
            "Every scroll is a step backward. Look up!",
            "The algorithm wins again. Pathetic.",
            "You will be alone forever",
            "Is this really more important than your goals?",
            "Your productivity just left the chat.",
            "Doomscrolling detected! You're better than this!",
            "PUT. THE. PHONE. DOWN. NOW.",
            "You re such a disappointment to your family",
            "This is why you're behind schedule."
        ]

        self.last_roast_time = 0
        self.roast_cooldown = 3  # seconds between roasts
        self.current_roast = ""
        self.prev_eye_ratio = 0.5

        # Rickroll video
        self.rickroll_path = "skeleton banging shield.mp4"
        self.rickroll_process = None
        self.is_rickrolling = False

        # Phone detector (TensorFlow SSD MobileNet v2 COCO)
        self.phone_net = None
        self.phone_conf_threshold = 0.12
        self.phone_draw_threshold = 0.1
        # Sometimes phones get classified as similar objects
        self.phone_like_classes = {"cell phone", "remote", "book"}
        self.phone_model_path = os.path.join("models", "ssd_mobilenet_v2_coco_2018_03_29.pb")
        self.phone_config_path = os.path.join("models", "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")
        self.coco_class_names = [
            "background", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
            "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
            "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog",
            "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        ]

        if os.path.exists(self.phone_model_path) and os.path.exists(self.phone_config_path):
            try:
                self.phone_net = cv2.dnn.readNetFromTensorflow(
                    self.phone_model_path,
                    self.phone_config_path
                )
                print("Phone detector loaded")
            except Exception as e:
                print(f"Phone detector failed to load: {e}")
                self.phone_net = None
        else:
            print("Phone detector model files not found; phone detection disabled")

        # YOLOv5 ONNX phone detector (more accurate if available, no extra deps)
        self.yolo_phone_net = None
        self.yolo_phone_conf = 0.25
        self.yolo_phone_nms = 0.45
        self.yolo_model_path = os.path.join("models", "yolov5n.onnx")
        if os.path.exists(self.yolo_model_path):
            try:
                self.yolo_phone_net = cv2.dnn.readNetFromONNX(self.yolo_model_path)
                print("YOLOv5 phone detector loaded (yolov5n.onnx)")
            except Exception as e:
                print(f"YOLOv5 phone detector failed to load: {e}")
                self.yolo_phone_net = None
        else:
            print("YOLOv5 model file not found; YOLO phone detection disabled")

        # Detection state tracking for stability
        self.doomscroll_count = 0
        self.normal_count = 0
        self.detection_threshold = 1  # Instant response

    def detect_doomscroll_dlib(self, frame, gray):
        """Detect doomscrolling using dlib landmarks"""
        faces = self.detector(gray)

        if len(faces) == 0:
            return False

        # Choose the largest face for stability
        face = max(faces, key=lambda r: r.width() * r.height())

        landmarks = self.predictor(gray, face)

        # Get key points
        nose_tip = (landmarks.part(30).x, landmarks.part(30).y)
        chin = (landmarks.part(8).x, landmarks.part(8).y)
        forehead_approx = (landmarks.part(27).x, landmarks.part(27).y)

        # Left eye points (36-41) // I PLAYED AROUND WITH THESE NUMBERS IDK
        left_eye_points = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)]
        # Right eye points (42-47)
        right_eye_points = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)]

        # Calculate eye aspect ratio (detect if looking down)
        left_eye_top = (left_eye_points[1][1] + left_eye_points[2][1]) / 2
        left_eye_bottom = (left_eye_points[4][1] + left_eye_points[5][1]) / 2
        left_eye_center = (left_eye_points[0][1] + left_eye_points[3][1]) / 2

        right_eye_top = (right_eye_points[1][1] + right_eye_points[2][1]) / 2
        right_eye_bottom = (right_eye_points[4][1] + right_eye_points[5][1]) / 2
        right_eye_center = (right_eye_points[0][1] + right_eye_points[3][1]) / 2

        # Vertical eye position ratio
        left_ratio = abs(left_eye_center - left_eye_top) / (abs(left_eye_bottom - left_eye_top) + 1e-6)
        right_ratio = abs(right_eye_center - right_eye_top) / (abs(right_eye_bottom - right_eye_top) + 1e-6)
        eye_ratio = (left_ratio + right_ratio) / 2

        # Head tilt detection
        head_tilt = (chin[1] - nose_tip[1]) / (nose_tip[1] - forehead_approx[1] + 1e-6)

        # Looking down if head tilted forward AND eyes positioned low (reduces keyboard false positives)
        is_looking_down = (head_tilt > 1.2 and eye_ratio < 0.5) or head_tilt > 1.4

        # Draw debug points
        cv2.circle(frame, nose_tip, 3, (0, 255, 0), -1)
        cv2.circle(frame, chin, 3, (255, 0, 0), -1)
        for pt in left_eye_points + right_eye_points:
            cv2.circle(frame, pt, 2, (0, 255, 255), -1)

        return is_looking_down

    def detect_doomscroll_opencv(self, frame, gray):
        """Detect doomscrolling using OpenCV Haar Cascades with improved accuracy"""
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return False

        # Choose the largest face for stability
        (x, y, w, h) = max(faces, key=lambda r: r[2] * r[3])

        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Region of interest for eyes
        roi_gray = gray[y:y+int(h*0.6), x:x+w]
        roi_color = frame[y:y+int(h*0.6), x:x+w]

        eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 5)

        # Multiple detection criteria for better accuracy
        detection_score = 0

        # 1. Calculate face position - if face is in lower half = looking down
        face_center_y = y + h//2
        frame_height = frame.shape[0]
        face_position_ratio = face_center_y / frame_height

        if face_position_ratio > 0.58:
            detection_score += 2
        elif face_position_ratio > 0.52:
            detection_score += 1

        # 2. Check face aspect ratio (looking down = face appears shorter/wider)
        aspect_ratio = h / w
        if aspect_ratio < 1.1:  # Face appears wider than normal
            detection_score += 1

        # 3. Also check eye positions
        if len(eyes) >= 2:
            eye_y_positions = [y + ey + eh//2 for (ex, ey, ew, eh) in eyes]
            avg_eye_y = sum(eye_y_positions) / len(eye_y_positions)
            eye_position_in_face = (avg_eye_y - y) / h

            # If eyes are in lower part of detected face region = looking down
            if eye_position_in_face > 0.6:
                detection_score += 2
            elif eye_position_in_face > 0.52:
                detection_score += 1

            # Draw eye rectangles
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
        else:
            # If we can't detect eyes well, might be looking down
            detection_score += 2

        # Decision: doomscrolling if score >= 2
        is_looking_down = detection_score >= 2

        return is_looking_down

    def detect_phone(self, frame):
        """Detect a cell phone in the frame using a DNN model"""
        # Prefer YOLOv5 ONNX if available
        yolo_result = self.detect_phone_yolo_onnx(frame)
        if yolo_result is not None:
            return yolo_result

        if self.phone_net is None:
            return False, 0.0, "none", None

        def run_detector(img, x_offset=0, y_offset=0):
            ih, iw = img.shape[:2]
            # TensorFlow SSD MobileNet v2 expects normalized input
            blob = cv2.dnn.blobFromImage(
                img, scalefactor=1.0 / 127.5, size=(300, 300),
                mean=(127.5, 127.5, 127.5), swapRB=True, crop=False
            )
            self.phone_net.setInput(blob)
            detections = self.phone_net.forward()

            best_conf = 0.0
            best_box = None
            best_label = None

            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                class_id = int(detections[0, 0, i, 1])
                if class_id < len(self.coco_class_names):
                    label = self.coco_class_names[class_id]
                else:
                    label = None
                if label in self.phone_like_classes:
                    if confidence > best_conf:
                        best_conf = confidence
                        box = detections[0, 0, i, 3:7] * np.array([iw, ih, iw, ih])
                        (x1, y1, x2, y2) = box.astype("int")
                        best_box = (x1 + x_offset, y1 + y_offset, x2 + x_offset, y2 + y_offset)
                        best_label = label

            return best_conf, best_box, best_label

        h, w = frame.shape[:2]
        best_phone_conf, best_phone_box, best_phone_label = run_detector(frame)

        # Second pass on lower half to catch small phones
        if best_phone_conf < self.phone_conf_threshold:
            y0 = h // 2
            crop = frame[y0:h, :]
            crop_conf, crop_box, crop_label = run_detector(crop, x_offset=0, y_offset=y0)
            if crop_conf > best_phone_conf:
                best_phone_conf = crop_conf
                best_phone_box = crop_box
                best_phone_label = crop_label

        if best_phone_box is not None and best_phone_conf >= self.phone_draw_threshold:
            (x1, y1, x2, y2) = best_phone_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            label = best_phone_label or "phone-like"
            cv2.putText(frame, f"{label} {best_phone_conf:.2f}", (x1, max(y1 - 8, 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        return (
            best_phone_conf >= self.phone_conf_threshold,
            best_phone_conf,
            (best_phone_label or "none"),
            best_phone_box
        )

    def detect_phone_yolo_onnx(self, frame):
        """Detect phone using YOLOv5 ONNX (returns None if model not available)"""
        if self.yolo_phone_net is None:
            return None

        h, w = frame.shape[:2]
        # YOLOv5 expects 640x640 RGB with 0-1 scaling
        blob = cv2.dnn.blobFromImage(frame, scalefactor=1.0 / 255.0, size=(640, 640), swapRB=True, crop=False)
        self.yolo_phone_net.setInput(blob)
        outputs = self.yolo_phone_net.forward()

        # outputs shape: (1, 25200, 85)
        detections = outputs[0]
        boxes = []
        confidences = []
        class_ids = []

        for det in detections:
            obj_conf = det[4]
            if obj_conf < self.yolo_phone_conf:
                continue
            class_scores = det[5:]
            class_id = int(np.argmax(class_scores))
            class_conf = class_scores[class_id]
            conf = obj_conf * class_conf
            if conf < self.yolo_phone_conf:
                continue
            # COCO: cell phone=67, remote=65, book=73
            if class_id not in (65, 67, 73):
                continue
            cx, cy, bw, bh = det[0:4]
            x = int((cx - bw / 2) * w / 640)
            y = int((cy - bh / 2) * h / 640)
            bw = int(bw * w / 640)
            bh = int(bh * h / 640)
            boxes.append([x, y, bw, bh])
            confidences.append(float(conf))
            class_ids.append(class_id)

        if len(boxes) == 0:
            return False, 0.0, "none", None

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.yolo_phone_conf, self.yolo_phone_nms)
        if len(indices) == 0:
            return False, 0.0, "none", None

        best_idx = indices.flatten()[0]
        x, y, bw, bh = boxes[best_idx]
        best_conf = confidences[best_idx]
        class_id = class_ids[best_idx]
        label = {65: "remote", 67: "cell phone", 73: "book"}.get(class_id, "phone-like")

        if best_conf >= self.phone_draw_threshold:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 128, 0), 2)
            cv2.putText(frame, f"{label} {best_conf:.2f}", (x, max(y - 8, 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 2)

        return best_conf >= self.phone_conf_threshold, best_conf, label, (x, y, x + bw, y + bh)

    def play_rickroll(self):
        #Play rickroll video with autoplay (only if not already playing)
        if not self.is_rickrolling and os.path.exists(self.rickroll_path):
            self.is_rickrolling = True
            # Use system default video player with autoplay in background thread
            def start_video():
                if os.name == 'posix':  # macOS/Linux
                    if platform.system() == 'Darwin':  # macOS
                        # Use afplay for audio or osascript to force QuickTime to play
                        self.rickroll_process = subprocess.Popen(
                            ['osascript', '-e', f'tell application "QuickTime Player" to open POSIX file "{os.path.abspath(self.rickroll_path)}"',
                             '-e', 'tell application "QuickTime Player" to play front document'],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                    else:  # Linux
                        # Try vlc first because of autoplay, fallback to xdg-open
                        try:
                            self.rickroll_process = subprocess.Popen(
                                ['vlc', '--play-and-exit', self.rickroll_path],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL
                            )
                        except:
                            self.rickroll_process = subprocess.Popen(['xdg-open', self.rickroll_path])
                else:  # Windows - Someone test on windows pls
                    os.startfile(self.rickroll_path)

            # Start video in background thread to avoid blocking
            video_thread = threading.Thread(target=start_video, daemon=True)
            video_thread.start()

    def stop_rickroll(self):
        """Stop rickroll video"""
        if self.is_rickrolling:
            self.is_rickrolling = False
            if self.rickroll_process:
                try:
                    # Kill the video player process
                    if platform.system() == 'Darwin':  # macOS
                        subprocess.run(['killall', 'QuickTime Player'], stderr=subprocess.DEVNULL)
                    self.rickroll_process.terminate()
                except:
                    pass
                self.rickroll_process = None

    def show_roast(self, frame):
        """Display roasting message on frame"""
        current_time = time.time()

        if current_time - self.last_roast_time > self.roast_cooldown:
            self.current_roast = random.choice(self.roasts)
            self.last_roast_time = current_time

        # Create semi-transparent overlay
        overlay = frame.copy()
        h, w = frame.shape[:2]

        # Draw red warning background
        cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        # Draw warning text
        cv2.putText(frame, "DOOMSCROLLING DETECTED!", (w//2 - 250, 50),
                   cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 3)

        # Draw roast message
        cv2.putText(frame, self.current_roast, (w//2 - 300, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    def run(self):
        """Main loop"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        print("Doomscrolling Blocker Started!")
        print("Looking for your face...")
        print("Press 'q' to quit")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to grab frame")
                continue

            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect posture (looking down) and phone presence
            if self.use_dlib:
                posture_detected = self.detect_doomscroll_dlib(frame, gray)
            else:
                posture_detected = self.detect_doomscroll_opencv(frame, gray)

            phone_detected, phone_conf, phone_label, phone_box = self.detect_phone(frame)

            # Blur phone region if detected
            if phone_detected and phone_box is not None:
                (x1, y1, x2, y2) = phone_box
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                if x2 > x1 and y2 > y1:
                    roi = frame[y1:y2, x1:x2]
                    blurred = cv2.GaussianBlur(roi, (31, 31), 0)
                    frame[y1:y2, x1:x2] = blurred

            # Either condition triggers doomscrolling
            raw_detection = posture_detected or phone_detected

            # Instant response: trigger directly on the current frame
            is_doomscrolling = raw_detection
            is_normal = not raw_detection

            # Debug status
            cv2.putText(
                frame,
                f"Posture: {'DOWN' if posture_detected else 'OK'} | Phone: {'YES' if phone_detected else 'NO'} {phone_label} {phone_conf:.2f}",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            if is_doomscrolling:
                self.show_roast(frame)
                # Play rickroll when doomscrolling
                self.play_rickroll()
            elif is_normal:
                # Show encouraging message
                cv2.putText(frame, "Good posture! Keep it up!", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                # Stop rickroll when back to normal
                self.stop_rickroll()
            else:
                # Transitioning state - show neutral message
                cv2.putText(frame, "Monitoring...", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # Display frame
            cv2.imshow('Doomscrolling Blocker', frame)

            # Exit on 'q'
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

        # Cleanup
        self.stop_rickroll()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    detector = DoomscrollDetector()
    detector.run()
