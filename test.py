import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def get_quadrant(x, y, width, height):
    """Determine which quadrant a point is in."""
    mid_x = width / 2
    mid_y = height / 2

    if x < mid_x and y < mid_y:
        return "TOP-LEFT"
    elif x >= mid_x and y < mid_y:
        return "TOP-RIGHT"
    elif x < mid_x and y >= mid_y:
        return "BOTTOM-LEFT"
    else:
        return "BOTTOM-RIGHT"

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Hand Quadrant Detector started. Press 'q' to quit.\n")

    prev_quadrants = {}

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Draw center lines
            cv2.line(frame, (w // 2, 0), (w // 2, h), (200, 200, 200), 1)
            cv2.line(frame, (0, h // 2), (w, h // 2), (200, 200, 200), 1)

            # Label quadrants on frame
            cv2.putText(frame, "TOP-LEFT",    (10, 30),          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.putText(frame, "TOP-RIGHT",   (w // 2 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.putText(frame, "BOT-LEFT",    (10, h // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.putText(frame, "BOT-RIGHT",   (w // 2 + 10, h // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

            # Process frame
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            current_quadrants = {}

            if results.multi_hand_landmarks:
                for idx, (hand_landmarks, hand_info) in enumerate(
                    zip(results.multi_hand_landmarks, results.multi_handedness)
                ):
                    # Draw landmarks
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Use wrist (landmark 0) as hand position
                    wrist = hand_landmarks.landmark[0]
                    cx = int(wrist.x * w)
                    cy = int(wrist.y * h)

                    hand_label = hand_info.classification[0].label  # "Left" or "Right"
                    quadrant = get_quadrant(cx, cy, w, h)
                    hand_key = f"Hand {idx + 1} ({hand_label})"
                    current_quadrants[hand_key] = quadrant

                    # Print only when quadrant changes
                    if prev_quadrants.get(hand_key) != quadrant:
                        print(f"✋ {hand_key} is now in the {quadrant} quadrant")

                    # Draw dot at wrist and label
                    cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
                    cv2.putText(frame, f"{hand_label}: {quadrant}", (cx + 10, cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Print message when a hand leaves the frame
            for hand_key in prev_quadrants:
                if hand_key not in current_quadrants:
                    print(f"👋 {hand_key} left the frame")

            prev_quadrants = current_quadrants

            cv2.imshow("Hand Quadrant Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDetector stopped.")

if __name__ == "__main__":
    main()
