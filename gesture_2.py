import cv2
import numpy as np
import math
import time
import os
import urllib.request
from collections import deque
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as bo

# ══════════════════════════════════════════════════════
#  DOWNLOAD MODEL
# ══════════════════════════════════════════════════════
MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    print("Downloading model (~9 MB)...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL
    )
    print("Done.")

# ══════════════════════════════════════════════════════
#  MEDIAPIPE SETUP
# ══════════════════════════════════════════════════════
options = vision.HandLandmarkerOptions(
    base_options=bo.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

INDEX_TIP  = 8;  INDEX_PIP  = 6
MIDDLE_TIP = 12; MIDDLE_PIP = 10
RING_TIP   = 16; RING_PIP   = 14
PINKY_TIP  = 20; PINKY_PIP  = 18

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

# ══════════════════════════════════════════════════════
#  CAMERA
# ══════════════════════════════════════════════════════
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
CX = W // 2
CY = H // 2
print(f"Camera: {W}x{H}")

# ══════════════════════════════════════════════════════
#  STATE
# ══════════════════════════════════════════════════════
MODE = "DRAW"          # "DRAW" or "ROTATE"

canvas      = np.zeros((H, W, 3), np.uint8)
trace_mask  = np.zeros((H, W), np.uint8)   # binary mask of the trace
live_pts    = []
is_drawing  = False
prev_pt     = None

# 3D objects after edge extraction + extrusion
objects_3d  = []
# each = { "verts4d": np.array(N,4), "edges":[(i,j)...],
#          "shape":"...", "color":(b,g,r) }

# Rotation state
rot_x = rot_y = rot_z = 0.0
auto_spin_speed = 0.0      # set by left-hand clockwise gesture

# Left hand angular tracking (for clockwise/counter-clockwise)
left_angle_hist = deque(maxlen=8)
left_center_ref = None     # reference point to measure angle around

COLORS = [
    (0,255,0),(0,0,255),(255,50,50),
    (0,255,255),(255,0,255),(255,255,0)
]
cidx       = 0
draw_color = COLORS[cidx]
thickness  = 6

peace_lock   = False
extrude_lock = False

# ══════════════════════════════════════════════════════
#  LANDMARK HELPERS
# ══════════════════════════════════════════════════════
def lm_px(lm, idx):
    return (int(lm[idx].x * W), int(lm[idx].y * H))

def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def only_index(lm):
    return (    finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
            not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            not finger_up(lm, RING_TIP,   RING_PIP)   and
            not finger_up(lm, PINKY_TIP,  PINKY_PIP))

def all_open(lm):
    return (finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
            finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            finger_up(lm, RING_TIP,   RING_PIP)   and
            finger_up(lm, PINKY_TIP,  PINKY_PIP))

def is_fist(lm):
    return (not finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
            not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            not finger_up(lm, RING_TIP,   RING_PIP)   and
            not finger_up(lm, PINKY_TIP,  PINKY_PIP))

def peace(lm):
    return (    finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
                finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            not finger_up(lm, RING_TIP,   RING_PIP)   and
            not finger_up(lm, PINKY_TIP,  PINKY_PIP))

def thumbs_up(lm):
    thumb_up = lm[4].y < lm[3].y < lm[2].y
    others_closed = (
        not finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
        not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
        not finger_up(lm, RING_TIP,   RING_PIP)   and
        not finger_up(lm, PINKY_TIP,  PINKY_PIP)
    )
    return thumb_up and others_closed

def draw_skeleton(frame, lm, col):
    for a, b in CONNECTIONS:
        cv2.line(frame, lm_px(lm,a), lm_px(lm,b), col, 2)
    for i in range(21):
        cv2.circle(frame, lm_px(lm,i), 5, (255,255,255), -1)
        cv2.circle(frame, lm_px(lm,i), 5, col, 2)

# ══════════════════════════════════════════════════════
#  STAGE 1: BLOB DETECTION
#  Convert the raw traced stroke into a filled blob mask
# ══════════════════════════════════════════════════════
def trace_to_blob(pts, mask_shape):
    """
    Takes raw fingertip trace points, draws them onto
    a mask, then fills the enclosed area to form a blob.

    Returns: filled binary blob mask (uint8, 0/255)
    """
    mask = np.zeros(mask_shape, np.uint8)
    if len(pts) < 3:
        return mask

    pts_arr = np.array(pts, dtype=np.int32)

    # Draw the trace as a thick connected line first
    for i in range(1, len(pts_arr)):
        cv2.line(mask, tuple(pts_arr[i-1]), tuple(pts_arr[i]),
                  255, 8)

    # Close the loop (connect last point back to first)
    cv2.line(mask, tuple(pts_arr[-1]), tuple(pts_arr[0]), 255, 8)

    # Morphological close to seal small gaps in the trace
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    # Flood-fill the interior to make a solid blob
    fill = mask.copy()
    h, w = mask.shape
    ff_mask = np.zeros((h+2, w+2), np.uint8)
    # Find a seed point inside the shape (centroid of points)
    cxp = int(np.mean(pts_arr[:,0]))
    cyp = int(np.mean(pts_arr[:,1]))
    if 0 <= cxp < w and 0 <= cyp < h:
        cv2.floodFill(fill, ff_mask, (cxp, cyp), 255)

    blob = cv2.bitwise_or(mask, fill)
    return blob

# ══════════════════════════════════════════════════════
#  STAGE 2: EDGE DETECTION on the blob
# ══════════════════════════════════════════════════════
def blob_to_edges(blob_mask):
    """
    Runs Canny edge detection on the filled blob,
    then extracts the boundary contour.

    Returns: contour (numpy array of boundary points)
    """
    # Smooth before edge detection
    smoothed = cv2.GaussianBlur(blob_mask, (5,5), 0)

    # Canny edge detection
    edges = cv2.Canny(smoothed, 50, 150)

    # Dilate edges slightly to close any breaks
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    edges = cv2.dilate(edges, k, iterations=1)

    # Find the outer contour from the edge map
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        # Fallback: get contour directly from blob mask
        cnts, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

    biggest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 1500:
        return None
    return biggest

# ══════════════════════════════════════════════════════
#  STAGE 3: POLYGON SIMPLIFICATION → EDGE LIST
# ══════════════════════════════════════════════════════
def contour_to_polygon(cnt, epsilon_ratio=0.02):
    """
    Simplifies a contour into clean polygon vertices
    using Douglas-Peucker approximation.

    Returns: list of (x,y) corner points
    """
    peri = cv2.arcLength(cnt, True)
    epsilon = epsilon_ratio * peri
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    pts = [tuple(p[0]) for p in approx]
    return pts

def classify_shape(pts):
    n = len(pts)
    if n == 3:
        return "TRIANGLE"
    elif n == 4:
        arr = np.array(pts, dtype=float)
        sides = [np.linalg.norm(arr[(i+1)%4]-arr[i])
                 for i in range(4)]
        ratio = max(sides)/(min(sides)+0.001)
        return "SQUARE" if ratio < 1.3 else "RECTANGLE"
    elif n == 5:
        return "PENTAGON"
    elif n == 6:
        return "HEXAGON"
    elif n >= 8:
        return "CIRCLE/BLOB"
    return "POLYGON"

# ══════════════════════════════════════════════════════
#  STAGE 4: 4D EXTRUSION
# ══════════════════════════════════════════════════════
def to_4d(pts_2d, z_val=0.0):
    arr = []
    for (px, py) in pts_2d:
        arr.append([px - CX, py - CY, z_val, 1.0])
    return np.array(arr, dtype=float)

def extrude_to_3d(corners_2d, depth=130):
    """
    Extrudes a 2D polygon into a 3D prism using 4D
    homogeneous coordinates [x,y,z,w].

    Returns: verts4d (N*2,4), edges list, shape name
    """
    shape_name = classify_shape(corners_2d)
    n = len(corners_2d)

    front = to_4d(corners_2d, z_val=-depth/2)
    back  = to_4d(corners_2d, z_val=+depth/2)
    verts = np.vstack([front, back])

    edges = []
    for i in range(n):
        edges.append((i, (i+1) % n))               # front face
    for i in range(n):
        edges.append((n+i, n + (i+1) % n))          # back face
    for i in range(n):
        edges.append((i, n+i))                      # connecting struts

    return verts, edges, shape_name

# ══════════════════════════════════════════════════════
#  STAGE 5: 4x4 ROTATION MATRIX + PROJECTION
# ══════════════════════════════════════════════════════
def make_4x4_rot(rx_deg, ry_deg, rz_deg):
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)

    cx,sx = math.cos(rx), math.sin(rx)
    Rx = np.array([[1,0,0,0],[0,cx,-sx,0],
                   [0,sx,cx,0],[0,0,0,1]], dtype=float)

    cy,sy = math.cos(ry), math.sin(ry)
    Ry = np.array([[cy,0,sy,0],[0,1,0,0],
                   [-sy,0,cy,0],[0,0,0,1]], dtype=float)

    cz,sz = math.cos(rz), math.sin(rz)
    Rz = np.array([[cz,-sz,0,0],[sz,cz,0,0],
                   [0,0,1,0],[0,0,0,1]], dtype=float)

    return Rx @ Ry @ Rz

def project_4d(pts4d, f=550):
    out = []
    for x,y,z,w in pts4d:
        zp = z + f
        if abs(zp) < 0.001: zp = 0.001
        out.append((int(CX + f*x/zp), int(CY + f*y/zp)))
    return out

def render_objects_3d(frame, rx, ry, rz):
    R = make_4x4_rot(rx, ry, rz)
    for obj in objects_3d:
        verts = obj["verts4d"]
        edges = obj["edges"]
        col   = obj["color"]

        rotated = verts @ R.T
        proj2d  = project_4d(rotated)

        for i, j in edges:
            z_mid  = (rotated[i][2] + rotated[j][2]) / 2
            bright = max(0.35, min(1.0, (z_mid+260)/520))
            shaded = tuple(int(c*bright) for c in col)
            cv2.line(frame, proj2d[i], proj2d[j], shaded, 2)

        for p in proj2d:
            cv2.circle(frame, p, 4, col, -1)

        cxo = int(np.mean([p[0] for p in proj2d]))
        cyo = int(np.mean([p[1] for p in proj2d]))
        cv2.putText(frame, obj["shape"], (cxo-30, cyo),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

# ══════════════════════════════════════════════════════
#  STAGE 6: LEFT HAND CLOCKWISE DETECTION
#  Uses angular position (atan2) around a reference centre
#  to determine rotation direction and speed.
# ══════════════════════════════════════════════════════
def update_clockwise_rotation(left_lm):
    """
    Tracks the angle of the left wrist relative to a
    fixed reference centre (palm centroid history).
    Clockwise movement → positive spin
    Counter-clockwise  → negative spin

    Returns: (delta_angle_deg, direction_label)
    """
    global left_center_ref

    wx = int(left_lm[0].x * W)
    wy = int(left_lm[0].y * H)

    # Reference centre = fixed point near where rotation started
    if left_center_ref is None:
        left_center_ref = (wx, wy)

    # Use a point offset from wrist as orbit centre
    # (so small circular motions are detectable)
    ref_x, ref_y = CX, CY   # orbit around screen centre

    angle = math.degrees(math.atan2(wy - ref_y, wx - ref_x))
    left_angle_hist.append(angle)

    if len(left_angle_hist) < 2:
        return 0.0, "—"

    a1 = left_angle_hist[-2]
    a2 = left_angle_hist[-1]

    # Handle angle wraparound (-180 to 180)
    delta = a2 - a1
    if delta > 180:  delta -= 360
    if delta < -180: delta += 360

    if delta > 0.3:
        direction = "CLOCKWISE"
    elif delta < -0.3:
        direction = "COUNTER-CLOCKWISE"
    else:
        direction = "STILL"

    return delta, direction

# ══════════════════════════════════════════════════════
#  HUD
# ══════════════════════════════════════════════════════
def draw_hud(frame, gesture, mode, n_obj, direction):
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(W,65),(10,10,10),-1)
    cv2.addWeighted(ov,0.55,frame,0.45,0,frame)

    bc = (0,160,255) if mode=="ROTATE" else (0,200,80)
    cv2.rectangle(frame,(8,8),(150,56),bc,-1)
    cv2.putText(frame, mode,(14,46),
                cv2.FONT_HERSHEY_SIMPLEX,0.95,(0,0,0),2)
    cv2.putText(frame, gesture,(160,44),
                cv2.FONT_HERSHEY_SIMPLEX,0.62,(255,255,255),2)

    ov2 = frame.copy()
    cv2.rectangle(ov2,(0,H-52),(W,H),(10,10,10),-1)
    cv2.addWeighted(ov2,0.55,frame,0.45,0,frame)

    cv2.circle(frame,(34,H-26),thickness+3,draw_color,-1)
    cv2.circle(frame,(34,H-26),thickness+3,(255,255,255),1)

    info = (f"3D objects:{n_obj}  "
            f"Rotation dir:{direction}  "
            f"Rx:{rot_x:.0f} Ry:{rot_y:.0f} Rz:{rot_z:.0f}")
    cv2.putText(frame, info,(65,H-20),
                cv2.FONT_HERSHEY_SIMPLEX,0.46,(170,170,170),1)

    tips = ("RIGHT: trace shape -> fist=close -> thumbsup=extrude  "
            "LEFT: circle clockwise = spin object  |  "
            "Q=quit Z=undo R=clear C=color")
    cv2.putText(frame, tips,(8,H-5),
                cv2.FONT_HERSHEY_SIMPLEX,0.34,(120,120,120),1)

# ══════════════════════════════════════════════════════
#  WARM UP
# ══════════════════════════════════════════════════════
print("Warming up camera...")
t0 = time.time()
while time.time() - t0 < 2:
    cap.read()

print("\nReady!")
print("="*60)
print("PIPELINE: Trace -> Blob -> Edges -> Polygon -> Extrude -> Rotate")
print()
print("RIGHT HAND:")
print("  ☝️  Index only  -> Trace shape outline")
print("  ✊  Fist        -> Close trace, detect blob+edges")
print("  👍  Thumbs up   -> Extrude shape to 3D")
print("  🖐️  All open     -> Clear everything")
print()
print("LEFT HAND (ROTATE mode):")
print("  Move in a CIRCLE clockwise   -> spin object clockwise")
print("  Move in a CIRCLE counter-cw  -> spin object reverse")
print("="*60)

# ══════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════
frame_ts = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    frame_ts += 33
    result = detector.detect_for_video(mp_img, frame_ts)

    right_lm = left_lm = None
    gesture  = "Trace a shape with right hand..."
    direction = "—"

    if result.hand_landmarks:
        for lm, hd in zip(result.hand_landmarks,
                          result.handedness):
            label = hd[0].category_name
            if label == "Right":
                right_lm = lm
                draw_skeleton(frame, lm, (0,220,100))
            else:
                left_lm = lm
                draw_skeleton(frame, lm, (255,120,60))

    # ══════════════════════════════════════════════════
    #  RIGHT HAND: TRACE -> BLOB -> EDGES -> EXTRUDE
    # ══════════════════════════════════════════════════
    if right_lm is not None:
        tip_px = lm_px(right_lm, INDEX_TIP)
        tx, ty = tip_px

        cv2.circle(frame,(tx,ty),16,(255,255,255),-1)
        cv2.circle(frame,(tx,ty),16,(0,220,80),3)

        if peace(right_lm):
            if not peace_lock:
                peace_lock = True
                MODE = "ROTATE" if MODE=="DRAW" else "DRAW"
                if MODE == "DRAW":
                    rot_x = rot_y = rot_z = 0.0
                print(f"Mode: {MODE}")
            gesture = f"PEACE -> {MODE} mode"

        elif thumbs_up(right_lm):
            if not extrude_lock and live_pts and len(live_pts) >= 3:
                extrude_lock = True

                # ── STAGE 1: trace -> blob ─────────────
                blob = trace_to_blob(live_pts, (H, W))

                # ── STAGE 2: blob -> edges -> contour ──
                cnt = blob_to_edges(blob)

                if cnt is not None:
                    # ── STAGE 3: contour -> polygon ────
                    corners = contour_to_polygon(cnt, 0.02)
                    print(f"Polygon corners: {len(corners)}")

                    if len(corners) >= 3:
                        # ── STAGE 4: extrude to 3D ─────
                        verts4d, edges, shape_name = \
                            extrude_to_3d(corners, depth=130)
                        objects_3d.append({
                            "verts4d": verts4d,
                            "edges":   edges,
                            "shape":   shape_name,
                            "color":   draw_color
                        })
                        print(f"Extruded {shape_name}: "
                              f"{len(verts4d)} verts, "
                              f"{len(edges)} edges")
                        MODE = "ROTATE"
                else:
                    print("No valid contour found from trace.")
            gesture = "THUMBS UP -> EXTRACTING EDGES & EXTRUDING"

        else:
            peace_lock   = False
            extrude_lock = False

            if MODE == "DRAW":
                if all_open(right_lm):
                    gesture = "OPEN HAND -> CLEAR"
                    canvas[:] = 0
                    trace_mask[:] = 0
                    live_pts.clear()
                    objects_3d.clear()
                    is_drawing = False
                    prev_pt    = None

                elif only_index(right_lm):
                    gesture = f"TRACING @ ({tx},{ty})"
                    is_drawing = True
                    if prev_pt is not None:
                        cv2.line(canvas, prev_pt, tip_px,
                                 draw_color, thickness)
                        cv2.line(trace_mask, prev_pt, tip_px,
                                 255, thickness)
                    live_pts.append(tip_px)
                    prev_pt = tip_px

                elif is_fist(right_lm):
                    gesture = "FIST -> TRACE CLOSED (ready for thumbs up)"
                    is_drawing = False
                    prev_pt    = None
                    # Draw closing line back to start
                    if len(live_pts) > 2:
                        cv2.line(canvas, live_pts[-1], live_pts[0],
                                 draw_color, thickness)

                else:
                    is_drawing = False
                    prev_pt    = None
                    gesture    = "Lift pen..."

            elif MODE == "ROTATE":
                gesture = "ROTATE MODE — use left hand circular motion"

    else:
        is_drawing = False
        prev_pt    = None

    # ══════════════════════════════════════════════════
    #  LEFT HAND: CLOCKWISE ROTATION DETECTION
    # ══════════════════════════════════════════════════
    if left_lm is not None and MODE == "ROTATE":
        wx = int(left_lm[0].x * W)
        wy = int(left_lm[0].y * H)
        cv2.circle(frame,(wx,wy),14,(0,180,255),-1)

        delta_angle, direction = update_clockwise_rotation(left_lm)

        # Draw orbit path for visual feedback
        cv2.circle(frame,(CX,CY),8,(0,160,255),2)
        cv2.line(frame,(CX,CY),(wx,wy),(0,160,255),1)

        # Apply rotation based on clockwise/counter-clockwise
        rot_y += delta_angle * 1.5   # spin around Y axis

        cv2.putText(frame, direction, (wx+18,wy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0,200,255) if direction=="CLOCKWISE"
                    else (0,100,255), 2)
    else:
        left_angle_hist.clear()

    # ══════════════════════════════════════════════════
    #  COMPOSE FRAME
    # ══════════════════════════════════════════════════
    if MODE == "DRAW":
        out  = frame.copy()
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        out[mask > 0] = canvas[mask > 0]

        if all_open(right_lm) if right_lm is not None else False:
            pass

        if live_pts and len(live_pts) > 2 and not is_drawing:
            cv2.putText(out, "👍 Thumbs up to extract edges & extrude!",
                        (CX-260, H-70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0,220,255), 2)
    else:
        out = np.zeros((H, W, 3), np.uint8)
        for gx in range(0, W, 60):
            cv2.line(out,(gx,0),(gx,H),(20,20,20),1)
        for gy in range(0, H, 60):
            cv2.line(out,(0,gy),(W,gy),(20,20,20),1)

        cv2.line(out,(CX-20,CY),(CX+20,CY),(50,50,50),1)
        cv2.line(out,(CX,CY-20),(CX,CY+20),(50,50,50),1)

        render_objects_3d(out, rot_x, rot_y, rot_z)

        if right_lm is not None:
            draw_skeleton(out, right_lm, (0,220,100))
        if left_lm is not None:
            draw_skeleton(out, left_lm, (255,120,60))

        ph, pw = H//5, W//5
        out[10:10+ph, W-10-pw:W-10] = cv2.resize(frame,(pw,ph))
        cv2.rectangle(out,(W-10-pw,10),(W-10,10+ph),(80,80,80),1)

        if not objects_3d:
            cv2.putText(out,
                        "Trace + extrude a shape first",
                        (CX-220, CY),
                        cv2.FONT_HERSHEY_SIMPLEX,0.65,(60,60,60),2)

    draw_hud(out, gesture, MODE, len(objects_3d), direction)
    cv2.imshow("Trace -> Blob -> Edges -> 3D", out)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        cidx       = (cidx+1) % len(COLORS)
        draw_color = COLORS[cidx]
    elif key in (ord('+'), ord('=')):
        thickness = min(thickness+2, 50)
    elif key == ord('-'):
        thickness = max(thickness-2, 2)
    elif key == ord('z'):
        if objects_3d:
            objects_3d.pop()
            print("Removed last 3D object.")
    elif key == ord('r'):
        canvas[:] = 0
        trace_mask[:] = 0
        live_pts.clear()
        objects_3d.clear()
        rot_x = rot_y = rot_z = 0.0
        print("Cleared everything.")
    elif key == ord('m'):
        MODE = "ROTATE" if MODE=="DRAW" else "DRAW"

cap.release()
detector.close()
cv2.destroyAllWindows()

print("\n=== 3D OBJECTS CREATED ===")
for i, obj in enumerate(objects_3d):
    print(f"Object {i+1}: {obj['shape']} — "
          f"{len(obj['verts4d'])} verts, "
          f"{len(obj['edges'])} edges")